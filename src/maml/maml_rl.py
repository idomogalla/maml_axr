"""Meta-RL on 2D navigation (Sec. 5.3, Alg. 3): sampling, policy-gradient losses and training loops.

Translation of cbfinn/maml_rl@9c8e2eb:
- sampling: maml_examples/point_env_randgoal.py + rllab normalize, vectorized over tasks x trajectories;
- inner step: REINFORCE, loss -mean(log pi(a|s) * A) over all valid steps of a task
  (sandbox/rocky/tf/algos/maml_npo.py:98-102), one plain gradient step for all parameters;
- MAML meta-objective: -mean over tasks of mean(ratio * A) on trajectories re-sampled with the adapted
  policy (maml_npo.py:112-124), optimized with TRPO under mean KL(pi_old || pi_new) <= 0.01 measured on
  the adapted policy (maml_npo.py:40, 117-119, 130-140);
- pretrained (use_maml=False): Adam(1e-3), one step on the pre-update loss (maml_npo.py:31-36, 126-128);
- oracle: plain TRPO on the goal-conditioned environment with a budget of 1 000 transitions (trpo_point.py).

Where the paper and the code differ, the config holds the paper value.
"""

import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from maml import baseline as bl
from maml import policy as pol
from maml.nav2d_env import VecPointNav2D, reward_from_distance
from maml.trpo import trpo_step


# --------------------------------------------------------------------------------------------- sampling


@dataclass
class Batch:
    """Trajectories of T groups x N trajectories x H steps (float64; mask marks valid steps).

    obs[t] is the state *before* the action at step t (rllab paths["observations"]); distance[t] is
    ||s_{t+1} - g||, the quantity the reward is computed from. terminated (optional, bool (T, N)): the
    environment ended the trajectory (~alive at the end of sample(); includes t = H - 1). Added for
    E3; it does not change sampling, the generator or any loss.
    """
    obs: torch.Tensor
    actions: torch.Tensor
    distance: torch.Tensor
    mask: torch.Tensor
    goals: torch.Tensor
    reward_kind: str
    terminated: torch.Tensor | None = None

    def rewards(self, kind=None):
        return reward_from_distance(self.distance, kind or self.reward_kind) * self.mask

    def returns(self, kind=None):
        """Undiscounted return of each trajectory (AverageReturn, rllab/sampler/base.py:102, 177)."""
        return self.rewards(kind).sum(-1)

    @property
    def lengths(self):
        return self.mask.sum(-1)

    def select(self, count):
        """First `count` trajectories of each group."""
        return Batch(self.obs[:, :count], self.actions[:, :count], self.distance[:, :count],
                     self.mask[:, :count], self.goals[:, :count], self.reward_kind,
                     None if self.terminated is None else self.terminated[:, :count])


def concat(batches):
    terminated = None
    if all(b.terminated is not None for b in batches):
        terminated = torch.cat([b.terminated for b in batches], 1)
    return Batch(*(torch.cat([getattr(b, f) for b in batches], 1)
                   for f in ("obs", "actions", "distance", "mask", "goals")), batches[0].reward_kind, terminated)


def uniform_goals(shape, goal_range, generator):
    return (torch.rand(*shape, 2, generator=generator, dtype=torch.float64) * 2 - 1) * goal_range


@torch.no_grad()
def sample(params, goals, n_traj, env_cfg, nonlinearity, generator, device, oracle=False):
    """Roll out n_traj trajectories per group. goals: (T, 2) one per group, or (T, n_traj, 2).

    params: shared or per-group (T, ...). Actions a = mu + sigma * eps are stored unclipped; the
    environment scales and clips them.
    Noise comes from a CPU generator, so CPU and GPU runs see the same draws.
    """
    horizon = env_cfg["horizon"]
    if goals.dim() == 2:
        goals = goals[:, None, :].expand(-1, n_traj, -1)
    groups = goals.shape[0]
    noise = torch.randn(groups, n_traj, horizon, 2, generator=generator, dtype=torch.float64).to(device)
    env = VecPointNav2D(goals.to(device), oracle=oracle, **env_cfg)
    obs_dim = 4 if oracle else 2
    obs_buf = torch.zeros(groups, n_traj, horizon, obs_dim, dtype=torch.float64, device=device)
    act_buf = torch.zeros(groups, n_traj, horizon, 2, dtype=torch.float64, device=device)
    dist_buf = torch.zeros(groups, n_traj, horizon, dtype=torch.float64, device=device)
    mask = torch.zeros(groups, n_traj, horizon, dtype=torch.bool, device=device)
    alive = torch.ones(groups, n_traj, dtype=torch.bool, device=device)
    obs = env.reset()
    for t in range(horizon):
        mean, log_std = pol.forward(params, obs.to(torch.float32), nonlinearity)
        action = mean.double() + torch.exp(log_std).double() * noise[:, :, t]
        next_obs, _, distance, terminated = env.step(action, alive)
        obs_buf[:, :, t], act_buf[:, :, t], dist_buf[:, :, t], mask[:, :, t] = obs, action, distance, alive
        alive = alive & ~terminated
        obs = next_obs
        if not alive.any():
            break
    return Batch(obs_buf, act_buf, dist_buf, mask, goals.to(device), env_cfg["reward"], ~alive)


def sample_budget(params, budget, env_cfg, nonlinearity, generator, device, goal_range, chunk=50):
    """Whole trajectories, each with a new goal, until at least `budget` transitions (oracle, one group).

    Same rule as rllab's parallel sampler (collect paths until the transition count reaches the budget).
    Trajectories are simulated in parallel chunks and taken in order; the rest of the last chunk is dropped.
    """
    taken, total = [], 0
    while total < budget:
        goals = uniform_goals((1, chunk), goal_range, generator)
        batch = sample(params, goals, chunk, env_cfg, nonlinearity, generator, device, oracle=True)
        cumulative = torch.cumsum(batch.lengths[0], 0) + total
        reached = torch.nonzero(cumulative >= budget)
        count = int(reached[0]) + 1 if len(reached) else chunk
        taken.append(batch.select(count))
        total = int(cumulative[count - 1])
    return concat(taken)


# ----------------------------------------------------------------------------------------------- losses


@dataclass
class Data:
    """Inputs of the policy-gradient losses, flattened to (T, N*H): float32 like the TF placeholders."""
    obs: torch.Tensor
    actions: torch.Tensor
    advantages: torch.Tensor
    mask: torch.Tensor


def prepare(batch, algo_cfg):
    """process_samples for each group (in-sample baseline, normalized advantages), then flatten."""
    processed = bl.process(batch.obs, batch.rewards(), batch.mask, algo_cfg["discount"],
                           algo_cfg.get("gae_lambda", 1.0), algo_cfg["baseline_reg"],
                           algo_cfg["center_advantages"])
    groups = batch.obs.shape[0]
    return Data(batch.obs.reshape(groups, -1, batch.obs.shape[-1]).float(),
                batch.actions.reshape(groups, -1, batch.actions.shape[-1]).float(),
                processed["advantages"].reshape(groups, -1).float(),
                batch.mask.reshape(groups, -1).float())


def vpg_loss(params, data, nonlinearity):
    """-mean(log pi(a|s) * A) over the valid steps of each group; one value per group."""
    mean, log_std = pol.forward(params, data.obs, nonlinearity)
    logli = pol.log_likelihood(data.actions, mean, log_std)
    return -(logli * data.advantages * data.mask).sum(-1) / data.mask.sum(-1)


def _with_grad(params):
    if any(v.requires_grad for v in params.values()):
        return params
    return {k: v.detach().requires_grad_() for k, v in params.items()}


def adapt(params, data, alpha, nonlinearity, first_order=True, create_graph=False):
    """One inner REINFORCE step per group: theta'_i = theta - alpha * grad L_i(theta) (Eq. 1, Sec. 2.2).

    params: shared (expanded to one copy per group) or per-group. With create_graph=True and
    first_order=False the step stays differentiable (MAML, 2nd order); otherwise grad L_i is a constant
    (FOMAML, stop_grad in maml_minimal_gauss_mlp_policy.py:293-294).
    """
    with torch.enable_grad():
        params = _with_grad(params)
        per_group = params if pol.is_batched(params) else pol.expand(params, data.obs.shape[0])
        losses = vpg_loss(per_group, data, nonlinearity)
        grads = torch.autograd.grad(losses.sum(), list(per_group.values()),
                                    create_graph=create_graph and not first_order)
    return {k: v - alpha * g for (k, v), g in zip(per_group.items(), grads, strict=True)}


@dataclass
class OldPolicy:
    mean: torch.Tensor
    log_std: torch.Tensor
    logli: torch.Tensor


def old_policy(params, data, nonlinearity):
    with torch.no_grad():
        mean, log_std = pol.forward(params, data.obs, nonlinearity)
        return OldPolicy(mean, log_std, pol.log_likelihood(data.actions, mean, log_std))


def surrogate_and_kl(new_params, data, old, nonlinearity):
    """TRPO objective and constraint (maml_npo.py:117-124, 131): mean over groups of -mean(ratio * A);
    KL(old || new) averaged over all valid transitions of all groups (reduce_mean(concat(kls)))."""
    mean, log_std = pol.forward(new_params, data.obs, nonlinearity)
    ratio = torch.exp(pol.log_likelihood(data.actions, mean, log_std) - old.logli)
    surr = (-(ratio * data.advantages * data.mask).sum(-1) / data.mask.sum(-1)).mean()
    kl = (pol.kl(old.mean, old.log_std, mean, log_std) * data.mask).sum() / data.mask.sum()
    return surr, kl


# ----------------------------------------------------------------------------------------- TRPO wrappers


def _trpo(theta, objective, train_cfg):
    """Run one TRPO step on the flat parameters. objective(params, differentiable) -> (surrogate, kl)."""
    flat = pol.flatten(theta).detach()

    def evaluate(v):
        params = pol.unflatten(v.detach(), theta)
        surr, kl = objective(params, False)
        return float(surr.detach()), float(kl.detach())

    def gradient(v, which):
        leaf = v.detach().clone().requires_grad_()
        with torch.enable_grad():
            surr, kl = objective(pol.unflatten(leaf, theta), True)
            grad, = torch.autograd.grad(surr if which == 0 else kl, leaf)
        return grad.detach()

    new_flat, info = trpo_step(
        flat, lambda v: evaluate(v)[0], lambda v: gradient(v, 0), lambda v: gradient(v, 1), evaluate,
        max_kl=train_cfg["max_kl"], cg_iters=train_cfg["cg_iters"], reg_coeff=train_cfg["cg_reg"],
        backtrack_ratio=train_cfg["backtrack_ratio"], max_backtracks=train_cfg["max_backtracks"],
        base_eps=train_cfg["hvp_base_eps"])
    if info["rejected"]:
        info["kl_after"] = evaluate(new_flat)[1]
    return {k: v.clone() for k, v in pol.unflatten(new_flat, theta).items()}, info


# ------------------------------------------------------------------------------------------- utilities


def new_policy(config, generator, device, obs_dim=None, act_dim=None):
    """Nav2D by default (obs 2, or 4 for the oracle; act 2); locomotion passes its dimensions."""
    p = config["policy"]
    if obs_dim is None:
        obs_dim = 4 if config["method"] == "oracle" else 2
    return pol.to(pol.init_params(obs_dim, p["hidden"], act_dim or 2, p["init_std"], generator), device)


def _log_iteration(it, total, row):
    parts = [f"it {it:4d}/{total}"]
    for key, fmt in (("pre_return", "pre {:9.3f}"), ("post_return", "post {:9.3f}"),
                     ("loss_before", "loss {:+.4f}"), ("loss_after", "-> {:+.4f}"), ("kl_after", "KL {:.5f}"),
                     ("backtracks", "bt {:2d}"), ("seconds", "{:.2f} s")):
        if row.get(key) is not None:
            parts.append(fmt.format(row[key]))
    if row.get("rejected"):
        parts.append("RECHAZADO (" + ", ".join(row["reasons"]) + ")")
    print(" | ".join(parts), flush=True)


class BestTracker:
    """Keep the parameters that produced the best average return (the ones used to sample it)."""

    def __init__(self):
        self.value, self.iteration, self.params = -math.inf, None, None

    def update(self, value, iteration, params):
        if value > self.value:
            self.value, self.iteration, self.params = value, iteration, pol.detach(params)


# ------------------------------------------------------------------------------------------- training


def train_maml(config, device, generator, theta):
    """N*-MAML, N1-FOMAML, N1-MAML-ADAM. Alg. 3 with one inner step."""
    env_cfg, algo, train = config["env"], config["algorithm"], config["training"]
    nonlin = config["policy"]["nonlinearity"]
    assert train["inner_steps"] == 1, "Solo está implementado 1 paso interno (Sección 5.3)"
    alpha, first_order = train["alpha"], train["first_order"]
    optimizer = None
    if train["meta_optimizer"] == "adam":
        theta = {k: v.clone().requires_grad_() for k, v in theta.items()}
        optimizer = torch.optim.Adam(theta.values(), lr=train["meta_lr"])
    history, best = [], BestTracker()
    for it in range(train["iterations"]):
        start = time.perf_counter()
        goals = uniform_goals((train["tasks"],), env_cfg["goal_range"], generator)
        pre = sample(theta, goals, train["trajectories"], env_cfg, nonlin, generator, device)
        pre_data = prepare(pre, algo)
        adapted = pol.detach(adapt(theta, pre_data, alpha, nonlin))
        post = sample(adapted, goals, train["trajectories"], env_cfg, nonlin, generator, device)
        post_data = prepare(post, algo)
        old = old_policy(adapted, post_data, nonlin)
        row = {"iteration": it, "pre_return": float(pre.returns().mean()),
               "post_return": float(post.returns().mean()),
               "pre_trajectories": int(pre.mask.shape[0] * pre.mask.shape[1]),
               "pre_length": float(pre.lengths.double().mean()), "post_length": float(post.lengths.double().mean())}
        best.update(row["post_return"], it, theta)

        def objective(params, differentiable):
            new = adapt(params, pre_data, alpha, nonlin, first_order, create_graph=differentiable)
            return surrogate_and_kl(new, post_data, old, nonlin)

        if optimizer is None:
            theta, info = _trpo(theta, objective, train)
            row.update(info)
        else:
            optimizer.zero_grad()
            surr, kl = objective(theta, True)
            surr.backward()
            optimizer.step()
            with torch.no_grad():
                after, kl_after = objective(pol.detach(theta), False)
            row.update(loss_before=float(surr.detach()), loss_after=float(after.detach()),
                       kl_after=float(kl_after.detach()))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        row["seconds"] = time.perf_counter() - start
        history.append(row)
        _log_iteration(it, train["iterations"], row)
    return {"last": pol.detach(theta), "best": best.params, "best_iteration": best.iteration,
            "best_value": best.value, "selection": "post_return", "history": history}


def train_pretrain(config, device, generator, theta):
    """N*-PRE: the same algorithm with use_maml=False: Adam(1e-3), one step on the pre-update loss."""
    env_cfg, algo, train = config["env"], config["algorithm"], config["training"]
    nonlin = config["policy"]["nonlinearity"]
    theta = {k: v.clone().requires_grad_() for k, v in theta.items()}
    optimizer = torch.optim.Adam(theta.values(), lr=train["lr"])
    history, best = [], BestTracker()
    for it in range(train["iterations"]):
        start = time.perf_counter()
        goals = uniform_goals((train["tasks"],), env_cfg["goal_range"], generator)
        pre = sample(theta, goals, train["trajectories"], env_cfg, nonlin, generator, device)
        data = prepare(pre, algo)
        row = {"iteration": it, "pre_return": float(pre.returns().mean()),
               "pre_length": float(pre.lengths.double().mean())}
        best.update(row["pre_return"], it, theta)
        optimizer.zero_grad()
        loss = vpg_loss(theta, data, nonlin).mean()  # reduce_mean(stack(all_surr_objs[0]))
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            row.update(loss_before=float(loss.detach()), loss_after=float(vpg_loss(theta, data, nonlin).mean()))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        row["seconds"] = time.perf_counter() - start
        history.append(row)
        _log_iteration(it, train["iterations"], row)
    return {"last": pol.detach(theta), "best": best.params, "best_iteration": best.iteration,
            "best_value": best.value, "selection": "pre_return", "history": history}


def train_oracle(config, device, generator, theta):
    """N*-ORACLE: plain TRPO (trpo_point.py), budget of 1 000 transitions, a new goal per trajectory."""
    env_cfg, algo, train = config["env"], config["algorithm"], config["training"]
    nonlin = config["policy"]["nonlinearity"]
    history, best = [], BestTracker()
    for it in range(train["iterations"]):
        start = time.perf_counter()
        batch = sample_budget(theta, train["transitions"], env_cfg, nonlin, generator, device,
                              env_cfg["goal_range"])
        data = prepare(batch, algo)  # one group: baseline and normalization over the whole batch
        old = old_policy(theta, data, nonlin)
        row = {"iteration": it, "pre_return": float(batch.returns().mean()),
               "pre_trajectories": int(batch.mask.shape[1]), "transitions": int(batch.mask.sum()),
               "pre_length": float(batch.lengths.double().mean())}
        best.update(row["pre_return"], it, theta)
        theta, info = _trpo(theta, lambda params, _: surrogate_and_kl(params, data, old, nonlin), train)
        row.update(info)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        row["seconds"] = time.perf_counter() - start
        history.append(row)
        _log_iteration(it, train["iterations"], row)
    return {"last": pol.detach(theta), "best": best.params, "best_iteration": best.iteration,
            "best_value": best.value, "selection": "pre_return", "history": history}


def train_sanity(config, device, generator, theta):
    """N0-SANITY (gate G1): VPG + baseline on one fixed goal, Adam. Not a result."""
    env_cfg, algo, train = config["env"], config["algorithm"], config["training"]
    nonlin = config["policy"]["nonlinearity"]
    theta = {k: v.clone().requires_grad_() for k, v in theta.items()}
    optimizer = torch.optim.Adam(theta.values(), lr=train["lr"])
    goal = torch.tensor([train["goal"]], dtype=torch.float64)
    history = []
    for it in range(train["iterations"]):
        start = time.perf_counter()
        batch = sample(theta, goal, train["trajectories"], env_cfg, nonlin, generator, device)
        data = prepare(batch, algo)
        optimizer.zero_grad()
        loss = vpg_loss(theta, data, nonlin).mean()
        loss.backward()
        optimizer.step()
        row = {"iteration": it, "pre_return": float(batch.returns().mean()), "loss_before": float(loss.detach()),
               "pre_length": float(batch.lengths.double().mean()), "seconds": time.perf_counter() - start}
        history.append(row)
        _log_iteration(it, train["iterations"], row)
    window = train["gate_window"]
    first = float(np.mean([r["pre_return"] for r in history[:window]]))
    last = float(np.mean([r["pre_return"] for r in history[-window:]]))
    improvement = 1 - abs(last) / abs(first) if first else float("nan")
    gate = {"first_window_mean": first, "last_window_mean": last, "improvement": improvement,
            "threshold": train["gate_improvement"], "passed": bool(improvement >= train["gate_improvement"])}
    return {"last": pol.detach(theta), "best": None, "best_iteration": None, "best_value": None,
            "selection": None, "history": history, "gate": gate}


TRAINERS = {"maml": train_maml, "pretrain": train_pretrain, "oracle": train_oracle, "sanity": train_sanity}


def train(config, device, seed):
    """Dispatch by config['method']. Generators on CPU: goals, noise and initialization."""
    generator = torch.Generator().manual_seed(seed)
    theta = new_policy(config, generator, device)
    return TRAINERS[config["method"]](copy.deepcopy(config), device, generator, theta)
