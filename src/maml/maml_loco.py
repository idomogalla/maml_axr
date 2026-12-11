"""Training loops of the locomotion experiments: MAML-TRPO, plain TRPO (pretrained and oracle) and the gate.

Reuses the policy-gradient pieces of the Nav2D replication (maml.maml_rl: inner REINFORCE step, TRPO surrogate and KL,
TRPO step with finite-difference Hessian-vector products), on batches sampled by maml.loco_sampler.

Resumable: every random draw comes from a generator keyed by
(seed, iteration, phase, group, path), so resuming from a checkpoint repeats exactly what an uninterrupted
run would do (test F6). The checkpoint is written every `checkpoint_every` iterations (temporary file +
rename) with the parameters, the curves, the best model so far and the snapshots.

Iteration indices follow rllab: iteration `it` samples with the current parameters and then updates them;
the snapshot itr_N holds the parameters after the update of iteration N (N + 1 updates), as
batch_maml_polopt.py:189-194 and batch_polopt.py:134-141 save them.
"""

import time
from pathlib import Path

import numpy as np
import torch

from maml import policy as pol
from maml.locomotion_env import TASKS, act_dim, direction, obs_dim, sample_goals
from maml.loco_sampler import Sampler, merge, to_data
from maml.maml_rl import BestTracker, _trpo, adapt, old_policy, surrogate_and_kl

# Phases of the generator keys.
PHASE_PRE, PHASE_POST, PHASE_TRPO, PHASE_GOALS, PHASE_FIXED_GOALS, PHASE_EVAL = 0, 1, 2, 3, 4, 5
OTHER = {"L1": "L2", "L2": "L1"}


def group_keys(seed, iteration, phase, groups):
    return [[seed, iteration, phase, g] for g in range(groups)]


def sampling_kwargs(sampling, horizon, groups=1):
    """{'mode': 'exact', 'trajectories': N} -> N whole trajectories per group;
    {'mode': 'budget', 'trajectories': N} -> N * H transitions per group (batch_size of the code is
    N * max_path_length), split evenly among `groups` when several fixed goals share one budget."""
    n = int(sampling["trajectories"])
    if sampling["mode"] == "exact":
        return {"mode": "exact", "trajectories": n}
    transitions = n * horizon // groups
    return {"mode": "budget", "transitions": transitions, "slots": -(-transitions // horizon)}


def slots_needed(sampling, horizon, groups):
    kw = sampling_kwargs(sampling, horizon)
    per_group = kw.get("trajectories") or kw["slots"]
    return groups * per_group


def new_policy(config, generator, device):
    task, oracle = config["task"], config["method"] == "oracle"
    p = config["policy"]
    params = pol.init_params(obs_dim(task, oracle), p["hidden"], act_dim(task), p["init_std"], generator)
    return pol.to(params, device)


def capacity_of(config):
    """Most robots any phase of this run (training and evaluation) simulates at once."""
    h = config["env"]["horizon"]
    needs = []
    train = config.get("training") or {}
    if config["method"] == "maml":
        needs.append(slots_needed(train["sampling"], h, train["tasks"]))
    elif train.get("sampling"):
        fixed = train.get("fixed_goals") or 1
        kw = sampling_kwargs(train["sampling"], h, fixed)
        needs.append(fixed * kw["slots"] if kw["mode"] == "budget" else fixed * kw["trajectories"])
    ev = config.get("evaluation")
    if ev:
        for sampling in (ev["sampling"], config["evaluation_other"]["sampling"]):
            needs.append(slots_needed(sampling, h, ev["goals"]))
    return max(needs)


def make_sampler(config, device, workers=None, overlap=True):
    return Sampler(config["task"], config["family"], capacity_of(config), workers=workers,
                   comvel=config["env"].get("comvel", "literal"), horizon=config["env"]["horizon"],
                   device=device, nonlinearity=config["policy"]["nonlinearity"], overlap=overlap)


def _std(theta):
    return float(torch.exp(theta["log_std"].detach()).mean())


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _save(path, state):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def _cpu(params):
    return None if params is None else {k: v.detach().cpu().clone() for k, v in params.items()}


def _log(config, it, total, row):
    parts = [f"{config['spec']} it {it:4d}/{total}"]
    for key, fmt in (("pre_return", "pre {:9.2f}"), ("post_return", "post {:9.2f}"), ("std", "std {:.3f}"),
                     ("kl_after", "KL {:.5f}"), ("backtracks", "bt {:2d}"), ("transitions", "{:d} trans."),
                     ("sample_seconds", "muestreo {:.1f} s"), ("seconds", "total {:.1f} s")):
        if row.get(key) is not None:
            parts.append(fmt.format(row[key]))
    if row.get("rejected"):
        parts.append("RECHAZADO (" + ", ".join(row["reasons"]) + ")")
    print(" | ".join(parts), flush=True)


class Trainer:
    """State of one training run; `run(stop_at)` advances it, saving checkpoints if `checkpoint` is set."""

    def __init__(self, config, device, sampler, checkpoint=None):
        self.config, self.device, self.sampler, self.checkpoint = config, device, sampler, checkpoint
        self.train = config["training"]
        self.family, self.task = config["family"], config["task"]
        self.nonlin = config["policy"]["nonlinearity"]
        self.horizon = config["env"]["horizon"]
        self.seed = int(config["seed"])
        self.state = None
        if checkpoint is not None and Path(checkpoint).is_file():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.state = saved
            self.state["theta"] = pol.to(saved["theta"], device)
            print(f"Retomando desde la iteración {saved['iteration']} (checkpoint {checkpoint})", flush=True)
        if self.state is None:
            generator = torch.Generator().manual_seed(self.seed)  # CPU generator
            self.state = {"iteration": 0, "theta": new_policy(config, generator, device), "history": [],
                          "best": None, "best500": None, "snapshots": {}, "sessions": 0,
                          "fixed_goals": self._fixed_goals()}
        self.state["sessions"] += 1

    def _fixed_goals(self):
        """L2-PRE: 1 fixed goal (cheetah) or 8 (ant), drawn once [SIN EVIDENCIA 5]."""
        if self.train.get("goal") is not None:  # L0-SANITY: one fixed goal given in the config
            return [float(self.train["goal"])]
        count = self.train.get("fixed_goals")
        if not count:
            return None
        return sample_goals(self.task, np.random.default_rng([self.seed, 0, PHASE_FIXED_GOALS]), count).tolist()

    # ------------------------------------------------------------------------------------------ steps

    def _maml_iteration(self, it, theta):
        train, algo = self.train, self.config["algorithm"]
        goals = sample_goals(self.task, np.random.default_rng([self.seed, it, PHASE_GOALS]), train["tasks"])
        kw = sampling_kwargs(train["sampling"], self.horizon)
        t0 = time.perf_counter()
        pre = self.sampler.sample(theta, group_keys(self.seed, it, PHASE_PRE, train["tasks"]), goals, **kw)
        t1 = time.perf_counter()
        pre_data = to_data(pre, algo, self.device)
        adapted = pol.detach(adapt(theta, pre_data, train["alpha"], self.nonlin))
        t2 = time.perf_counter()
        post = self.sampler.sample(adapted, group_keys(self.seed, it, PHASE_POST, train["tasks"]), goals, **kw)
        t3 = time.perf_counter()
        post_data = to_data(post, algo, self.device)
        old = old_policy(adapted, post_data, self.nonlin)
        _sync(self.device)
        t3b = time.perf_counter()
        first_order = train.get("first_order", False)

        def objective(params, differentiable):
            new = adapt(params, pre_data, train["alpha"], self.nonlin, first_order, create_graph=differentiable)
            return surrogate_and_kl(new, post_data, old, self.nonlin)

        new_theta, info = _trpo(theta, objective, train)
        _sync(self.device)
        t4 = time.perf_counter()
        other = OTHER[self.family]
        row = {"pre_return": pre.average_return(), "post_return": post.average_return(),
               "pre_return_other": pre.average_return(other), "post_return_other": post.average_return(other),
               "transitions": pre.transitions + post.transitions, "pre_paths": pre.paths, "post_paths": post.paths,
               "pre_length": pre.transitions / pre.paths, "post_length": post.transitions / post.paths,
               "sample_seconds": (t1 - t0) + (t3 - t2), "process_seconds": (t2 - t1) + (t3b - t3),
               "policy_seconds": pre.stats["policy_seconds"] + post.stats["policy_seconds"],
               "physics_wait_seconds": pre.stats["physics_wait_seconds"] + post.stats["physics_wait_seconds"],
               "launched_paths": pre.stats["launched_paths"] + post.stats["launched_paths"],
               "trpo_seconds": None, "selection_value": None}
        row.update(info)
        row["trpo_seconds"] = t4 - t3b
        row["selection_value"] = row["post_return"]  # as in Nav2D
        return new_theta, row

    def _trpo_iteration(self, it, theta):
        """Plain TRPO (cluster_trpo_*.py): one group, baseline and normalization over the whole batch."""
        train, algo = self.train, self.config["algorithm"]
        oracle = self.config["method"] == "oracle"
        fixed = self.state["fixed_goals"]
        t0 = time.perf_counter()
        if fixed:  # L2-PRE: fixed goals, the budget split evenly among them, then one batch
            kw = sampling_kwargs(train["sampling"], self.horizon, len(fixed))
            batch = merge(self.sampler.sample(theta, group_keys(self.seed, it, PHASE_TRPO, len(fixed)),
                                              np.array(fixed), **kw))
        else:  # a new goal for every path (L1-PRE, and the oracles of both families)
            kw = sampling_kwargs(train["sampling"], self.horizon)
            batch = self.sampler.sample(theta, group_keys(self.seed, it, PHASE_TRPO, 1), None, oracle=oracle,
                                        path_goals=True, **kw)
        t1 = time.perf_counter()
        data = to_data(batch, algo, self.device)
        old = old_policy(theta, data, self.nonlin)
        _sync(self.device)
        t1b = time.perf_counter()
        new_theta, info = _trpo(theta, lambda params, _: surrogate_and_kl(params, data, old, self.nonlin), train)
        _sync(self.device)
        t2 = time.perf_counter()
        row = {"pre_return": batch.average_return(), "pre_return_other": batch.average_return(OTHER[self.family]),
               "transitions": batch.transitions, "pre_paths": batch.paths,
               "pre_length": batch.transitions / batch.paths, "sample_seconds": t1 - t0,
               "process_seconds": t1b - t1,
               "policy_seconds": batch.stats["policy_seconds"], "physics_wait_seconds": batch.stats["physics_wait_seconds"],
               "launched_paths": batch.stats["launched_paths"]}
        row.update(info)
        row["trpo_seconds"] = t2 - t1b
        row["selection_value"] = row["pre_return"]
        return new_theta, row

    # -------------------------------------------------------------------------------------------- run

    def run(self, stop_at=None):
        s, train = self.state, self.train
        total = int(train["iterations"])
        last = min(total, stop_at) if stop_at else total
        step = self._maml_iteration if self.config["method"] == "maml" else self._trpo_iteration
        every = int(train.get("checkpoint_every", 25))
        snapshot_every = train.get("snapshot_every")
        extra_snapshots = set(train.get("extra_snapshots", []))
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        for it in range(s["iteration"], last):
            start = time.perf_counter()
            theta = s["theta"]
            new_theta, row = step(it, theta)
            row["iteration"], row["std"] = it, _std(theta)
            row["std_per_dim"] = torch.exp(theta["log_std"].detach()).cpu().tolist()  # P3: collapse of std
            # best model: the parameters that produced the selection value (they sampled it)
            if s["best"] is None or row["selection_value"] > s["best"]["value"]:
                s["best"] = {"value": row["selection_value"], "iteration": it, "params": _cpu(theta)}
            if it < 500 and (s["best500"] is None or row["selection_value"] > s["best500"]["value"]):
                s["best500"] = {"value": row["selection_value"], "iteration": it, "params": _cpu(theta)}
            s["theta"] = new_theta
            if (snapshot_every and it % int(snapshot_every) == 0) or it in extra_snapshots:
                s["snapshots"][it] = _cpu(new_theta)
            row["seconds"] = time.perf_counter() - start
            s["history"].append(row)
            s["iteration"] = it + 1
            _log(self.config, it, total, row)
            if not bool(torch.isfinite(pol.flatten(new_theta)).all()):
                raise FloatingPointError(f"Parámetros no finitos en la iteración {it}")
            if self.checkpoint is not None and ((it + 1) % every == 0 or it + 1 == last):
                _save(Path(self.checkpoint), {**s, "theta": _cpu(s["theta"])})
        return s

    def performance(self):
        rows = self.state["history"]
        out = {"seconds_per_iteration": float(np.mean([r["seconds"] for r in rows])) if rows else None,
               "sample_seconds_per_iteration": float(np.mean([r["sample_seconds"] for r in rows])) if rows else None,
               "trpo_seconds_per_iteration": float(np.mean([r["trpo_seconds"] for r in rows])) if rows else None,
               "policy_seconds_per_iteration": float(np.mean([r["policy_seconds"] for r in rows])) if rows else None,
               "physics_wait_seconds_per_iteration": (float(np.mean([r["physics_wait_seconds"] for r in rows]))
                                                      if rows else None),
               "transitions_per_second": (float(sum(r["transitions"] for r in rows) /
                                                sum(r["sample_seconds"] for r in rows)) if rows else None),
               "workers": self.sampler.sim.workers, "sessions": self.state["sessions"]}
        if self.device.type == "cuda":
            out["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
        return out


# ------------------------------------------------------------------------------------- model choice


def evaluated_models(config, state):
    """{label: params} of the models to test, the principal first.

    L1: 'best' (best average return during training, App. A.2) and 'last'.
    L2: the iteration the authors load ('itr_N', or 'last' when they load params.pkl), plus 'best' and
    'last'; MAML also 'it500' (after 500 updates) and 'best500' (best of the first 500 iterations).
    """
    choice = config["training"]["evaluated_model"]
    models = {}
    snapshots = state["snapshots"]
    if choice == "best":
        models["best"] = state["best"]["params"]
    elif choice == "last":
        models["last"] = _cpu(state["theta"])
    else:
        index = int(choice["snapshot"])
        if index not in snapshots:
            raise KeyError(f"No hay snapshot de la iteración {index} (hay {sorted(snapshots)})")
        models[f"itr_{index}"] = snapshots[index]
    models.setdefault("last", _cpu(state["theta"]))
    models.setdefault("best", state["best"]["params"])
    if config["family"] == "L2" and config["method"] == "maml" and config["training"]["iterations"] > 500:
        if 499 in snapshots:
            models["it500"] = snapshots[499]
        if state.get("best500"):
            models["best500"] = state["best500"]["params"]
    return models


def gate(history, window=5, threshold=50.0):
    """L0-SANITY: mean of the last `window` iterations > first `window` + threshold."""
    first = float(np.mean([r["pre_return"] for r in history[:window]]))
    last = float(np.mean([r["pre_return"] for r in history[-window:]]))
    return {"first_window_mean": first, "last_window_mean": last, "improvement": last - first,
            "threshold": threshold, "passed": bool(last - first > threshold)}


def sanity_goal(task):
    """L0-SANITY: forward direction (d = +1): a raw goal above the split (CD: 1.5 -> d = +1)."""
    goal = 1.5 if TASKS[task].kind == "direction" else 1.0
    assert TASKS[task].kind != "direction" or float(direction(task, goal)) == 1.0
    return goal
