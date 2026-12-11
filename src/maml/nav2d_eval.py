"""Official test protocol of the 2D navigation (maml_examples/test_maml_point.py).

- 40 test goals: np.random.seed(1); np.random.uniform(-0.5, 0.5, size=(40, 2)) (:26-28), the same for
  every method and seed;
- per goal: load the model and run VPG with plain gradient descent, one step per iteration on the whole
  batch, baseline refitted each iteration and normalized advantages (vpg.py, batch_polopt.py);
- 40 trajectories per step [PAPER Sec. 5.3] (the code uses 4 000 transitions);
- returns at steps 0 to 4 (n_itr = 5): the undiscounted average return of the trajectories sampled at
  that step, before that step's update (AverageReturn);
- step size: alpha_first for the first update and alpha_rest for the next ones (FirstOrderOptimizer with
  init_learning_rate, first_order_optimizer.py:54-56, 133-137);
- oracle: no adaptation, one evaluation (n_itr = 1).
All goals are evaluated at once (one parameter copy per goal); each copy adapts on its own data only.
"""

import numpy as np
import torch

from maml import policy as pol
from maml.maml_rl import adapt, prepare, sample
from maml.nav2d_env import evaluation_goals

OTHER_REWARD = {"dist2": "dist", "dist": "dist2"}


def random_policies(config, seed, num_goals, device):
    """N*-RANDOM: a new policy per goal (test_maml_point.py:56-60), tanh, Xavier, std 1.0.

    [DEDUCIDO]: the seed of goal i is derived from (seed, i).
    """
    p = config["policy"]
    per_goal = [pol.init_params(2, p["hidden"], 2, p["init_std"],
                                torch.Generator().manual_seed(1_000_003 * (seed + 1) + i))
                for i in range(num_goals)]
    return pol.to({k: torch.stack([q[k] for q in per_goal]) for k in per_goal[0]}, device)


def evaluate(params, config, device, seed, goals=None):
    """Run the protocol for one model. params: shared dict (None for N*-RANDOM).

    goals: optional (G, 2) array of test goals (E3: goals outside the training square); None
    uses the official ones (evaluation_goals), exactly as before.
    Returns numpy arrays: returns[s, g, n] (reward of the spec), returns_other[s, g, n] (the other
    reward on the same trajectories: for N1 this is -dist, the scale of Table 4), lengths[s, g, n], and the
    trajectory 0 of the figure goal at each step (observations, as in make_paths_plot.py). Also (spec
    03/E3; run_nav2d.py does not store them): final_distance[s, g, n] = ||s_T - g|| after the last action
    (distance at index lengths - 1, not obs) and terminated[s, g, n] (the environment ended the episode).
    """
    ev, env_cfg, algo = config["evaluation"], config["env"], config["algorithm"]
    oracle = config["method"] == "oracle"
    nonlin = config["policy"]["nonlinearity"]
    if goals is None:
        goals_np = evaluation_goals(ev["goals"], ev["goals_seed"], env_cfg["goal_range"])
    else:
        goals_np = np.asarray(goals, dtype=np.float64)
    goals = torch.from_numpy(goals_np)
    if params is None:
        current = random_policies(config, seed, len(goals), device)
    else:
        current = {k: v.detach().to(device).clone() for k, v in pol.expand(params, len(goals)).items()}
    n_returns = 1 if oracle else ev["steps"] + 1
    generator = torch.Generator().manual_seed(ev["seed"])
    other = OTHER_REWARD[env_cfg["reward"]]
    returns, returns_other, lengths, paths, path_lengths = [], [], [], [], []
    final_distance, terminated = [], []
    figure_goal = ev["figure_goal"]
    for step in range(n_returns):
        batch = sample(current, goals, ev["trajectories"], env_cfg, nonlin, generator, device, oracle=oracle)
        returns.append(batch.returns().cpu().numpy())
        returns_other.append(batch.returns(other).cpu().numpy())
        lengths.append(batch.lengths.cpu().numpy())
        last = (batch.lengths - 1).clamp(min=0)[..., None]
        final_distance.append(batch.distance.gather(-1, last)[..., 0].cpu().numpy())
        terminated.append(batch.terminated.cpu().numpy())
        if figure_goal < len(goals):
            paths.append(batch.obs[figure_goal, 0, :, :2].cpu().numpy())
            path_lengths.append(int(batch.lengths[figure_goal, 0]))
        if step < n_returns - 1:
            alpha = ev["alpha_first"] if step == 0 else ev["alpha_rest"]
            current = pol.detach(adapt(current, prepare(batch, algo), alpha, nonlin))
    return {"goals": goals_np, "returns": np.stack(returns), "returns_other": np.stack(returns_other),
            "lengths": np.stack(lengths), "figure_path": np.stack(paths) if paths else np.zeros((0, 0, 2)),
            "figure_path_length": np.array(path_lengths), "other_reward": other,
            "final_distance": np.stack(final_distance), "terminated": np.stack(terminated)}


def summarize(result):
    """Average return per goal (mean over its trajectories), then mean over goals, per step.

    ci95 = 1.96 * std(ddof=1) / sqrt(goals) over the per-goal averages [NUESTRO].
    """
    out = {}
    for key in ("returns", "returns_other"):
        per_goal = result[key].mean(-1)  # (steps, goals)
        n = per_goal.shape[1]
        std = per_goal.std(1, ddof=1) if n > 1 else np.zeros(per_goal.shape[0])
        out[key] = {"mean": per_goal.mean(1).tolist(), "median": np.median(per_goal, 1).tolist(),
                    "std": std.tolist(), "ci95": (1.96 * std / np.sqrt(n)).tolist(), "goals": n}
    out["mean_length"] = result["lengths"].mean((1, 2)).tolist()
    out["other_reward"] = result["other_reward"]
    return out
