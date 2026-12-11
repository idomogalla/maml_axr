"""Test protocol of the locomotion tasks (maml_examples/test_maml_*.py).

- 40 test goals: np.random.seed(1) (seed 2 in AD); np.random.uniform(0, high, size=(40,)), the same for
  every method, family and seed;
- per goal: VPG from the loaded model, one plain gradient step per iteration on the batch of that goal
  (baseline refitted every iteration, normalized advantages); n_itr = 4 gives the returns at steps 0-3,
  each the AverageReturn (undiscounted) of the paths sampled before that step's update;
- step size: alpha_first for the first update, alpha_first * c for the next ones (c = 0.5, or 0.01 in
  the code's AD test);
- samples per step: 'exact' trajectories (L1) or a transition budget per goal (L2);
- oracle: no adaptation (n_itr = 1), step 0 only;
- returns_other [NUESTRO]: the other family's reward on the same paths.
All goals run at once, one parameter copy per goal; each copy adapts on its own goal's data only.
"""

import numpy as np
import torch

from maml import policy as pol
from maml.locomotion_env import act_dim, evaluation_goals, obs_dim
from maml.loco_sampler import to_data
from maml.maml_loco import OTHER, PHASE_EVAL, sampling_kwargs
from maml.maml_rl import adapt


def random_policies(config, seed, num_goals, device):
    """*-RANDOM: a new ReLU policy per goal (test_maml_*.py build GaussianMLPPolicy inside the goal loop).

    [DEDUCIDO] as in Nav2D: the generator of goal i is derived from (seed, i), one
    network per goal in the four tasks.
    """
    p, task = config["policy"], config["task"]
    per_goal = [pol.init_params(obs_dim(task), p["hidden"], act_dim(task), p["init_std"],
                                torch.Generator().manual_seed(1_000_003 * (seed + 1) + i))
                for i in range(num_goals)]
    return pol.to({k: torch.stack([q[k] for q in per_goal]) for k in per_goal[0]}, device)


def evaluate(params, config, sampler, device, seed, protocol, alpha_first=None):
    """Run the protocol (a config 'evaluation' block) for one model (None = random policies).

    Returns arrays (steps, goals): returns, returns_other, transitions, paths; and the goals.
    """
    task, family = config["task"], config["family"]
    oracle = config["method"] == "oracle"
    nonlin = config["policy"]["nonlinearity"]
    horizon = config["env"]["horizon"]
    goals = evaluation_goals(task, protocol["goals"], protocol["goals_seed"])
    G = len(goals)
    if params is None:
        current = random_policies(config, seed, G, device)
    else:
        current = {k: v.detach().to(device).clone() for k, v in pol.expand(pol.to(params, device), G).items()}
    alpha_first = protocol["alpha_first"] if alpha_first is None else alpha_first
    n_returns = 1 if oracle else protocol["steps"] + 1
    kw = sampling_kwargs(protocol["sampling"], horizon)
    sampling_seed = protocol["sampling_seed"]
    out = {k: [] for k in ("returns", "returns_other", "transitions", "paths")}
    for step in range(n_returns):
        keys = [[PHASE_EVAL, g if sampling_seed == "goal" else int(sampling_seed), step] for g in range(G)]
        batch = sampler.sample(current, keys, goals, oracle=oracle, **kw)
        out["returns"].append(batch.per_group_return(family))
        out["returns_other"].append(batch.per_group_return(OTHER[family]))
        out["transitions"].append([int(g.lengths.sum()) for g in batch.groups])
        out["paths"].append([len(g.lengths) for g in batch.groups])
        if step < n_returns - 1:
            alpha = alpha_first if step == 0 else alpha_first * protocol["alpha_rest_factor"]
            current = pol.detach(adapt(current, to_data(batch, config["algorithm"], device), alpha, nonlin))
    result = {k: np.array(v) for k, v in out.items()}
    result["goals"] = goals
    return result


def summarize(result):
    """Mean over goals per step, with 1.96 * std(ddof=1) / sqrt(goals) [NUESTRO]."""
    out = {}
    for key in ("returns", "returns_other"):
        per_goal = result[key]  # (steps, goals)
        n = per_goal.shape[1]
        std = per_goal.std(1, ddof=1) if n > 1 else np.zeros(per_goal.shape[0])
        out[key] = {"mean": per_goal.mean(1).tolist(), "median": np.median(per_goal, 1).tolist(),
                    "std": std.tolist(), "ci95": (1.96 * std / np.sqrt(n)).tolist(), "goals": n}
    out["mean_transitions_per_goal"] = result["transitions"].mean(1).tolist()
    out["mean_paths_per_goal"] = result["paths"].mean(1).tolist()
    return out
