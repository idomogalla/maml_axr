"""Shared pieces of the Nav2D experiments (E3, and later E4 and E5). Evaluation only.

- run_folder / load_nav2d_model: the trained models of the Nav2D replication, E1 and E9 (configs/<SPEC>.yaml decides
  the evaluated model: best, last or None for N*-RANDOM);
- evaluate_variant: nav2d_eval.evaluate with some evaluation values changed (and optional goals);
- ood_goals: the E3 goals in the ring [-1, 1]^2 minus [-0.5, 0.5]^2;
- relative_returns / optimal_return_floor / goal_stats / paired_difference: the E3 metrics.
Nothing here reads results/ except the model.pt of the run it loads.
"""

import copy
from pathlib import Path

import numpy as np
import torch

from maml import nav2d_eval
from maml.common import load_config
from maml.nav2d_env import reward_from_distance, scale_action, terminated_from_delta

POWER = {"dist": 1, "dist2": 2}
EVAL_KEYS = ("trajectories", "alpha_first", "alpha_rest", "goals", "figure_goal", "steps", "seed")


# ------------------------------------------------------------------------------------------- models


def run_folder(spec, seed, smoke=False, results_root=Path("results")):
    """Same rule as scripts/run_nav2d.py: results/02_nav2d/ or results/03_experimentos/<E*>/."""
    base = Path(results_root) / ("smoke" if smoke else "")
    experiment = Path("03_experimentos") / spec.split("-", 1)[0] if spec.startswith("E") else Path("02_nav2d")
    return base / experiment / spec / f"seed{seed}"


def load_nav2d_model(spec, seed, device, smoke=False, results_root=Path("results")):
    """(params on device, config, label). N*-RANDOM: (None, config, 'random') without reading model.pt.

    The model comes from the real run; only with smoke=True and no real run, from the smoke run.
    """
    config = load_config(spec)
    if config["method"] == "random":
        return None, config, "random"
    folder = run_folder(spec, seed, False, results_root)
    if smoke and not (folder / "model.pt").exists():
        folder = run_folder(spec, seed, True, results_root)
    label = config["training"]["evaluated_model"]
    ckpt = torch.load(folder / "model.pt", map_location=device, weights_only=True)
    if ckpt.get(label) is None:
        raise ValueError(f"{folder / 'model.pt'} no tiene el modelo '{label}'")
    return {k: v.to(device) for k, v in ckpt[label].items()}, config, label


def evaluate_variant(params, config, device, seed, overrides=None, goals=None):
    """nav2d_eval.evaluate on a copy of config with config['evaluation'] updated by overrides."""
    config = copy.deepcopy(config)
    for key, value in (overrides or {}).items():
        if key not in EVAL_KEYS:
            raise KeyError(f"Clave de evaluación no permitida: {key}")
        config["evaluation"][key] = value
    return nav2d_eval.evaluate(params, config, device, seed, goals=goals)


# -------------------------------------------------------------------------------------------- goals


def ood_goals(num_goals=40, seed=1, inner=0.5, outer=1.0):
    """Rejection sampling, one goal at a time: U([-outer, outer]^2) kept if max(|gx|, |gy|) > inner.

    The first n goals do not depend on num_goals (the smoke run uses a prefix of the 40).
    """
    rng = np.random.RandomState(seed)
    goals = []
    while len(goals) < num_goals:
        goal = rng.uniform(-outer, outer, size=2)
        if np.abs(goal).max() > inner:
            goals.append(goal)
    return np.array(goals)


# ------------------------------------------------------------------------------------------ metrics


def stand_still(goals, reward_kind, horizon=100):
    """Return of staying at the origin for the whole horizon: -H * ||g||^p (< 0)."""
    return -horizon * np.linalg.norm(goals, axis=-1) ** POWER[reward_kind]


def relative_returns(returns, goals, reward_kind, horizon=100):
    """r_rel = R / (-H ||g||^p). returns: (..., G) per-goal returns. 1 = stand still, lower is better."""
    return np.asarray(returns) / stand_still(goals, reward_kind, horizon)


def optimal_return_floor(goals, reward_kind, action_bound=0.1, radius=0.01, horizon=100, termination="paper"):
    """Per-goal return of going straight at full speed (each axis clipped to action_bound), (G,).

    Uses the environment's own reward, termination and scaling (an action of +-1 on the [-1, 1] scale is
    the maximum velocity); a smaller action on the last step lands on the goal.
    """
    goals = np.asarray(goals, dtype=np.float64)
    state, out = np.zeros_like(goals), np.zeros(len(goals))
    alive = np.ones(len(goals), dtype=bool)
    for _ in range(horizon):
        policy_action = np.clip((goals - state) / action_bound, -1, 1)  # [-1, 1] -> velocity (normalize)
        state = np.where(alive[:, None], state + scale_action(policy_action, action_bound), state)
        delta = state - goals
        distance = np.sqrt((delta ** 2).sum(-1))
        out += np.where(alive, reward_from_distance(distance, reward_kind), 0.0)
        alive &= ~terminated_from_delta(delta[:, 0], delta[:, 1], termination, radius)
        if not alive.any():
            break
    return out


def _ci95(per_goal):
    """1.96 * std(ddof=1) / sqrt(n) over goals, with the real n (axis -1)."""
    n = per_goal.shape[-1]
    return 1.96 * per_goal.std(-1, ddof=1) / np.sqrt(n) if n > 1 else np.zeros(per_goal.shape[:-1])


def goal_stats(per_goal_returns, goals, reward_kind, horizon=100, final_distance=None, terminated=None,
               arrived=None):
    """Statistics over goals, one value per step. Inputs are per-goal arrays (steps, G).

    Main statistics of the relative return: median (p25-p75) and the aggregate ratio
    mean_g(R) / mean_g(-H ||g||^p); the arithmetic mean is auxiliary (goals near the origin dominate it).
    """
    R = np.asarray(per_goal_returns, dtype=np.float64)
    rel = relative_returns(R, goals, reward_kind, horizon)
    out = {"goals": int(R.shape[-1]),
           "retorno_media": R.mean(-1).tolist(), "retorno_ic95": _ci95(R).tolist(),
           "retorno_mediana": np.median(R, -1).tolist(),
           "rel_mediana": np.median(rel, -1).tolist(), "rel_p25": np.percentile(rel, 25, -1).tolist(),
           "rel_p75": np.percentile(rel, 75, -1).tolist(),
           "rel_agregado": (R.mean(-1) / stand_still(goals, reward_kind, horizon).mean()).tolist(),
           "rel_media_aux": rel.mean(-1).tolist(), "rel_ic95_aux": _ci95(rel).tolist()}
    if final_distance is not None:
        fd = np.asarray(final_distance, dtype=np.float64)
        out.update(dist_final_mediana=np.median(fd, -1).tolist(), dist_final_p25=np.percentile(fd, 25, -1).tolist(),
                   dist_final_p75=np.percentile(fd, 75, -1).tolist(), dist_final_media=fd.mean(-1).tolist(),
                   dist_final_ic95=_ci95(fd).tolist())
    if terminated is not None:
        out["fraccion_termina_env"] = np.asarray(terminated, dtype=np.float64).mean(-1).tolist()
    if arrived is not None:
        out["fraccion_llega_001"] = np.asarray(arrived, dtype=np.float64).mean(-1).tolist()
    return out


def per_goal(result, key="returns", arrive_radius=0.01):
    """Per-goal averages over trajectories (steps, G) from an evaluate() result (or a loaded .npz)."""
    if key == "arrived":
        return (np.asarray(result["final_distance"]) < arrive_radius).mean(-1)
    return np.asarray(result[key], dtype=np.float64).mean(-1)


def result_stats(result, reward_kind, returns_key="returns", horizon=100, arrive_radius=0.01):
    """goal_stats of one evaluation (one seed)."""
    return goal_stats(per_goal(result, returns_key), result["goals"], reward_kind, horizon,
                      per_goal(result, "final_distance"), per_goal(result, "terminated"),
                      per_goal(result, "arrived", arrive_radius))


def paired_difference(maml_returns, pre_returns, goals, reward_kind, steps, horizon=100):
    """MAML - pretrained, goal by goal (same goals), at the given steps. Inputs: (steps, G) per-goal returns.

    rel: rel_MAML - rel_PRE (< 0: MAML better); raw: R_MAML - R_PRE (> 0: MAML better). The fraction of
    goals where MAML is better is the same for both (dividing by -H ||g||^p < 0 flips each goal's order).
    """
    maml, pre = np.asarray(maml_returns), np.asarray(pre_returns)
    rel = relative_returns(maml, goals, reward_kind, horizon) - relative_returns(pre, goals, reward_kind, horizon)
    raw = maml - pre
    return {"pasos": list(steps),
            "rel_mediana_diferencia": [float(np.median(rel[s])) for s in steps],
            "ret_mediana_diferencia": [float(np.median(raw[s])) for s in steps],
            "fraccion_maml_mejor": [float((raw[s] > 0).mean()) for s in steps]}


def bootstrap_median_band(rows, ci=68, n_boot=10000, seed=0):
    """Bootstrap over goals of the median, rows (G, steps) -> (low, high) per step."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, rows.shape[0], size=(n_boot, rows.shape[0]))
    medians = np.median(rows[idx], 1)
    return np.percentile(medians, 50 - ci / 2, 0), np.percentile(medians, 50 + ci / 2, 0)
