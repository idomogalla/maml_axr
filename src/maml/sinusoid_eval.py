"""Test protocols, adaptation curves, stability statistics and the evaluation cache.

Two protocols are evaluated on every trained model:

- "oficial": exact copy of cbfinn/maml main.py test() for the sinusoid. 600 tasks drawn with
  np.random.seed(1), one batch per K with 2K points: the first K adapt, the other K measure.
  Step 0 is the pre-update loss on the K support points (total_loss1); steps 1..10 are the loss
  on the K new points (total_losses2). Mean ± 1.96·std/sqrt(600). This is what Table 2 reports.
- "grilla": ours. 1000 fixed tasks, every step measured on 100 evenly spaced x in [-5, 5].
"""

import json

import numpy as np
import torch
from scipy.stats import t

from maml.common import save_json
from maml.sinusoid import Tasks, adaptation_curve, sample_tasks

# Bump when the content of errors.npz changes (forces a full re-evaluation from model.pt).
# 5: the oracle is adapted in test with alpha = 0.01, as main.py test() does.
EVAL_VERSION = 5
# Bump when the qualitative examples change: only they are recomputed, errors.npz is kept.
# 2: design of Fig. 2 and Fig. 7 of the paper, own seed.
QUALITATIVE_VERSION = 2
PROTOCOLS = ("oficial", "grilla")
OFFICIAL_TEST_POINTS = 600  # main.py, NUM_TEST_POINTS
OFFICIAL_SEED = 1  # main.py, test(): np.random.seed(1)
QUALITATIVE_K = (5, 10)
QUALITATIVE_STEPS = (0, 1, 10)
RANDOM_EXAMPLES = 6  # Fig. 7 of the paper has 6 rows
# The paper does not give the tasks of Fig. 2 and 7 ([SIN EVIDENCIA]): they are drawn from the
# task distribution of Sec. 5.1 with this seed, fixed before looking at them and never changed to make a
# figure "look like" the paper's.
QUALITATIVE_SEED = 2017
BATCH = 32
INCREASE_THRESHOLD = 1.1  # an MSE increase counts if it is > 10% (see stability())


def median_with_diverged(values, axis=None):
    """Median where NaN counts as a diverged task (+inf)."""
    values = np.asarray(values, dtype=np.float64)
    return np.median(np.where(np.isnan(values), np.inf, values), axis=axis)


def interval(samples):
    """Two-sided Student interval for the mean along the sampling axis.

    A non-finite sample (a diverged adaptation) makes the mean non-finite on purpose; the
    median and the count of non-finite samples are reported next to it.
    """
    samples = np.asarray(samples, dtype=np.float64)
    n = len(samples)
    with np.errstate(invalid="ignore"):
        mean = samples.mean(axis=0)
        margin = t.ppf(0.975, n - 1) * samples.std(axis=0, ddof=1) / np.sqrt(n)
    return {"mean": mean.tolist(), "ci95_low": (mean - margin).tolist(),
            "ci95_high": (mean + margin).tolist(), "n": n,
            "median": median_with_diverged(samples, axis=0).tolist(),
            "non_finite": (~np.isfinite(samples)).sum(axis=0).tolist()}


def official_interval(samples):
    """main.py test(): means, stds (ddof = 0) and ci95 = 1.96 * stds / sqrt(NUM_TEST_POINTS)."""
    samples = np.asarray(samples, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        mean, std = samples.mean(axis=0), samples.std(axis=0)
    return {"mean": mean.tolist(), "std": std.tolist(),
            "ci95": (1.96 * std / np.sqrt(len(samples))).tolist(), "n": len(samples)}


def stability(matrix):
    """Per-task behaviour of the adaptation curve (task × step), beyond the mean.

    - non_finite: tasks whose MSE overflowed at each step (diverged adaptation).
    - increases_per_step: tasks whose MSE went up by more than 10% from step j-1 to step j (j ≥ 2).
      Smaller increases (e.g. 0.026 -> 0.027) are numerical noise, not a rebound.
    - tasks_with_increase: tasks with at least one such increase.
    - tasks_rebound_2x: tasks whose MSE at some step ≥ 2 is more than twice the MSE after 1 step.
    """
    m = np.asarray(matrix, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        increase = m[:, 2:] > INCREASE_THRESHOLD * m[:, 1:-1]
        rebound = np.nanmax(np.where(np.isfinite(m[:, 2:]), m[:, 2:], np.inf), axis=1) > 2 * m[:, 1]
        finite = np.where(np.isfinite(m), m, np.nan)
        return {
            "n": len(m), "non_finite": (~np.isfinite(m)).sum(axis=0).tolist(),
            "tasks_non_finite": int((~np.isfinite(m)).any(axis=1).sum()),
            "median": median_with_diverged(m, axis=0).tolist(),
            "p90": np.nanpercentile(finite, 90, axis=0).tolist(),
            "max_finite": np.nanmax(finite, axis=0).tolist(),
            "increases_per_step": [0, 0] + increase.sum(axis=0).tolist(),  # index = step
            "tasks_with_increase": int(increase.any(axis=1).sum()),
            "tasks_rebound_2x": int(rebound.sum()),
        }


def log_stability(protocol, k, matrix, amplitude, phase):
    """Write the stability summary, and the worst tasks, to the console and the run log."""
    s = stability(matrix)
    mean = np.asarray(matrix, dtype=np.float64).mean(axis=0)
    print(f"[{protocol}] K = {k}: media paso 1/5/10 = {mean[1]:.4f}/{mean[5]:.4f}/{mean[10]:.4f} | "
          f"mediana = {s['median'][1]:.4f}/{s['median'][5]:.4f}/{s['median'][10]:.4f} | "
          f"tareas con subida > 10% {s['tasks_with_increase']}/{s['n']}, rebote > 2x {s['tasks_rebound_2x']}, "
          f"no finitas {s['tasks_non_finite']}", flush=True)
    m = np.asarray(matrix, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(np.isfinite(m[:, 2:]), m[:, 2:], np.inf).max(axis=1) / m[:, 1]
    flagged = [i for i in np.argsort(-score) if score[i] > 2][:5]
    for i in flagged:
        tag = "AVISO no finito" if not np.isfinite(m[i]).all() else "rebote"
        print(f"   {tag}: tarea {i}, A = {amplitude[i]:.3f}, fase = {phase[i]:.3f}, "
              f"MSE por paso {np.round(m[i], 3).tolist()}", flush=True)
    return s


def official_tasks(task, k, n=OFFICIAL_TEST_POINTS):
    """data_generator.py generate_sinusoid_batch() with batch_size 1, called n times after seed 1."""
    rng = np.random.RandomState(OFFICIAL_SEED)  # same stream as np.random.seed(1) + np.random.uniform
    amplitude, phase, x = [], [], []
    for _ in range(n):
        amplitude.append(rng.uniform(*task["amplitude"], [1])[0])
        phase.append(rng.uniform(*task["phase"], [1])[0])
        x.append(rng.uniform(*task["x"], [2 * k, 1]))
    as_tensor = lambda values, shape: torch.tensor(np.array(values), dtype=torch.float32).reshape(shape)
    return Tasks(as_tensor(amplitude, (n, 1, 1)), as_tensor(phase, (n, 1, 1)), as_tensor(x, (n, 2 * k, 1)))


def _evaluate_official(model, config, device):
    alphas, steps = config["evaluation"]["alpha_by_k"], config["evaluation"]["steps"]
    oracle = config["model"].get("oracle", False)
    errors, tasks_by_k = {}, {}
    for k, alpha in alphas.items():
        tasks = official_tasks(config["task"], k)
        rows = []
        for start in range(0, len(tasks.x), BATCH):
            batch = tasks.subset(slice(start, start + BATCH), device)
            support, query = batch.x[:, :k], batch.x[:, k:]
            # Step 0: loss before adapting, on the support points (total_loss1).
            before = next(adaptation_curve(model, batch, support, k, alpha, 0, oracle))
            columns = [(before - batch.targets(support)).square().mean((1, 2))]
            # Steps 1..10: loss on the K new points after j updates (total_losses2[j - 1]).
            curve = adaptation_curve(model, batch, query, k, alpha, steps, oracle)
            next(curve)
            columns += [(y - batch.targets(query)).square().mean((1, 2)) for y in curve]
            rows.append(torch.stack(columns, dim=1).cpu().numpy())
        errors[k] = np.concatenate(rows)
        tasks_by_k[k] = tasks
    return errors, tasks_by_k


def _evaluate_grid(model, config, device, generator):
    settings = config["evaluation"]
    alphas = settings["alpha_by_k"]
    tasks = sample_tasks(config["task"], settings["tasks"], max(alphas), generator)
    lo, hi = config["task"]["x"]
    grid = torch.linspace(lo, hi, settings["grid_points"], device=device).reshape(1, -1, 1)
    errors = {k: [] for k in alphas}
    for start in range(0, len(tasks.x), BATCH):
        batch = tasks.subset(slice(start, start + BATCH), device)
        targets = batch.targets(grid)
        for k, alpha in alphas.items():
            curve = adaptation_curve(model, batch, grid, k, alpha, settings["steps"],
                                     config["model"].get("oracle", False))
            mse = [(y - targets).square().mean((1, 2)) for y in curve]
            errors[k].append(torch.stack(mse, dim=1).cpu().numpy())
    return {k: np.concatenate(parts) for k, parts in errors.items()}, tasks, grid


def _example(model, tasks, grid, alphas, steps, name, ks, oracle, level):
    """Predictions on the grid after 0, 1 and 10 steps for one task, for each K in ks (x[:K] adapt)."""
    data = {"name": name, "level": level, "amplitude": tasks.amplitude.item(), "phase": tasks.phase.item(),
            "target": tasks.targets(grid).flatten().tolist(),
            "x": tasks.x.flatten().tolist(), "y": tasks.targets(tasks.x).flatten().tolist(),
            "predictions": {}}
    for k in ks:
        curve = adaptation_curve(model, tasks, grid, k, alphas[k], steps, oracle)
        data["predictions"][str(k)] = {
            str(i): pred.flatten().tolist() for i, pred in enumerate(curve) if i in QUALITATIVE_STEPS
        }
    return data


def qualitative_tasks(task_config):
    """Tasks of the qualitative figures, with the design of the paper.

    Every task is drawn from the distribution of Sec. 5.1 (amplitude, phase, x) with its own generator
    (QUALITATIVE_SEED), so they are the same for every method, seed and machine, and independent of
    the test tasks. Each task has exactly K support points and is adapted only with that K.

    - Fig. 2: "fig2_k5", the K = 5 panels, with the 5 points in the right half [0, 5] (Sec. 5.1: "when the
      K datapoints are all in one half of the input range"; which half is the one seen in Fig. 2), and
      "fig2_k10", ANOTHER task, with 10 points uniform in [-5, 5]. MAML and pretrained share each one.
    - Fig. 7 ("A random sample"): 6 rows; in each row the K = 5 task ("fig7_<row>_k5") and the K = 10
      task ("fig7_<row>_k10") are different, with points uniform in [-5, 5].
    Returns [(name, Tasks, ks, level)].
    """
    generator = torch.Generator().manual_seed(QUALITATIVE_SEED)
    lo, hi = task_config["x"]
    out = [("fig2_k5", sample_tasks(task_config, 1, 5, generator, x_range=((lo + hi) / 2, hi)), (5,), 1),
           ("fig2_k10", sample_tasks(task_config, 1, 10, generator), (10,), 1)]
    for row in range(RANDOM_EXAMPLES):
        out += [(f"fig7_{row}_k{k}", sample_tasks(task_config, 1, k, generator), (k,), 1) for k in QUALITATIVE_K]
    return out


def evaluate_qualitative(model, config, device):
    """Predictions on a 100-point grid in [-5, 5] for the tasks of qualitative_tasks()."""
    settings = config["evaluation"]
    lo, hi = config["task"]["x"]
    grid = torch.linspace(lo, hi, settings["grid_points"], device=device).reshape(1, -1, 1)
    alphas = settings["alpha_by_k"]
    return {
        "version": QUALITATIVE_VERSION, "seed": QUALITATIVE_SEED, "device": str(device),
        "grid": grid.flatten().tolist(), "alpha_by_k": {str(k): alphas[k] for k in QUALITATIVE_K},
        "tasks": [_example(model, task.to(device), grid, alphas, settings["steps"], name, ks,
                           config["model"].get("oracle", False), level)
                  for name, task, ks, level in qualitative_tasks(config["task"])],
    }


def evaluate(model, config, device):
    """Return (evaluation, qualitative).

    evaluation[protocol] = {"errors": {K: task × step MSE}, "amplitude": {K: …}, "phase": {K: …},
    "stability": {K: stability(...)}}.
    """
    settings = config["evaluation"]
    # CPU generator makes the test set independent of training RNG and device.
    generator = torch.Generator().manual_seed(settings["seed"])
    grid_errors, grid_tasks, grid = _evaluate_grid(model, config, device, generator)
    official_errors, official_by_k = _evaluate_official(model, config, device)
    evaluation = {
        "oficial": {"errors": official_errors,
                    "amplitude": {k: t.amplitude.flatten().numpy() for k, t in official_by_k.items()},
                    "phase": {k: t.phase.flatten().numpy() for k, t in official_by_k.items()}},
        "grilla": {"errors": grid_errors,
                   "amplitude": {k: grid_tasks.amplitude.flatten().numpy() for k in grid_errors},
                   "phase": {k: grid_tasks.phase.flatten().numpy() for k in grid_errors}},
    }
    print(f"Evaluación de {config['spec']} seed {config.get('seed')}:", flush=True)
    for protocol in PROTOCOLS:
        part = evaluation[protocol]
        part["stability"] = {k: log_stability(protocol, k, m, part["amplitude"][k], part["phase"][k])
                             for k, m in part["errors"].items()}

    return evaluation, evaluate_qualitative(model, config, device)


def save_evaluation(path, metrics, evaluation, qualitative):
    """errors.npz keeps every number (per task, step, K and protocol) so figures never need a re-run."""
    arrays = {}
    for protocol, part in evaluation.items():
        for k, matrix in part["errors"].items():
            arrays[f"{protocol}_k{k}"] = matrix
            arrays[f"{protocol}_k{k}_amplitude"] = part["amplitude"][k]
            arrays[f"{protocol}_k{k}_phase"] = part["phase"][k]
    np.savez_compressed(path / "errors.npz", **arrays)
    metrics.update(
        eval_version=EVAL_VERSION,
        mse={k: interval(v) for k, v in evaluation["grilla"]["errors"].items()},
        mse_oficial={k: official_interval(v) for k, v in evaluation["oficial"]["errors"].items()},
        stability={protocol: part["stability"] for protocol, part in evaluation.items()},
        qualitative=qualitative,
    )
    save_json(path / "metrics.json", metrics)


def load_evaluation(path):
    """Return (metrics, evaluation, qualitative); evaluation is None if the cache is missing or stale."""
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    if metrics.get("eval_version") != EVAL_VERSION or not (path / "errors.npz").is_file():
        return metrics, None, None
    evaluation = {protocol: {"errors": {}, "amplitude": {}, "phase": {}} for protocol in PROTOCOLS}
    with np.load(path / "errors.npz") as data:
        for key in data.files:
            protocol, rest = key.split("_", 1)
            k, _, field = rest.partition("_")
            evaluation[protocol][field or "errors"][int(k[1:])] = data[key]
    for protocol in PROTOCOLS:
        # Derive stability from errors.npz (exact saved per-task MSEs) so fixes in stability() apply
        # immediately without re-evaluating trained models.
        evaluation[protocol]["stability"] = {k: stability(m) for k, m in evaluation[protocol]["errors"].items()}
    qualitative = metrics.get("qualitative") or {}
    # A stale qualitative part alone does not invalidate errors.npz: only the examples are recomputed.
    return metrics, evaluation, qualitative if qualitative.get("version") == QUALITATIVE_VERSION else None


def save_qualitative(path, metrics, qualitative):
    """Replace only the qualitative examples in metrics.json (errors.npz and every number stay)."""
    metrics["qualitative"] = qualitative
    save_json(path / "metrics.json", metrics)
