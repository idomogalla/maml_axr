"""Shared code of the sinusoid experiments (E2, E4, E5, E7). [NUESTRO].

Nothing here changes the replication: src/maml/sinusoid.py and src/maml/sinusoid_eval.py are only imported.
The evaluation reuses their primitives (task_parameters, predict, adapt), so with a
constant list of alphas it gives exactly the numbers of adaptation_curve / _evaluate_grid (tested).

- load_s1_model: the network of an S1 run with its "last" weights.
- adaptation_curve_alphas: like adaptation_curve, with one alpha per step (E5 needs a different alpha in
  step 1 and in the following ones).
- measure_batch / evaluate_tasks: MSE per task, step and measuring region, the signal energy of each task
  in that region (for the relative MSE), the squared error per point (E2c profile) and the predictions of
  one example task.
- Statistics: median and percentiles counting NaN as a diverged task (+inf), relative MSE, aggregated
  NMSE, fraction of tasks that improve, and a scale-dependent divergence threshold
  (MSE > max(100, 10 * energy), steps 1..10 only).
- E4: e4_grid_tasks (40-point grid whose first 20 points are the
  S1 ones), evaluate_official_tasks (main.py test() for any K, n and list of alphas), and the cells of
  its tables: "diverge (d/N)" with the real N (diverging_tasks / step_cell), overfitting from step 1 to 10
  (overfit_stats) and per-task paired differences (paired_task_difference).
- E7: e7_condition_tasks (the S1 grid tasks with
  their support points in the right half, the left half, or the whole range).
"""

from pathlib import Path

import numpy as np
import torch
import yaml

from maml.sinusoid import Tasks, adapt, build_model, predict, sample_tasks, task_parameters
from maml.sinusoid_eval import BATCH, OFFICIAL_TEST_POINTS, median_with_diverged, official_tasks, stability

S1_ROOT = Path("results") / "01_sinusoides"
DIVERGE_FLOOR = 100.0  # DIVERGE_MSE of S1
DIVERGE_ENERGY_FACTOR = 10.0
E4_EXTRA_SEED = 2019  # points 21-40 of the E4 grid (fixed before running)
HALF_SEED = 2018  # support points of E7 in one half (fixed before running)
_HUGE = np.finfo(np.float64).max


# ------------------------------------------------------------------------------------------- models


def run_folder(spec, seed, root=S1_ROOT):
    return Path(root) / spec / f"seed{seed}"


def load_s1_model(spec, seed, device, root=S1_ROOT):
    """(model, config) of results/01_sinusoides/<spec>/seed<N>/, weights model.pt["last"].

    The architecture comes from the run's own config.yaml (as scripts/eval_sinusoid.py does).
    """
    path = run_folder(spec, seed, root)
    config = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
    model = build_model(config["model"]).to(device)
    state = torch.load(path / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state["last"])
    model.eval()
    return model, config


# --------------------------------------------------------------------------------------- adaptation


def adaptation_curve_alphas(model, tasks, grid, k, alphas, oracle=False):
    """Predictions on the grid after 0..len(alphas) updates; update j uses alphas[j - 1].

    Same operations as sinusoid.adaptation_curve with alpha != 0 (step 0 also goes through the
    per-task parameters), so a constant list reproduces it bit for bit. An empty list gives only
    step 0 (the oracle in E2). One fixed support per task: its first K points (Sec. 5.1).
    """
    grid = grid.expand(len(tasks.x), -1, -1)
    params = task_parameters(model, len(tasks.x))
    x = tasks.x[:, :k]
    y = tasks.targets(x)
    support, grid_inputs = tasks.features(x, oracle), tasks.features(grid, oracle)
    for step in range(len(alphas) + 1):
        with torch.no_grad():
            value = predict(model, params, grid_inputs)
        yield value
        if step < len(alphas) and alphas[step] != 0:
            params, _ = adapt(model, params, support, y, alphas[step], first_order=True)
            params = {name: p.detach().requires_grad_() for name, p in params.items()}


def measure_batch(curve, targets, regions):
    """MSE per task and step in each region, energy (mean y²) per task and region, squared error per point.

    curve: list of predictions (B, G, 1), one per step; targets (B, G, 1); regions {name: bool mask over G
    or None (= the whole grid)}. The whole grid uses .mean((1, 2)) as _evaluate_grid does, so the ID
    numbers are bit-identical to the S1 grid protocol.
    """
    squared = [(y - targets).square() for y in curve]
    out = {}
    for name, mask in regions.items():
        if mask is None:
            mse = torch.stack([s.mean((1, 2)) for s in squared], dim=1)
            energy = targets.square().mean((1, 2))
        else:
            mse = torch.stack([s[:, mask].mean((1, 2)) for s in squared], dim=1)
            energy = targets[:, mask].square().mean((1, 2))
        out[name] = (mse.cpu().numpy(), energy.cpu().numpy())
    return out, [s[..., 0].cpu().numpy() for s in squared]


def evaluate_tasks(model, tasks, grid, k, alphas, regions, *, oracle=False, profile_steps=(), example=0,
                   device=None, batch=BATCH):
    """Evaluate one model on fixed tasks (CPU Tasks), in batches of `batch` as _evaluate_grid.

    Returns {"mse": {region: tasks × steps}, "energy": {region: tasks}, "profile": {step: tasks × G}
    (squared error per point), "example": steps × G (predictions of task `example`)}.
    """
    device = device or grid.device
    mse = {name: [] for name in regions}
    energy = {name: [] for name in regions}
    profile = {s: [] for s in profile_steps}
    example_curve = None
    for start in range(0, len(tasks.x), batch):
        part = tasks.subset(slice(start, start + batch), device)
        curve = list(adaptation_curve_alphas(model, part, grid, k, alphas, oracle))
        measured, squared = measure_batch(curve, part.targets(grid), regions)
        for name, (m, e) in measured.items():
            mse[name].append(m)
            energy[name].append(e)
        for s in profile_steps:
            profile[s].append(squared[s])
        if start <= example < start + len(part.x):
            example_curve = np.stack([c[example - start, :, 0].cpu().numpy() for c in curve])
    return {"mse": {n: np.concatenate(v) for n, v in mse.items()},
            "energy": {n: np.concatenate(v) for n, v in energy.items()},
            "profile": {s: np.concatenate(v) for s, v in profile.items()},
            "example": example_curve}


def variant_tasks(base_task, variant, count, points, seed):
    """Tasks of one variant: the generator of the S1 grid with the ranges of the variant.

    sample_tasks draws amplitudes, then phases, then x, and uniform_(a, b) uses the same random numbers
    for any range, so every variant is paired task by task with the in-distribution tasks.
    """
    task = {key: list(variant.get(key, base_task[key])) for key in ("amplitude", "phase", "x")}
    return sample_tasks(task, count, points, torch.Generator().manual_seed(seed))


# ------------------------------------------------------------------------------------------ statistics


def _as_diverged(values):
    values = np.asarray(values, dtype=np.float64)
    return np.where(np.isnan(values), np.inf, values)


def percentile_with_diverged(values, q, axis=None):
    """np.percentile where NaN counts as a diverged task (+inf), never dropped (np.nanpercentile would).

    Infinite values are replaced by the largest float so that the interpolation stays defined
    (inf - inf would give NaN); any result in that range is reported as +inf.
    """
    values = _as_diverged(values)
    result = np.percentile(np.where(np.isinf(values), _HUGE, values), q, axis=axis)
    return np.where(result > 1e300, np.inf, result)


def relative_mse(mse, energy):
    """MSE / mean(y²) per task (a prediction of zero gives exactly 1). NaN counts as diverged (+inf)."""
    return _as_diverged(mse) / np.asarray(energy, dtype=np.float64).reshape(-1, *([1] * (np.ndim(mse) - 1)))


def aggregated_nmse(mse, energy):
    """mean(MSE) / mean(energy) over tasks, per step; +inf at a step where some task is not finite."""
    mse = _as_diverged(mse)
    with np.errstate(invalid="ignore", over="ignore"):
        return mse.mean(axis=0) / np.mean(np.asarray(energy, dtype=np.float64))


def diverging_by_scale(mse, energy, floor=DIVERGE_FLOOR, factor=DIVERGE_ENERGY_FACTOR):
    """Per step, tasks with a non-finite MSE or MSE > max(floor, factor * energy). Step 0 is never
    counted (an unadapted model is not "misbehaving"): its entry is 0."""
    mse = _as_diverged(mse)
    threshold = np.maximum(floor, factor * np.asarray(energy, dtype=np.float64))[:, None]
    flagged = mse > threshold
    flagged[:, 0] = False
    return flagged.sum(axis=0)


def improving_fraction(mse, first=0, last=-1):
    """Fraction of tasks whose MSE at `last` is lower than at `first` (a NaN never improves)."""
    mse = _as_diverged(mse)
    return float(np.mean(mse[:, last] < mse[:, first]))


def paired_ratio(rel_ood, rel_id):
    """Per-task OOD / ID ratio of the relative MSE (same task, same step).

    A task that diverges only in OOD gives +inf; only in ID, 0; in both, it is left out and counted.
    Returns (median of the ratios, tasks where both diverge, tasks that diverge only in OOD).
    """
    ood, ind = _as_diverged(rel_ood), _as_diverged(rel_id)
    both = np.isinf(ood) & np.isinf(ind)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = ood[~both] / ind[~both]
    return (float(np.median(ratio)) if ratio.size else float("nan"), int(both.sum()),
            int((np.isinf(ood) & ~np.isinf(ind)).sum()))


def curve_summary(mse, energy, steps, *, floor=DIVERGE_FLOOR, factor=DIVERGE_ENERGY_FACTOR):
    """Every statistic of E2 for one tasks × steps matrix, at the given steps."""
    rel = relative_mse(mse, energy)
    raw = _as_diverged(mse)
    with np.errstate(invalid="ignore", over="ignore"):
        mean = raw.mean(axis=0)
        rel_mean = rel.mean(axis=0)
    nmse = aggregated_nmse(mse, energy)
    div = diverging_by_scale(mse, energy, floor=floor, factor=factor)
    pick = lambda values: [float(values[s]) for s in steps]
    out = {
        "pasos": list(steps), "n": int(len(raw)),
        "mse_media": pick(mean), "mse_mediana": pick(median_with_diverged(raw, axis=0)),
        "mse_p10": pick(percentile_with_diverged(raw, 10, axis=0)),
        "mse_p90": pick(percentile_with_diverged(raw, 90, axis=0)),
        "rel_media": pick(rel_mean), "rel_mediana": pick(median_with_diverged(rel, axis=0)),
        "rel_p10": pick(percentile_with_diverged(rel, 10, axis=0)),
        "rel_p90": pick(percentile_with_diverged(rel, 90, axis=0)),
        # only where no task diverges at that step: None otherwise
        "nmse_agregado": [float(nmse[s]) if div[s] == 0 and np.isfinite(raw[:, s]).all() else None for s in steps],
        "no_finitas": [int(v) for v in (~np.isfinite(raw)).sum(axis=0)[list(steps)]],
        "divergen_escala": [int(div[s]) for s in steps],
        "energia_media": float(np.mean(energy)),
    }
    if raw.shape[1] > 1:
        out["mejoran_0_a_ultimo"] = improving_fraction(mse)
        st = stability(mse)
        out["estabilidad"] = {key: st[key] for key in ("tasks_non_finite", "tasks_with_increase", "tasks_rebound_2x")}
        out["tareas_divergen_escala"] = int(
            (_as_diverged(mse)[:, 1:] > np.maximum(floor, factor * np.asarray(energy, dtype=np.float64))[:, None])
            .any(axis=1).sum())
    return out


# ----------------------------------------------------------------------------------------------------- E4


def e4_grid_tasks(task_cfg, count, base_points=20, extra_points=20, seed=1234, extra_seed=E4_EXTRA_SEED):
    """Tasks of the E4 grid: amplitudes, phases and the first `base_points` x of the S1 grid
    (sample_tasks(task, count, 20, seed 1234), as _evaluate_grid), plus `extra_points` x from their own
    generator, appended along dim 1. Drawing 40 points in one call would change the first 20.
    Supports are nested: K uses x[:, :K]."""
    tasks = sample_tasks(task_cfg, count, base_points, torch.Generator().manual_seed(seed))
    if not extra_points:
        return tasks
    extra = torch.empty((count, extra_points, 1)).uniform_(*task_cfg["x"],
                                                           generator=torch.Generator().manual_seed(extra_seed))
    return Tasks(tasks.amplitude, tasks.phase, torch.cat((tasks.x, extra), dim=1))


def evaluate_official_tasks(model, task_cfg, k, alphas, *, n=OFFICIAL_TEST_POINTS, oracle=False, device=None,
                            batch=BATCH):
    """main.py test() (sinusoid_eval._evaluate_official) for any K, number of tasks and list of alphas.

    official_tasks(task, k, n): 2K points per task; step 0 = MSE before adapting on the K support points
    (total_loss1), step j = MSE on the K new points after j updates, update j with alphas[j - 1]
    (total_losses2). An empty list gives only step 0 (S1-ORACLE in E4). With a constant list and n = 600 it
    is bit-identical to _evaluate_official (tested). Returns (tasks x (len(alphas) + 1) array, Tasks).
    """
    device = device or next(model.parameters()).device
    tasks = official_tasks(task_cfg, k, n)
    rows = []
    for start in range(0, len(tasks.x), batch):
        part = tasks.subset(slice(start, start + batch), device)
        support, query = part.x[:, :k], part.x[:, k:]
        before = next(adaptation_curve_alphas(model, part, support, k, [], oracle))
        columns = [(before - part.targets(support)).square().mean((1, 2))]
        if alphas:
            curve = adaptation_curve_alphas(model, part, query, k, alphas, oracle)
            next(curve)  # step 0 on the new points is not measured (test() uses total_loss1)
            columns += [(y - part.targets(query)).square().mean((1, 2)) for y in curve]
        rows.append(torch.stack(columns, dim=1).cpu().numpy())
    return np.concatenate(rows), tasks


def diverging_tasks(mse, step, threshold=DIVERGE_FLOOR):
    """Tasks whose MSE at `step` is not finite or above `threshold` (DIVERGE_MSE of S1). Step 0 never
    counts (an unadapted model is not "misbehaving")."""
    if step == 0:
        return 0
    values = np.asarray(mse, dtype=np.float64)[:, step]
    with np.errstate(invalid="ignore"):
        return int((~np.isfinite(values) | (values > threshold)).sum())


def step_cell(mse, step, threshold=DIVERGE_FLOOR):
    """One step of a tasks x steps matrix: mean, or "diverge (d/N)" with the real N (never /600)."""
    values = _as_diverged(np.asarray(mse, dtype=np.float64)[:, step])
    d = diverging_tasks(mse, step, threshold)
    with np.errstate(invalid="ignore", over="ignore"):
        mean = float(values.mean())
    return {"paso": int(step), "n": int(len(values)), "diverge": d,
            "media": None if d or not np.isfinite(mean) else mean,
            "texto": f"diverge ({d}/{len(values)})" if d else f"{mean:.3g}",
            "mediana": float(median_with_diverged(values)),
            "p10": float(percentile_with_diverged(values, 10)), "p90": float(percentile_with_diverged(values, 90))}


def overfit_stats(mse, first=1, last=10):
    """[NUESTRO] overfitting from step `first` to `last`: fraction of tasks with
    MSE_last > MSE_first (a non-finite task counts as worse) and median of MSE_last / MSE_first (NaN -> +inf)."""
    m = _as_diverged(mse)
    a, b = m[:, first], m[:, last]
    finite = np.isfinite(a) & np.isfinite(b)
    worse = ~finite | (b > a)
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_ratio = np.where(a == 0, np.where(b == 0, 1.0, np.inf), b / a)
        ratio = np.where(finite, safe_ratio, np.inf)
    return {"pasos": [first, last], "fraccion_empeora": float(worse.mean()),
            "razon_mediana": float(median_with_diverged(ratio)), "n": int(len(m))}


def e7_condition_tasks(task_cfg, count, base_points=20, half_points=10, seed=1234, half_seed=HALF_SEED):
    """Tasks of the three E7 conditions, sharing exactly (A, phase).

    - "todo": the S1 grid tasks, sample_tasks(task, count, 20, seed 1234), as _evaluate_grid (its x too).
    - "derecha" / "izquierda": the same (A, phase), with `half_points` x per task drawn from ONE generator
      (half_seed): first every "derecha" point in [mid, hi], then every "izquierda" point in [lo, mid]
      (mid = 0 for x in [-5, 5]). Supports are nested: K uses x[:, :K].
    """
    todo = sample_tasks(task_cfg, count, base_points, torch.Generator().manual_seed(seed))
    lo, hi = task_cfg["x"]
    mid = (lo + hi) / 2
    generator = torch.Generator().manual_seed(half_seed)
    right = torch.empty((count, half_points, 1)).uniform_(mid, hi, generator=generator)
    left = torch.empty((count, half_points, 1)).uniform_(lo, mid, generator=generator)
    return {"derecha": Tasks(todo.amplitude, todo.phase, right),
            "izquierda": Tasks(todo.amplitude, todo.phase, left), "todo": todo}


def paired_task_difference(a, b, step):
    """Per-task a - b at `step` (same tasks; < 0: a better). NaN counts as +inf. A task where both diverge
    is left out of the median and counted; fraction_a_better is over every task (both diverged: not better)."""
    x, y = _as_diverged(np.asarray(a)[:, step]), _as_diverged(np.asarray(b)[:, step])
    both = np.isinf(x) & np.isinf(y)
    diff = x[~both] - y[~both]
    return {"paso": int(step), "n": int(len(x)), "mediana_diferencia": float(np.median(diff)) if diff.size else None,
            "fraccion_a_mejor": float(np.mean(x < y)), "ambas_divergen": int(both.sum())}
