"""Cross-seed S1 summaries, comparison with the paper (numbers only, no pass/fail), figures (PDF + PNG) and tables.

Criteria come in three levels:
- R*: replication against what the paper states exactly (Table 2 and claims of Sec. 5.1).
- P*: our own experiments (FOMAML cost, per-task stability).
The figures of the paper (Fig. 3 and 6) are compared by eye, not read from the pixels.
"""

import csv
from pathlib import Path

import matplotlib
import matplotlib.patches
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from maml.common import save_json
from maml.sinusoid_eval import interval, median_with_diverged, official_interval, stability

# Fixed colour per method (validated categorical palette: CVD-safe, adjacent ΔE ≥ 12).
# Marker and line style add a second, colour-free encoding.
# Table 2 of the paper (5-shot MSE after 1, 5 and 10 steps): the only sinusoid numbers it prints.
# Source: Finn et al. (2017), Table 2.
TABLE2 = {"S1-MAML": (0.67, 0.38, 0.35), "S1-PRE": (2.41, 2.23, 2.19)}
TABLE2_STEPS = (1, 5, 10)
# Fig. 3 and 6 of the paper show steps 0 to 9 (x axis). The MSE is computed for steps 0 to 10 (Table 2
# needs step 10), but the curves compared by eye with Fig. 6 are drawn on the same axis as the paper.
FIG6_STEPS = 10
DIVERGE_MSE = 100.0  # a task "diverges" at a step if its MSE there is infinite or above this
Y_TOP = 4.0  # top of the linear MSE axis (Fig. 6 goes up to ~4); larger or infinite values -> ▲
METHODS = {
    "S1-MAML": ("MAML", "#257de0", "o", "-"),
    "S1-FOMAML": ("FOMAML", "#f47230", "s", "--"),
    "S1-ORACLE": ("Oráculo", "#00b894", "v", ":"),
    "S1-PRE": ("Preentrenado", "#6a4ce2", "^", "-."),
}
INK, MUTED = "#191919", "#666666"
PYTORCH, TF1, COMPARATIVA = "_pytorch", "_tf1", "_comparativa"  # figure name suffixes

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "legend.frameon": False, "lines.linewidth": 1.6, "savefig.dpi": 200,
})


def summarize(runs, key="errors"):
    """Cross-seed summary of one protocol: key = "errors" (grilla) or "errors_oficial".

    per_seed keeps each seed on its own, as the paper reports a single trained model: for the official
    protocol with the official interval (1.96·σ/√n), for the grid with the Student interval.
    """
    summary = {}
    for spec, seeds in runs.items():
        curves = {}
        for k in seeds[0][key]:
            values = np.stack([run[key][k] for run in seeds])  # seed × shared task × step
            with np.errstate(invalid="ignore"):
                seed_means = values.mean(axis=1, dtype=np.float64)
                per_task = values.mean(axis=0, dtype=np.float64)
            per_seed = official_interval if key == "errors_oficial" else interval
            curves[k] = {"tasks": interval(per_task), "official": official_interval(per_task),
                         "seed_means": seed_means.tolist(),
                         "per_seed": [{**per_seed(run[key][k]),
                                       "diverging": [diverging(run[key][k], step) for step in range(values.shape[2])]}
                                      for run in seeds]}
            if len(seeds) >= 3:
                curves[k]["seeds"] = interval(seed_means)
            if "stability" in seeds[0]:
                protocol = "oficial" if key == "errors_oficial" else "grilla"
                curves[k]["stability_by_seed"] = [run["stability"][protocol][k] for run in seeds]
        summary[spec] = {
            "seeds": [run["seed"] for run in seeds], "mse": curves,
            "performance": [run["performance"] for run in seeds],
            "mean_seconds_per_iteration": float(np.mean([
                run["performance"]["seconds_per_iteration"] for run in seeds
            ])),
        }
    return summary


def _paired_difference(runs, a, b, k, key="errors"):
    """Per-task (b − a) after averaging seeds, with its interval across the shared tasks."""
    mean = lambda spec: np.mean([r[key][k] for r in runs[spec]], axis=0, dtype=np.float64)
    return interval(mean(b) - mean(a))


_median = median_with_diverged


def _change_word(low, high):
    """Paired change of the MSE between two consecutive steps, read from its 95% interval."""
    if not (np.isfinite(low) and np.isfinite(high)):
        return "diverge"
    return "baja" if high < 0 else "sube" if low > 0 else "igual"


def compare_table2(summary, spec, runs, key):
    """Our K = 5 curve against Table 2: seed mean, each seed, ratio and whether the paper value is
    inside each seed's 95% interval. Meaningful with the official protocol (the one of Table 2).

    A seed with diverging tasks at a step (MSE infinite or > DIVERGE_MSE) has no meaningful mean or
    interval there: paper_inside_ci is None and the seed mean of that step too (ratio None)."""
    curve = summary[spec]["mse"][5]
    rows = []
    for step, paper in zip(TABLE2_STEPS, TABLE2[spec], strict=True):
        seeds = []
        for seed, part, run in zip(summary[spec]["seeds"], curve["per_seed"], runs[spec], strict=True):
            mean = part["mean"][step]
            margin = part["ci95"][step] if "ci95" in part else part["ci95_high"][step] - mean
            bad = diverging(run[key][5], step)
            seeds.append({"seed": seed, "mse": mean, "ci95": margin, "diverging_tasks": bad,
                          "n": len(run[key][5]),
                          "median": float(_median(run[key][5][:, step])),
                          "paper_inside_ci": None if bad else bool(abs(mean - paper) <= margin)})
        ours = None if any(s["diverging_tasks"] for s in seeds) else curve["tasks"]["mean"][step]
        rows.append({"step": step, "paper": paper, "ours_seed_mean": ours,
                     "ratio": None if ours is None else ours / paper, "seeds": seeds})
    return {"source": "Tabla 2 (exacto)", "steps": rows}


def comparison(summary, runs, key="errors"):
    """Our numbers next to the paper's, per item of S1. Only reports: no item passes or fails,
    because the replication is not tuned towards the paper."""
    checks = {}
    if "S1-MAML" in summary and 5 in summary["S1-MAML"]["mse"]:
        checks["R1"] = compare_table2(summary, "S1-MAML", runs, key)
        curves = summary["S1-MAML"]["mse"]
        # Paired adjacent changes across the same tasks, after averaging seeds.
        changes = {}
        for k in curves:
            per_task = np.mean([r[key][k] for r in runs["S1-MAML"]], axis=0, dtype=np.float64)
            with np.errstate(invalid="ignore"):
                changes[k] = interval(np.diff(per_task[:, 1:], axis=1))
        medians = {k: _median(np.mean([r[key][k] for r in runs["S1-MAML"]], axis=0, dtype=np.float64), axis=0).tolist()
                   for k in curves}
        checks["R3"] = {"claim": "MAML sigue mejorando con más pasos (Sección 5.1)", "adjacent_mse_change": changes,
                        "adjacent_verdict": {k: [_change_word(lo, hi) for lo, hi in
                                                 zip(c["ci95_low"], c["ci95_high"], strict=True)]
                                             for k, c in changes.items()},
                        "median_by_step": medians}
        checks["R5"] = {"status": "inspección visual", "figure": "fig_s1_cualitativo_pytorch.pdf"}
    if "S1-PRE" in summary and 5 in summary["S1-PRE"]["mse"]:
        checks["R2"] = compare_table2(summary, "S1-PRE", runs, key)
    if {"S1-ORACLE", "S1-MAML", "S1-PRE"} <= summary.keys():
        failures = []
        for k in summary["S1-MAML"]["mse"]:
            curves = [summary[m]["mse"][k]["tasks"]["mean"] for m in ("S1-ORACLE", "S1-MAML", "S1-PRE")]
            for step, (oracle, maml, pre) in enumerate(zip(*curves, strict=True)):
                if step and not oracle < maml < pre:
                    failures.append({"k": k, "step": step})
        checks["R4"] = {"claim": "oráculo < MAML < preentrenado (Fig. 3 y 6)", "steps_where_order_differs": failures}
    if {"S1-MAML", "S1-FOMAML"} <= summary.keys():
        ma, fo = summary["S1-MAML"], summary["S1-FOMAML"]
        devices = {run["hardware"] for m in ("S1-MAML", "S1-FOMAML") for run in runs[m]}
        ratio = fo["mean_seconds_per_iteration"] / ma["mean_seconds_per_iteration"]
        checks["P1"] = {
            "time_ratio_fo_to_maml": ratio if len(devices) == 1 else None,
            "mse_fo_minus_maml": {
                k: (np.array(fo["mse"][k]["tasks"]["mean"]) - v["tasks"]["mean"]).tolist()
                for k, v in ma["mse"].items()
            },
            "mse_fo_minus_maml_paired": {k: _paired_difference(runs, "S1-MAML", "S1-FOMAML", k, key)
                                         for k in ma["mse"]},
        }
    checks["P2"] = {"status": "informativo (D4)", "csv": "s1_estabilidad.csv",
                    "figure": "fig_s1_estabilidad_pytorch.pdf"}
    return checks


# ---------------------------------------------------------------- figures

def _save(fig, path, name, suffix=PYTORCH):
    """name + suffix: _pytorch (our port), _tf1 (authors' code in Docker) or _comparativa (both)."""
    fig.savefig(path / f"{name}{suffix}.pdf")
    fig.savefig(path / f"{name}{suffix}.png")
    plt.close(fig)


def _ordered(summary):
    return [spec for spec in METHODS if spec in summary]


def _paper_points(ax, k, summary):
    """Table 2 (exact, K = 5) as diamonds: the only sinusoid numbers of the paper.

    Only the steps inside the axis of Fig. 6 (0-9), that is 1 and 5; step 10 is in the tables.
    """
    if k == 5:
        for spec, values in TABLE2.items():
            if spec in summary:
                shown = [(s, v) for s, v in zip(TABLE2_STEPS, values, strict=True) if s < FIG6_STEPS]
                ax.plot(*zip(*shown), "D", mfc="white", mec=METHODS[spec][1], mew=1.4,
                        markersize=6, linestyle="none", label=f"{METHODS[spec][0]} (paper, Tabla 2)")


Y_LIMIT = Y_TOP * 1.2  # the axis goes a bit above Y_TOP: the grey strip [Y_TOP, Y_LIMIT] holds the ▲ markers


def out_of_scale_y(spec):
    """Height of the ▲ "out of scale" marker, inside the grey strip: one row per method, so none hides another."""
    return Y_TOP + (Y_LIMIT - Y_TOP) * (list(METHODS).index(spec) + 1) / (len(METHODS) + 1)


def linear_axis(ax):
    """Linear MSE axis [0, Y_TOP] (ticks) plus the grey "out of scale" strip, everything inside the axes."""
    ax.set_ylim(0, Y_LIMIT)
    ax.set_yticks(np.arange(0, Y_TOP + .01, .5))
    ax.axhspan(Y_TOP, Y_LIMIT, color="#f2f2f2", zorder=0, lw=0)


def _curves(path, summary, ks, *, log, name, official=False, suffix=PYTORCH):
    """Mean MSE vs. steps 0-9, the x axis of Fig. 3 and 6.

    official=True: cbfinn protocol (600 tasks, step 0 on the support, ±1.96σ/√n).
    Linear axis fixed to [0, Y_TOP], like Fig. 6: a few diverging tasks make the mean huge or infinite,
    and an automatic axis would flatten every other curve. Those points are drawn as ▲ on the top edge.
    """
    fig, axes = plt.subplots(1, len(ks), figsize=(2.9 * len(ks) + .8, 3.9 if len(ks) > 1 else 4.6), squeeze=False,
                             sharey=True, layout="constrained")
    for ax, k in zip(axes[0], ks, strict=True):
        for spec in _ordered(summary):
            label, color, marker, style = METHODS[spec]
            if official:
                curve = summary[spec]["mse"][k]["official"]
                mean, ci = np.array(curve["mean"]), np.array(curve["ci95"])
                low, high = mean - ci, mean + ci
            else:
                curve = summary[spec]["mse"][k]["tasks"]
                mean, low, high = curve["mean"], curve["ci95_low"], curve["ci95_high"]
            steps = np.arange(FIG6_STEPS)
            mean, low, high = (np.asarray(v)[:FIG6_STEPS] for v in (mean, low, high))
            out = ~np.isfinite(mean) | (mean > Y_TOP) if not log else ~np.isfinite(mean)
            ax.plot(steps, np.where(out, np.nan, mean), style, color=color, marker=marker, markersize=4, label=label)
            if out.any() and not log:
                ax.plot(steps[out], np.full(out.sum(), out_of_scale_y(spec)), "^", color=color, markersize=5)
            with np.errstate(invalid="ignore"):
                ax.fill_between(steps, low, high if log else np.minimum(high, Y_TOP), where=~out, color=color,
                                alpha=.18, lw=0)
        _paper_points(ax, k, summary)
        ax.set(xlabel="Pasos de gradiente en test", xticks=steps)
        ax.set_title(f"K = {k}")
        if log:
            ax.set_yscale("log")
        else:
            linear_axis(ax)
    axes[0, 0].set_ylabel("MSE, protocolo oficial (600 tareas)" if official else "MSE, grilla (1000 tareas)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if not log:
        handles.append(plt.Line2D([], [], color=INK, marker="^", linestyle="none"))
        labels.append(f"Fuera de escala: > {Y_TOP:g} o infinito (franja gris)")
    if len(ks) > 1:
        fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 4))
    else:  # below the axes, so it never covers the curves nor the grey strip
        fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=6.5)
    _save(fig, path, name, suffix)


def _qualitative_panel(ax, task, grid, spec, k):
    label, color, _, _ = METHODS[spec]
    ax.plot(grid, task["target"], color=INK, lw=1.4, label="Sinusoide verdadera")
    predictions = task["predictions"][str(k)]
    for step, style, alpha in (("0", ":", .55), ("1", "--", .8), ("10", "-", 1.)):
        name = "Antes de adaptar" if step == "0" else f"{step} paso{'s' if step != '1' else ''}"
        ax.plot(grid, predictions[step], style, color=color, alpha=alpha, label=name)
    ax.scatter(task["x"][:k], task["y"][:k], color=INK, marker="^", s=22, zorder=4,
               label="Puntos usados para adaptar (K)")


# Columns of Fig. 2 and of every row of Fig. 7, in the order of the paper (MAML K = 5, MAML K = 10,
# pretrained K = 5, pretrained K = 10). FOMAML is our addition: two extra columns at the end, so the
# four panels of the paper keep their place (additions add, they do not replace).
QUALITATIVE_COLUMNS = (("S1-MAML", 5), ("S1-MAML", 10), ("S1-PRE", 5), ("S1-PRE", 10),
                       ("S1-FOMAML", 5), ("S1-FOMAML", 10))
FIG2_HALF = "fig2_k5"  # the Fig. 2 task with its K points in the right half (R5)
QUALITATIVE_YLIM = (-6.5, 6.5)  # amplitudes go up to 5 (Sec. 5.1); a prediction beyond is cut, not rescaled


def qualitative_title(spec, k, alpha):
    """Panel titles as in the paper: "MAML, K=5" and "pretrained, K=5, step size=0.01"."""
    if spec == "S1-PRE":
        return f"Preentrenado, K = {k}, paso = {alpha:g}"
    return f"{METHODS[spec][0]}, K = {k}" + (" (agregado)" if spec == "S1-FOMAML" else "")


def qualitative_figure(path, grid, cells, name, suffix, row_labels=None, suptitle=None):
    """cells[row][col] = (task, spec, k, title): one panel each, drawn as in Fig. 2 and 7 of the paper."""
    rows, cols = len(cells), len(cells[0])
    fig, axes = plt.subplots(rows, cols, figsize=(2.25 * cols, 1.95 * rows + .7), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    for r, row in enumerate(cells):
        for c, (task, spec, k, title) in enumerate(row):
            ax = axes[r, c]
            _qualitative_panel(ax, task, grid, spec, k)
            if task["name"] == FIG2_HALF:
                ax.axvspan(grid[0], 0, color="#f2f2f2", zorder=0, lw=0)
            ax.set_title(title, fontsize=7.5)
            ax.set_ylim(*QUALITATIVE_YLIM)
        if row_labels:
            axes[r, 0].set_ylabel(row_labels[r])
    for ax in axes[-1]:
        ax.set_xlabel("x")
    handles = [plt.Line2D([], [], color=MUTED, linestyle=s, label=l)
               for s, l in ((":", "Antes de adaptar"), ("--", "1 paso"), ("-", "10 pasos"))]
    handles += [plt.Line2D([], [], color=INK, lw=1.4, label="Sinusoide verdadera"),
                plt.Line2D([], [], color=INK, marker="^", linestyle="none", label="Puntos usados para adaptar (K)")]
    used = list(dict.fromkeys(spec for row in cells for _, spec, _, _ in row))
    handles += [plt.Line2D([], [], color=METHODS[s][1], lw=3, label=METHODS[s][0]) for s in used]
    if any(task["name"] == FIG2_HALF for row in cells for task, *_ in row):
        handles.append(matplotlib.patches.Patch(color="#f2f2f2", label="Sin puntos para adaptar"))
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 6))
    if suptitle:
        fig.suptitle(suptitle, fontsize=9)
    _save(fig, path, name, suffix)


def fig7_rows(qualitative):
    return sorted({t["name"].split("_")[1] for t in qualitative["tasks"] if t["name"].startswith("fig7_")}, key=int)


def _qualitative(path, runs, suffix=PYTORCH):
    """fig_s1_cualitativo (Fig. 2: one row) and fig_s1_muestras (Fig. 7: six rows), with the columns of
    the paper plus FOMAML. Tasks come from qualitative_tasks() and are the same for every method."""
    columns = [(spec, k) for spec, k in QUALITATIVE_COLUMNS if spec in runs]
    if not columns:
        return
    first = runs[columns[0][0]][0]["qualitative"]
    by_name = {spec: {t["name"]: t for t in runs[spec][0]["qualitative"]["tasks"]} for spec, _ in columns}
    alpha = lambda spec, k: runs[spec][0]["qualitative"]["alpha_by_k"][str(k)]  # each method its own
    cell = lambda name, spec, k: (by_name[spec][name], spec, k, qualitative_title(spec, k, alpha(spec, k)))
    grid = first["grid"]
    qualitative_figure(path, grid, [[cell(f"fig2_k{k}", spec, k) for spec, k in columns]],
                       "fig_s1_cualitativo", suffix)
    qualitative_figure(path, grid, [[cell(f"fig7_{row}_k{k}", spec, k) for spec, k in columns]
                                    for row in fig7_rows(first)], "fig_s1_muestras", suffix)


def _training(path, runs):
    specs = _ordered(runs)
    fig, axes = plt.subplots(1, len(specs), figsize=(2.5 * len(specs) + .4, 2.6), squeeze=False,
                             layout="constrained")
    meta = {"S1-MAML", "S1-FOMAML"}
    for ax, spec in zip(axes[0], specs, strict=True):
        label, color, _, _ = METHODS[spec]
        for i, run in enumerate(runs[spec]):
            first = i == 0
            train, val = run["training_curve"], run["validation_curve"]
            it, vit = [p["iteration"] for p in train], [p["iteration"] for p in val]
            if spec in meta:
                # cbfinn/maml logs both: total_loss1 (pre) and total_losses2 (post).
                ax.plot(it, [p["pre_update_loss"] for p in train], ":", color=MUTED, lw=1,
                        label="Entren., antes de adaptar" if first else None)
            ax.plot(it, [p["loss"] for p in train], color=color, alpha=.35, lw=1,
                    label=("Entren., tras 1 paso" if spec in meta else "Entrenamiento") if first else None)
            ax.plot(vit, [p["validation_loss"] for p in val], color=color, lw=1.4,
                    label="Validación (lote fijo)" if first else None)
        ax.set(yscale="log", xlabel="Iteración", title=label)
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.legend(fontsize=6.5)
    axes[0, 0].set_ylabel("Pérdida (MSE)")
    _save(fig, path, "fig_s1_entrenamiento")


def _cost(path, summary, runs):
    if not {"S1-MAML", "S1-FOMAML"} <= summary.keys():
        return
    specs = ["S1-MAML", "S1-FOMAML"]
    memory_key = next(iter(k for k in runs[specs[0]][0]["performance"] if k.endswith("_bytes")))
    measures = [("seconds_per_iteration", 1e3, "ms por meta-iteración"),
                (memory_key, 2 ** -20, "Memoria pico (MiB)" + (" GPU" if "cuda" in memory_key else " proceso"))]
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.4), layout="constrained")
    for ax, (key, scale, title) in zip(axes, measures, strict=True):
        for x, spec in enumerate(specs):
            label, color, marker, _ = METHODS[spec]
            values = np.array([r["performance"][key] for r in runs[spec]]) * scale
            ax.bar(x, values.mean(), width=.55, color=color, alpha=.85)
            ax.scatter(np.full(len(values), x), values, color=INK, s=10, zorder=3)
            ax.annotate(f"{values.mean():.3g}", (x, values.mean()), ha="center", va="bottom",
                        xytext=(0, 3), textcoords="offset points", color=INK)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.15)
        ax.set(xticks=range(len(specs)), xticklabels=[METHODS[s][0] for s in specs], title=title)
        ax.grid(axis="x", visible=False)
    _save(fig, path, "fig_s1_costo")

    ks = list(summary["S1-MAML"]["mse"])
    fig, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
    for k, color, marker in zip(ks, ("#257de0", "#f47230", "#6a4ce2"), "os^"):
        diff = _paired_difference(runs, "S1-MAML", "S1-FOMAML", k)
        steps = np.arange(len(diff["mean"]))
        ax.plot(steps, diff["mean"], color=color, marker=marker, markersize=4, label=f"K = {k}")
        ax.fill_between(steps, diff["ci95_low"], diff["ci95_high"], color=color, alpha=.18, lw=0)
    ax.axhline(0, color=MUTED, lw=.8)
    ax.set(xlabel="Pasos de gradiente en test", ylabel="MSE FOMAML − MSE MAML", xticks=steps,
           title="> 0: FOMAML peor (IC 95% sobre tareas emparejadas)")
    ax.legend()
    _save(fig, path, "fig_s1_fomaml_vs_maml")


# ---------------------------------------------------------------- tables

def diverging(mses, step):
    """Tasks whose MSE at `step` is infinite or above DIVERGE_MSE (a "tarea que diverge")."""
    values = np.asarray(mses, dtype=np.float64)[:, step]
    with np.errstate(invalid="ignore"):
        return int((~np.isfinite(values) | (values > DIVERGE_MSE)).sum())


def _table2_rows(runs, tf1, protocol_key, protocol_label):
    """Rows of the Table 2 style table (K = 5, steps 1, 5, 10) for one protocol.

    Each row: method, source, run id, then per step the mean, the 95% margin, the number of diverging
    tasks and the median. A run with diverging tasks at a step is not summarised by its mean (one task
    at 10^30 makes it meaningless): the cell says "diverge (n/600)" and the median is in its own table.
    """
    rows = []
    sources = []
    if tf1 is not None:
        sources.append(("código de los autores", "corrida",
                        {spec: [r["mse"][5] for r in tf1[spec]] for spec in tf1 if 5 in tf1[spec][0]["mse"]}))
    sources.append(("nuestra traducción", "semilla", {spec: [r[protocol_key][5] for r in seeds]
                                                      for spec, seeds in runs.items()}))
    for source, unit, by_spec in sources:
        for spec in [s for s in METHODS if s in by_spec]:
            arrays = [np.asarray(a, dtype=np.float64) for a in by_spec[spec]]
            for i, mses in enumerate(arrays):
                part = official_interval(mses) if protocol_key == "errors_oficial" else interval(mses)
                margin = (part["ci95"] if "ci95" in part
                          else [h - m for h, m in zip(part["ci95_high"], part["mean"], strict=True)])
                rows.append({"spec": spec, "source": f"{source}, {protocol_label}", "run": f"{unit} {i}",
                             "mean": [part["mean"][s] for s in TABLE2_STEPS],
                             "margin": [margin[s] for s in TABLE2_STEPS],
                             "diverging": [diverging(mses, s) for s in TABLE2_STEPS],
                             "n": len(mses), "median": [float(_median(mses[:, s])) for s in TABLE2_STEPS]})
            if len(arrays) > 1:  # interval across the run means (each run is one replication)
                with np.errstate(invalid="ignore", over="ignore"):
                    across = interval(np.stack([a.mean(axis=0) for a in arrays]))
                    medians = _median(np.stack(arrays), axis=1)  # run × step
                rows.append({"spec": spec, "source": f"{source}, {protocol_label}",
                             "run": f"media de {len(arrays)} {unit}s (IC entre {unit}s)",
                             "mean": [across["mean"][s] for s in TABLE2_STEPS],
                             "margin": [across["ci95_high"][s] - across["mean"][s] for s in TABLE2_STEPS],
                             "diverging": [sum(diverging(a, s) > 0 for a in arrays) for s in TABLE2_STEPS],
                             "n": len(arrays), "median": [float(np.median(medians[:, s])) for s in TABLE2_STEPS],
                             "runs_unit": unit, "median_label": f"mediana de las {len(arrays)} {unit}s"})
    return rows


def _cell(row, i, *, median=False):
    if median:
        return f"{row['median'][i]:.3f}"
    bad = row["diverging"][i]
    if bad:
        return (f"diverge ({bad}/{row['n']} {row['runs_unit']}s)" if "runs_unit" in row
                else f"diverge ({bad}/{row['n']})")
    return rf"${row['mean'][i]:.3f} \pm {row['margin'][i]:.3f}$"


def _tables(path, summaries, runs, tf1=None):
    """Table 2 style (K = 5, steps 1, 5, 10): the paper, the authors' code (Docker) per run and its mean,
    our port per seed and its mean, under the official protocol (the one of Table 2); then our port with
    the grid. tab_s1_5shot: mean ± 95% margin, or "diverge (n)"; tab_s1_5shot_mediana: the median per
    task, our own summary (level 3), which stays readable when a few tasks diverge."""
    groups = [_table2_rows(runs, tf1, "errors_oficial", "protocolo oficial"),
              _table2_rows(runs, None, "errors", "grilla")]
    header = ["metodo", "fuente", "corrida", *(f"mse_{s}pasos" for s in TABLE2_STEPS),
              *(f"ic95_{s}pasos" for s in TABLE2_STEPS), *(f"tareas_divergentes_{s}pasos" for s in TABLE2_STEPS),
              *(f"mediana_{s}pasos" for s in TABLE2_STEPS), *(f"cociente_vs_paper_{s}pasos" for s in TABLE2_STEPS)]
    rows = [header]
    for spec, values in TABLE2.items():
        rows.append([METHODS[spec][0], "paper (Tabla 2)", "", *values, *[""] * 12])
    for group in groups:
        for row in group:
            paper = TABLE2.get(row["spec"])
            ratio = ([m / p if not b else "" for m, p, b in zip(row["mean"], paper, row["diverging"], strict=True)]
                     if paper else [""] * 3)
            rows.append([METHODS[row["spec"]][0], row["source"], row["run"], *row["mean"], *row["margin"],
                         *row["diverging"], *row["median"], *ratio])
    with open(path / "tab_s1_5shot.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    for name, median in (("tab_s1_5shot", False), ("tab_s1_5shot_mediana", True)):
        what = "mediana por tarea" if median else r"media $\pm$ IC 95\%"
        notes = (["% K = 5; mediana por tarea de cada corrida o semilla (nivel 3: sigue siendo legible cuando",
                  "% unas pocas tareas divergen). Fila resumen: mediana de esas medianas."] if median else
                 [f"% K = 5; {what}. diverge (n/N): n tareas de N con MSE no finito o > {DIVERGE_MSE:g} en ese paso;",
                  "% en la fila de la media, cuántas corridas o semillas tienen alguna tarea que diverge."])
        lines = [*notes,
                 r"\begin{tabular}{lllrrr}", r"\hline",
                 r"Método & Fuente & Corrida & 1 paso & 5 pasos & 10 pasos \\", r"\hline"]
        if not median:
            lines += [" & ".join([METHODS[spec][0], "paper (Tabla 2)", "", *(f"{v:.2f}" for v in values)]) + r" \\"
                      for spec, values in TABLE2.items()]
        for group in groups:
            lines.append(r"\hline")
            for row in group:
                run = (row["median_label"] if median and "median_label" in row else row["run"])
                lines.append(" & ".join([METHODS[row["spec"]][0], row["source"], run,
                                         *(_cell(row, i, median=median) for i in range(len(TABLE2_STEPS)))])
                             + r" \\")
        lines += [r"\hline", r"\end{tabular}"]
        (path / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Every comparison with a paper number (only Table 2 gives exact sinusoid numbers).
    with open(path / "s1_vs_paper.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["nivel", "fuente_paper", "protocolo", "metodo", "k", "paso", "valor_paper",
                         "nuestro_media", "cociente"])
        for protocol, summary in summaries.items():
            for spec in ("S1-MAML", "S1-PRE"):
                if spec not in summary:
                    continue
                for step, paper in zip(TABLE2_STEPS, TABLE2[spec], strict=True):
                    ours = summary[spec]["mse"][5]["tasks"]["mean"][step]
                    writer.writerow([1, "Tabla 2 (exacto)", protocol, spec, 5, step, paper, ours, ours / paper])

    # Every number behind the curves, long format, for LaTeX/pgfplots or a spreadsheet.
    with open(path / "s1_mse.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["protocolo", "metodo", "k", "paso", "mse_media", "ic95_bajo", "ic95_alto",
                         "mse_mediana", "tareas_no_finitas", "n_tareas", "n_semillas",
                         "ic95_semillas_bajo", "ic95_semillas_alto"])
        for protocol, summary in summaries.items():
            for spec in _ordered(summary):
                for k, curve in summary[spec]["mse"].items():
                    tasks, seeds = curve["tasks"], curve.get("seeds")
                    for step, mean in enumerate(tasks["mean"]):
                        writer.writerow([protocol, spec, k, step, mean, tasks["ci95_low"][step],
                                         tasks["ci95_high"][step], tasks["median"][step],
                                         tasks["non_finite"][step], tasks["n"], len(curve["seed_means"]),
                                         seeds["ci95_low"][step] if seeds else "",
                                         seeds["ci95_high"][step] if seeds else ""])

    # Per-seed stability counts.
    with open(path / "s1_estabilidad.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["protocolo", "metodo", "k", "semilla", "n_tareas", "tareas_con_subida",
                         "tareas_rebote_2x", "tareas_no_finitas", "mediana_paso1", "mediana_paso10",
                         "p90_paso10", "max_finito_paso10"])
        for protocol, summary in summaries.items():
            for spec in _ordered(summary):
                for k, curve in summary[spec]["mse"].items():
                    for seed, st in zip(summary[spec]["seeds"], curve.get("stability_by_seed", [])):
                        writer.writerow([protocol, spec, k, seed, st["n"], st["tasks_with_increase"],
                                         st["tasks_rebound_2x"], st["tasks_non_finite"], st["median"][1],
                                         st["median"][10], st["p90"][10], st["max_finite"][10]])


def _stability_figure(path, runs):
    """Grid protocol: median and 10–90 percentile band across tasks (seed-averaged), log scale."""
    specs = [s for s in METHODS if s in runs and s != "S1-ORACLE"]
    ks = list(runs[specs[0]][0]["errors"])
    fig, axes = plt.subplots(1, len(ks), figsize=(2.6 * len(ks) + .6, 2.9), squeeze=False,
                             sharey=True, layout="constrained")
    for ax, k in zip(axes[0], ks, strict=True):
        for spec in specs:
            label, color, marker, style = METHODS[spec]
            with np.errstate(invalid="ignore"):
                per_task = np.mean([r["errors"][k] for r in runs[spec]], axis=0, dtype=np.float64)
            finite = np.where(np.isfinite(per_task), per_task, np.nan)
            steps = np.arange(per_task.shape[1])
            increases = stability(per_task)["tasks_with_increase"]
            diverged = int((~np.isfinite(per_task)).any(axis=1).sum())
            ax.plot(steps, _median(per_task, axis=0), style, color=color, marker=marker, markersize=4,
                    label=f"{label}: {increases} con subida > 10%, {diverged} divergen")
            ax.fill_between(steps, np.nanpercentile(finite, 10, axis=0), np.nanpercentile(finite, 90, axis=0),
                            color=color, alpha=.15, lw=0)
        ax.set(yscale="log", xlabel="Pasos de gradiente en test", title=f"K = {k}", xticks=steps)
        ax.legend(fontsize=6)
    axes[0, 0].set_ylabel("MSE por tarea (mediana, p10–p90)")
    _save(fig, path, "fig_s1_estabilidad")


OFFICIAL_CODE = Path("results") / "01_sinusoides" / "oficial_tf1"


def official_code_runs(root=OFFICIAL_CODE):
    """Runs of the authors' code in Docker (scripts/run_oficial_tf1.py): {spec: [{"corrida", "mse": {K: 600x11}}]}."""
    out = {}
    for run in sorted(root.glob("S1-*/corrida*")):
        mse = {int(f.stem.split("_k")[1]): np.load(f) for f in run.glob("mse_k*.npy")}
        if mse:
            out.setdefault(run.parent.name, []).append({"corrida": run.name, "mse": mse})
    return out


def compare_official_code(path, runs, tf1):
    """Three columns per method, K and step: the paper (Table 2, K = 5 only), the authors' code run by us
    and our PyTorch port. The last two use the same 600 test tasks (np.random.seed(1)), so the
    difference ours − theirs is paired by task."""
    out = {}
    with open(path / "s1_vs_codigo_oficial.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metodo", "k", "paso", "paper_tabla2", "codigo_oficial_media", "codigo_oficial_corridas",
                         "nuestro_media", "nuestro_semillas", "nuestro_menos_oficial_ic95_bajo",
                         "nuestro_menos_oficial_ic95_alto"])
        for spec, theirs_runs in tf1.items():
            if spec not in runs:
                continue
            for k in sorted(theirs_runs[0]["mse"]):
                theirs = np.mean([r["mse"][k] for r in theirs_runs], axis=0, dtype=np.float64)
                ours = np.mean([r["errors_oficial"][k] for r in runs[spec]], axis=0, dtype=np.float64)
                with np.errstate(invalid="ignore"):  # inf − inf where both diverge: NaN, counted as non-finite
                    difference = interval(ours - theirs)
                out[f"{spec} K={k}"] = {"codigo_oficial": theirs.mean(0).tolist(), "nuestro": ours.mean(0).tolist(),
                                        "diferencia": difference, "corridas_oficiales": len(theirs_runs),
                                        # per step: how many runs (seeds) have a diverging task there
                                        "diverge_oficial": [sum(diverging(r["mse"][k], s) > 0 for r in theirs_runs)
                                                            for s in range(theirs.shape[1])],
                                        "diverge_nuestro": [sum(diverging(r["errors_oficial"][k], s) > 0
                                                                for r in runs[spec]) for s in range(theirs.shape[1])]}
                for step in range(theirs.shape[1]):
                    paper = (TABLE2[spec][TABLE2_STEPS.index(step)]
                             if k == 5 and spec in TABLE2 and step in TABLE2_STEPS else "")
                    writer.writerow([spec, k, step, paper, theirs[:, step].mean(), len(theirs_runs),
                                     ours[:, step].mean(), len(runs[spec]), difference["ci95_low"][step],
                                     difference["ci95_high"][step]])
    return out


def write_report(path, runs, *, smoke, official_code=None):
    """official_code: official_code_runs(); None or {} skips the comparison with the authors' code."""
    summary = summarize(runs)
    official = summarize(runs, "errors_oficial")
    report = {"smoke": smoke, "paper_table2": TABLE2,
              "protocolos": {"oficial": official, "grilla": summary}, "methods": summary}
    if not smoke:
        # R1/R2 against Table 2 are judged with the official protocol (the one of Table 2).
        report["comparacion"] = {"oficial": comparison(official, runs, "errors_oficial"),
                                 "grilla": comparison(summary, runs)}
    save_json(path / "s1_resumen.json", report)
    ks = list(summary[next(iter(summary))]["mse"])
    for k in ks:
        _curves(path, summary, [k], log=False, name=f"fig_s1_curvas_k{k}")
    _curves(path, summary, ks, log=False, name="fig_s1_curvas")
    _curves(path, summary, ks, log=True, name="fig_s1_curvas_log")
    _curves(path, official, ks, log=False, name="fig_s1_curvas_oficial", official=True)
    for k in ks:  # one image per K, as Fig. 6 (three images) and Fig. 3 (= the K = 10 one)
        _curves(path, official, [k], log=False, name=f"fig_s1_curvas_oficial_k{k}", official=True)
    _stability_figure(path, runs)
    _qualitative(path, runs)
    _training(path, runs)
    _cost(path, summary, runs)
    _tables(path, {"oficial": official, "grilla": summary}, runs, official_code or None)
    if official_code:
        report["codigo_oficial"] = compare_official_code(path, runs, official_code)
        save_json(path / "s1_resumen.json", report)
    return report
