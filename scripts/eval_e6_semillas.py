"""Tables and figures of experiment E6: variability between seeds and runs. Pure aggregator.

    uv run python scripts/eval_e6_semillas.py [--smoke]

Reads only run files (never diagnostics), without training or re-evaluating anything:
- sinusoids: errors.npz, metrics.json and env.json of S1-* (results/01_sinusoides/), plus E6-S1-MAML (seeds 3-9,
  results/03_experimentos/E6/), and mse_k*.npy and train.log of the authors' code (results/01_sinusoides/oficial_tf1/);
- Nav2D: returns.npz, metrics.json, config.yaml, env.json and model.pt (log_std) of N1-*, N2-* (results/02_nav2d/),
  E9-N2-* (results/03_experimentos/E9/), E1-N2-FOMAML* (results/03_experimentos/E1/) and E6-N2-* (results/03_experimentos/E6/);
- the *_resumen.json of figures/ only for Control 1 (if one is missing it is logged and skipped).
Smoke: results/01_sinusoides/smoke/, results/smoke/02_nav2d/, results/smoke/03_experimentos/{E9,E1,E6}/; missing
sources are skipped. Output: figures/03_experimentos/E6/ (smoke: figures/smoke/03_experimentos/E6/).
"""

import argparse
import csv
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import fisher_exact, spearmanr, t as student_t  # noqa: E402

from maml.experiment_nav2d import run_folder  # noqa: E402
from maml.experiment_sinusoid import percentile_with_diverged  # noqa: E402
from maml.common import load_config, log_to_file, save_json  # noqa: E402
from maml.nav2d_report import TABLE4, bootstrap_band, ci95, load_runs, read_published  # noqa: E402
from maml.sinusoid_eval import interval, median_with_diverged, official_interval  # noqa: E402
from maml.sinusoid_report import DIVERGE_MSE, METHODS as S1_STYLE, TABLE2, TABLE2_STEPS, official_code_runs  # noqa: E402

E6_BOOT_SEED = 2021  # fixed before looking at the results
N_BOOT = 2000
KS = (5, 10, 20)
SIN_STEPS = (0, 1, 5, 10)
FIG_SIN_STEPS = (1, 5, 10)
SIN_SPECS = ("S1-MAML", "S1-FOMAML", "S1-PRE", "S1-ORACLE")
SECONDARY_MSE = 10.0  # secondary threshold of the overlap; the main one is DIVERGE_MSE
TF1_POINTS = 69  # train.log of the authors: one line every 1000 iterations, 1000..69000 (main.py:126-130)
NAV_STEPS = 5
# E6-* (seeds 3-9) are exact copies of these specs; the report adds them to their pair.
E6_PAIRS = {"E6-S1-MAML": "S1-MAML", "E6-N2-MAML": "N2-MAML", "E6-N2-100IT": "E9-N2-100IT"}
NAV_SPECS = [  # (spec, folder under results/[smoke/])
    *[(f"N1-{m}", "02_nav2d") for m in ("MAML", "FOMAML", "MAML-ADAM", "PRE", "RANDOM", "ORACLE")],
    *[(f"N2-{m}", "02_nav2d") for m in ("MAML", "PRE", "RANDOM", "ORACLE")],
    ("E9-N2-100IT", "03_experimentos/E9"), ("E9-N2-COD", "03_experimentos/E9"),
    ("E1-N2-FOMAML", "03_experimentos/E1"), ("E1-N2-FOMAML-100IT", "03_experimentos/E1"),
]
TRPO_SPECS = {"N1-MAML", "N2-MAML", "N1-FOMAML", "E1-N2-FOMAML", "E1-N2-FOMAML-100IT", "E9-N2-100IT", "E9-N2-COD",
              "N1-ORACLE", "N2-ORACLE"}
ALT_SPECS = ("N2-MAML", "E9-N2-100IT")  # best and last
# Specs in the regime of Table 4 (-dist, MAML/FOMAML): paper_en_ic_semilla, en_ic_pkl_publicado, Spearman.
REGIME_SPECS = ("N2-MAML", "E9-N2-100IT", "E9-N2-COD", "E1-N2-FOMAML", "E1-N2-FOMAML-100IT")
FIG_NAV_SPECS = ("N2-MAML", "E9-N2-100IT", "E9-N2-COD", "E1-N2-FOMAML", "E1-N2-FOMAML-100IT", "N2-PRE", "N2-ORACLE")
NAV_COLORS = {"N2-MAML": "g", "E9-N2-100IT": "#0284c7", "E9-N2-COD": "#d97706", "E1-N2-FOMAML": "#b45309",
              "E1-N2-FOMAML-100IT": "#7c3aed", "N2-PRE": "b", "N2-ORACLE": "r"}
CODE_LABEL = {"pytorch": "PyTorch", "tf1": "código de los autores (TF1)"}
SEED_COLORS = plt.get_cmap("tab10").colors


# ------------------------------------------------------------------------------------- statistics


def between_runs(values):
    """Spread between runs of one statistic (one value per run): n, mean, sigma (ddof = 1; None if n < 2), range."""
    v = np.asarray(values, dtype=np.float64)
    n = int(v.size)
    if n == 0:
        return {"n": 0, "media": None, "sigma": None, "min": None, "max": None, "rango": None}
    with np.errstate(invalid="ignore", over="ignore"):
        return {"n": n, "media": float(v.mean()), "sigma": float(v.std(ddof=1)) if n >= 2 else None,
                "min": float(v.min()), "max": float(v.max()), "rango": float(v.max() - v.min())}


def ratios(spread, se, ic95):
    """sigma_runs / SE (1 sigma vs 1 sigma, the main one), sigma_runs / IC95 and range / (2 IC95). None when undefined."""
    sigma, rng = spread["sigma"], spread["rango"]
    div = lambda a, b: None if a is None or b is None or not np.isfinite(b) or b <= 0 or not np.isfinite(a) \
        else float(a / b)
    return {"sigma_sobre_se": div(sigma, se), "sigma_sobre_ic95": div(sigma, ic95),
            "rango_sobre_2ic95": div(rng, None if ic95 is None else 2 * ic95)}


def task_interval(matrix, protocol):
    """Per step: mean over tasks, SE_tasks and IC95_tasks of one run (matrix: tasks x steps).

    oficial: official_interval (main.py:200-201, std ddof = 0, IC95 = 1.96 SE);
    grilla: interval (std ddof = 1, IC95 = t_{0.975, n-1} SE)."""
    m = np.asarray(matrix, dtype=np.float64)
    n = len(m)
    if protocol == "oficial":
        part = official_interval(m)
        ic = np.array(part["ci95"])
        se = ic / 1.96
    else:
        part = interval(m)
        ic = np.array(part["ci95_high"]) - np.array(part["mean"])
        se = ic / student_t.ppf(0.975, n - 1) if n > 1 else np.full_like(ic, np.nan)
    return {"media": np.array(part["mean"]), "se": se, "ic95": ic, "n": n}


def diverging_tasks(matrix, step, threshold=DIVERGE_MSE):
    """Number of tasks whose MSE at `step` is non-finite or above threshold (sinusoid_report.diverging for 100)."""
    with np.errstate(invalid="ignore"):
        values = np.asarray(matrix, dtype=np.float64)[:, step]
        return int((~np.isfinite(values) | (values > threshold)).sum())


def bootstrap_median(column, n_boot=N_BOOT, seed=E6_BOOT_SEED):
    """Bootstrap over tasks of median_with_diverged (NaN -> +inf) of one column (tasks,).

    Returns (median, SE_boot = std of the bootstrap medians (ddof = 1), IC95_boot = (p97.5 - p2.5) / 2).
    The resampling is the same for every call with the same number of tasks (fixed seed)."""
    values = np.where(np.isnan(np.asarray(column, dtype=np.float64)), np.inf, column)
    idx = np.random.default_rng(seed).integers(0, len(values), size=(n_boot, len(values)))
    medians = median_with_diverged(values[idx], axis=1)
    with np.errstate(invalid="ignore"):
        se = float(medians.std(ddof=1)) if np.isfinite(medians).all() else float("inf")
    low, high = percentile_with_diverged(medians, [2.5, 97.5])
    ic = float((high - low) / 2) if np.isfinite(high) else float("inf")
    return float(median_with_diverged(values)), se, ic


def bad_task_set(matrix, threshold, first_step=1):
    """Tasks with MSE non-finite or > threshold at some step >= first_step (step 0 is always excluded)."""
    m = np.asarray(matrix, dtype=np.float64)[:, max(first_step, 1):]
    with np.errstate(invalid="ignore"):
        return set(np.flatnonzero((~np.isfinite(m) | (m > threshold)).any(axis=1)).tolist())


def overlap(a, b, n):
    """|A|, |B|, |A ∩ B|, expected intersection under independence (|A||B| / N, hypergeometric) and Jaccard.

    Jaccard: 0.0 if one set is empty and the other is not; None if both are empty."""
    a, b = set(a), set(b)
    union = len(a | b)
    return {"tam_a": len(a), "tam_b": len(b), "interseccion": len(a & b), "esperada": len(a) * len(b) / n,
            "jaccard": (len(a & b) / union) if union else None}


TF1_LINE = re.compile(r"^(Pretrain )?Iteration (\d+): (\S+), (\S+)\s*$")


def parse_tf1_log(text):
    """train.log of cbfinn/maml (main.py:126-130): 'Iteration N: pre, post' and 'Pretrain Iteration N: pre, post'.

    Returns [{"iteration", "pre", "post", "pretrain"}] (floats; 'nan' / 'inf' parse as such)."""
    out = []
    for line in text.splitlines():
        match = TF1_LINE.match(line.strip())
        if match:
            out.append({"iteration": int(match.group(2)), "pre": float(match.group(3)),
                        "post": float(match.group(4)), "pretrain": bool(match.group(1))})
    return out


def spearman(x, y):
    """Spearman rank correlation; None when n < 3 or one variable is constant."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    rho, p = spearmanr(x, y)
    return {"rho": float(rho), "p": float(p), "n": int(len(x))}


def trpo_rejections(history):
    """Total TRPO rejections and by reason (as eval_e1_fomaml.trpo_diagnostics)."""
    rejected = [r for r in history if r.get("rejected")]
    nan = [r for r in rejected if {"loss NaN", "KL NaN"} & set(r.get("reasons", []))]
    rest = [r for r in rejected if r not in nan]
    return {"total": len(rejected), "nan": len(nan),
            "loss_no_mejora": sum("loss no mejora" in r.get("reasons", []) for r in rest),
            "kl_mayor": sum("KL > max" in r.get("reasons", []) for r in rest),
            "motivos": dict(Counter(m for r in rejected for m in r.get("reasons", [])))}


# ------------------------------------------------------------------------------------------- output


def _tex_escape(value):
    """Escape a cell for standard pdflatex (booktabs), converting Unicode math symbols and < / >."""
    s = str(value).replace("\\", "/")
    for old, new in (("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"),
                     ("±", r"$\pm$"), ("−", r"$-$"), ("σ", r"$\sigma$"), ("²", r"$^2$"), ("≤", r"$\le$"),
                     ("≥", r"$\ge$"), ("×", r"$\times$"), ("≈", r"$\approx$"), ("∩", r"$\cap$"), ("∪", r"$\cup$"),
                     ("—", "--"), ("–", " -- "), ("→", r"$\to$"), ("▲", r"$\blacktriangle$"),
                     ("<=", r"$\le$"), (">=", r"$\ge$"), ("<", r"$<$"), (">", r"$>$")):
        s = s.replace(old, new)
    return s.replace("$$", "")


def write_table(out, name, header, rows):
    """CSV and a plain LaTeX tabular with the same cells (pdflatex-safe)."""
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    lines = [r"\begin{tabular}{" + "l" * len(header) + "}", r"\toprule", " & ".join(map(_tex_escape, header)) + r" \\",
             r"\midrule"] + [" & ".join(map(_tex_escape, row)) + r" \\" for row in rows] + [r"\bottomrule", r"\end{tabular}"]
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt(x, digits=3):
    if x is None:
        return "—"
    if isinstance(x, (bool, np.bool_)):
        return "sí" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return "inf" if np.isinf(x) else "nan" if np.isnan(x) else f"{x:.{digits}f}"


def save_fig(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def e6_folder(smoke):
    """results/[smoke/]03_experimentos/E6 (the rule of experiment_nav2d.run_folder, also used by run_sinusoid.py)."""
    return run_folder("E6-N2-MAML", 0, smoke).parent.parent


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


# ----------------------------------------------------------------------------------------- sinusoids


def load_sinusoids(smoke):
    """{"pytorch": {spec: [run]}, "tf1": {spec: [run]}}; run = {"id", "origen", "errors": {protocol: {K: matrix}},
    "amplitude", "phase", "curva", "device", "carpeta"}. E6-S1-MAML runs are added to S1-MAML."""
    root = Path("results") / "01_sinusoides" / ("smoke" if smoke else "")
    e6_root = e6_folder(smoke)
    data = {"pytorch": {}, "tf1": {}}
    sources = [(spec, spec, root / spec) for spec in SIN_SPECS]
    sources += [(pair, e6, e6_root / e6) for e6, pair in E6_PAIRS.items() if pair in SIN_SPECS]
    for spec, origin, folder_root in sources:
        for folder in sorted(folder_root.glob("seed*"), key=lambda p: int(p.name[4:]) if p.name[4:].isdigit() else 0):
            if not (folder / "errors.npz").exists():
                continue
            run = {"id": f"s{folder.name[4:]}", "origen": origin, "carpeta": str(folder),
                   "errors": {"oficial": {}, "grilla": {}}, "amplitude": {}, "phase": {}}
            with np.load(folder / "errors.npz") as arrays:
                for protocol in ("oficial", "grilla"):
                    for k in KS:
                        if f"{protocol}_k{k}" in arrays.files:
                            run["errors"][protocol][k] = arrays[f"{protocol}_k{k}"].astype(np.float64)
                            if protocol == "oficial":
                                run["amplitude"][k] = arrays[f"oficial_k{k}_amplitude"]
                                run["phase"][k] = arrays[f"oficial_k{k}_phase"]
            metrics = read_json(folder / "metrics.json") or {}
            run["curva"] = [(r["iteration"], r["pre_update_loss"], r["loss"]) for r in metrics.get("training_curve", [])]
            run["device"] = (read_json(folder / "env.json") or {}).get("device")
            data["pytorch"].setdefault(spec, []).append(run)
    tf1_root = Path("results") / "01_sinusoides" / "oficial_tf1" / ("smoke" if smoke else "")
    for spec, runs in official_code_runs(tf1_root).items():
        for r in runs:
            log = tf1_root / spec / r["corrida"] / "train.log"
            points = parse_tf1_log(log.read_text(encoding="utf-8", errors="replace")) if log.exists() else []
            data["tf1"].setdefault(spec, []).append({
                "id": f"c{r['corrida'].removeprefix('corrida')}", "origen": spec, "carpeta": str(tf1_root / spec / r["corrida"]),
                "errors": {"oficial": {k: m.astype(np.float64) for k, m in r["mse"].items()}},
                "curva": [(p["iteration"], p["pre"], p["post"]) for p in points], "log": str(log),
                "log_puntos": points})
    return data


def sinusoid_summary(data):
    """Rows of tab_e6_sinusoides (mean) and tab_e6_sinusoides_mediana (median) and the structured summary."""
    mean_rows, median_rows, summary = [], [], {}
    for code, specs in data.items():
        for protocol in ("oficial", "grilla"):
            for spec in SIN_SPECS:
                runs = specs.get(spec, [])
                for k in KS:
                    mats = [(r["id"], r["origen"], r["errors"].get(protocol, {}).get(k)) for r in runs]
                    mats = [(rid, orig, m) for rid, orig, m in mats if m is not None]
                    if not mats:
                        continue
                    per_run = [task_interval(m, protocol) for _, _, m in mats]
                    cell = {"corridas": [rid for rid, _, _ in mats], "origenes": [orig for _, orig, _ in mats],
                            "n_tareas": int(len(mats[0][2])), "pasos": {}}
                    for step in SIN_STEPS:
                        if step >= mats[0][2].shape[1]:
                            continue
                        div = [diverging_tasks(m, step) for _, _, m in mats]
                        means = [p["media"][step] for p in per_run]
                        se = float(np.mean([p["se"][step] for p in per_run]))
                        ic = float(np.mean([p["ic95"][step] for p in per_run]))
                        spread = between_runs(means)
                        diverges = any(div)
                        boot = [bootstrap_median(m[:, step]) for _, _, m in mats]
                        med_spread = between_runs([b[0] for b in boot])
                        se_boot = float(np.mean([b[1] for b in boot]))
                        ic_boot = float(np.mean([b[2] for b in boot]))
                        step_cell = {
                            "tareas_divergentes_por_corrida": div, "corridas_con_divergencia": int(sum(d > 0 for d in div)),
                            "media": {"diverge": diverges, "por_corrida": [float(x) for x in means],
                                      "se_por_corrida": [float(p["se"][step]) for p in per_run],
                                      "ic95_por_corrida": [float(p["ic95"][step]) for p in per_run],
                                      **({k2: None for k2 in spread} | {"n": spread["n"]} if diverges else spread),
                                      "se_tareas": None if diverges else se, "ic95_tareas": None if diverges else ic,
                                      **({"sigma_sobre_se": None, "sigma_sobre_ic95": None, "rango_sobre_2ic95": None}
                                         if diverges else ratios(spread, se, ic))},
                            "mediana": {"por_corrida": [b[0] for b in boot], "se_boot_por_corrida": [b[1] for b in boot],
                                        "ic95_boot_por_corrida": [b[2] for b in boot], **med_spread,
                                        "se_boot": se_boot, "ic95_boot": ic_boot, **ratios(med_spread, se_boot, ic_boot)},
                        }
                        cell["pasos"][str(step)] = step_cell
                        mc, dc = step_cell["media"], step_cell["mediana"]
                        base = [CODE_LABEL[code], protocol, spec, k, step, spread["n"]]
                        if diverges:
                            text = f"diverge ({step_cell['corridas_con_divergencia']}/{len(mats)} corridas)"
                            mean_rows.append(base + [text, "", "", "", "", "", ""])
                        else:
                            mean_rows.append(base + [fmt(mc["media"]), fmt(mc["sigma"]),
                                                     f"{fmt(mc['min'])}–{fmt(mc['max'])}", fmt(se), fmt(ic),
                                                     fmt(mc["sigma_sobre_se"], 2), fmt(mc["sigma_sobre_ic95"], 2)])
                        median_rows.append(base + [fmt(dc["media"]), fmt(dc["sigma"]), f"{fmt(dc['min'])}–{fmt(dc['max'])}",
                                                   fmt(se_boot), fmt(ic_boot), fmt(dc["sigma_sobre_se"], 2),
                                                   fmt(dc["sigma_sobre_ic95"], 2)])
                    summary.setdefault(code, {}).setdefault(protocol, {}).setdefault(spec, {})[str(k)] = cell
    return mean_rows, median_rows, summary


def divergence_overlap(data):
    """Overlap of the tasks that diverge (> 100) or behave badly (> 10) in S1-MAML, K = 5, oficial, steps 1-10."""
    runs = [(f"PyT {r['id']}", r) for r in data["pytorch"].get("S1-MAML", []) if 5 in r["errors"]["oficial"]]
    runs += [(f"TF1 {r['id']}", r) for r in data["tf1"].get("S1-MAML", []) if 5 in r["errors"]["oficial"]]
    if not runs:
        return None
    n = len(runs[0][1]["errors"]["oficial"][5])
    amplitude = next((r["amplitude"][5] for _, r in runs if 5 in r.get("amplitude", {})), None)
    phase = next((r["phase"][5] for _, r in runs if 5 in r.get("phase", {})), None)
    out = {"n_tareas": n, "corridas": [name for name, _ in runs], "umbrales": {}, "conteos_otros_k": {}}
    for label, threshold in (("mayor_100", DIVERGE_MSE), ("mayor_10", SECONDARY_MSE)):
        sets = {name: bad_task_set(r["errors"]["oficial"][5], threshold) for name, r in runs}
        pairs = []
        for (na, a), (nb, b) in combinations(sets.items(), 2):
            kind = "intra-PyTorch" if na[:3] == nb[:3] == "PyT" else "intra-TF1" if na[:3] == nb[:3] == "TF1" \
                else "entre códigos"
            pairs.append({"a": na, "b": nb, "tipo": kind, **overlap(a, b, n)})
        counts = Counter(t for s in sets.values() for t in s)
        repeated = sorted(t for t, c in counts.items() if c >= 2)
        union = set().union(*sets.values())
        out["umbrales"][label] = {
            "umbral": threshold, "tareas_por_corrida": {name: sorted(s) for name, s in sets.items()},
            "conteo_por_corrida": {name: len(s) for name, s in sets.items()}, "pares": pairs,
            "union": len(union), "tareas_en_2_o_mas_corridas": [
                {"tarea": t, "corridas": counts[t],
                 "amplitud": None if amplitude is None else float(amplitude[t]),
                 "fase": None if phase is None else float(phase[t])} for t in repeated],
            "amplitud_media_union": None if amplitude is None or not union else float(np.mean(amplitude[sorted(union)])),
            "amplitud_media_todas": None if amplitude is None else float(np.mean(amplitude))}
    for k in (10, 20):
        out["conteos_otros_k"][str(k)] = {
            label: {f"{'PyT' if code == 'pytorch' else 'TF1'} {r['id']}": len(bad_task_set(r["errors"]["oficial"][k], thr))
                    for code in ("pytorch", "tf1") for r in data[code].get("S1-MAML", []) if k in r["errors"]["oficial"]}
            for label, thr in (("mayor_100", DIVERGE_MSE), ("mayor_10", SECONDARY_MSE))}
    return out


def sinusoid_runs_figure(summary, code):
    """One point per run at steps 1, 5, 10 (K = 5, oficial): mean ± IC95 over tasks, and median ± IC95 bootstrap."""
    cells = summary.get(code, {}).get("oficial", {})
    specs = [s for s in SIN_SPECS if "5" in cells.get(s, {})]
    fig, axes = plt.subplots(2, len(FIG_SIN_STEPS), figsize=(4.6 * len(FIG_SIN_STEPS), 6.8), squeeze=False)
    for col, step in enumerate(FIG_SIN_STEPS):
        for row, kind in enumerate(("media", "mediana")):
            ax = axes[row][col]
            finite_vals = []
            for i, spec in enumerate(specs):
                k5 = cells[spec]["5"]
                cell = k5["pasos"].get(str(step))
                if cell is None:
                    continue
                part = cell[kind]
                values = part["por_corrida"]
                errs = part["ic95_por_corrida"] if kind == "media" else part["ic95_boot_por_corrida"]
                divs = cell["tareas_divergentes_por_corrida"]
                origins = k5.get("origenes", [spec] * len(values))
                span = 0.36 if len(values) > 5 else 0.25
                offsets = np.linspace(-span, span, len(values)) if len(values) > 1 else [0.0]
                for j, (v, e, d, orig) in enumerate(zip(values, errs, divs, origins)):
                    x = i + offsets[j]
                    extra = orig != spec
                    if kind == "media" and d:  # out of scale: a black-edged ▲ in the grey strip, with its count
                        y_tri = 0.96 if (len(values) <= 5 or j % 2 == 0) else 0.925
                        y_txt = y_tri - 0.032 if len(values) > 5 else 0.90
                        ax.plot(x, y_tri, marker="^", mfc="white" if extra else S1_STYLE[spec][1],
                                mec=S1_STYLE[spec][1] if extra else "k", mew=0.9,
                                transform=ax.get_xaxis_transform(), ms=6 if len(values) > 5 else 7, ls="none")
                        ax.text(x, y_txt, str(d), transform=ax.get_xaxis_transform(), ha="center", va="top",
                                fontsize=5 if len(values) > 5 else 6)
                        continue
                    if np.isfinite(v):
                        finite_vals += [v] + ([v + e] + ([v - e] if v - e > 0 else []) if np.isfinite(e) else [])
                        ax.errorbar(x, v, yerr=e if np.isfinite(e) else None, fmt=S1_STYLE[spec][2], ms=4,
                                    color=S1_STYLE[spec][1], mfc="white" if extra else None, capsize=2, lw=1)
                if kind == "media" and spec in TABLE2 and step in TABLE2_STEPS:
                    paper = TABLE2[spec][TABLE2_STEPS.index(step)]
                    ax.hlines(paper, i - 0.38, i + 0.38, color="k", ls="--", lw=1)
                    finite_vals.append(paper)
            ax.set_yscale("log")
            if kind == "media":
                if finite_vals:  # leave the top 15% of the axis for the out-of-scale strip
                    lo, hi = min(finite_vals) / 1.3, max(finite_vals) * 1.3
                    ax.set_ylim(lo, hi * (hi / lo) ** 0.2)
                ax.fill_between([0, 1], 0.85, 1.0, color="#eeeeee", zorder=0, lw=0, transform=ax.transAxes)
            ax.set_xticks(range(len(specs)), [S1_STYLE[s][0] for s in specs], fontsize=7)
            if row == 0:
                ax.set_title(f"paso {step}")
            if col == 0:
                ax.set_ylabel("MSE medio ± IC 95% entre tareas" if kind == "media"
                              else "MSE mediano ± IC 95% bootstrap")
    fig.suptitle(f"E6: un punto por corrida, K = 5, protocolo oficial ({CODE_LABEL[code]}). ▲ en la franja gris: la "
                 f"corrida tiene ese número de tareas con MSE > 100 o no finito (media fuera de escala); --: Tabla 2 "
                 f"(media); vacíos: E6-*", fontsize=9)
    fig.tight_layout()
    return fig


def overlap_figure(ov):
    names = ov["corridas"]
    scale = max(1.0, len(names) / 6.5)
    fig, axes = plt.subplots(1, 2, figsize=(13 * scale, 5.8 * scale), squeeze=False)
    cell_fs = 6 if len(names) <= 8 else 5
    tick_fs = 7 if len(names) <= 8 else 6
    for ax, (label, title) in zip(axes[0], (("mayor_100", "MSE > 100 o no finito (D4)"), ("mayor_10", "MSE > 10 o no finito"))):
        part = ov["umbrales"][label]
        mat = np.full((len(names), len(names)), np.nan)
        text = [["" for _ in names] for _ in names]
        for p in part["pares"]:
            i, j = names.index(p["a"]), names.index(p["b"])
            for a, b in ((i, j), (j, i)):
                mat[a, b] = np.nan if p["jaccard"] is None else p["jaccard"]
                text[a][b] = f"{'—' if p['jaccard'] is None else f'{p['jaccard']:.2f}'}\n{p['interseccion']}/{p['esperada']:.2f}"
        for i, name in enumerate(names):
            text[i][i] = f"|A|={part['conteo_por_corrida'][name]}"
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis")
        ax.grid(False)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, text[i][j], ha="center", va="center", fontsize=cell_fs,
                        color="white" if not np.isnan(mat[i, j]) and mat[i, j] < 0.6 else "black")
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=tick_fs)
        ax.set_yticks(range(len(names)), names, fontsize=tick_fs)
        ax.set_title(f"{title}: Jaccard; observado/esperado por azar", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("E6: tareas que se portan mal en S1-MAML (K = 5, protocolo oficial, pasos 1–10, 600 tareas)", fontsize=9)
    fig.tight_layout()
    return fig


def sinusoid_training_figure(data, code):
    specs = [s for s in SIN_SPECS if any(r["curva"] for r in data[code].get(s, []))]
    fig, axes = plt.subplots(1, len(specs), figsize=(4.2 * len(specs), 3.6), squeeze=False)
    for ax, spec in zip(axes[0], specs):
        for i, run in enumerate(r for r in data[code][spec] if r["curva"]):
            its, pre, post = np.array(run["curva"]).T
            color = SEED_COLORS[i % len(SEED_COLORS)]
            ax.plot(its, pre, color=color, lw=0.6, alpha=0.4)
            ax.plot(its, post, color=color, lw=1.0, label=f"{run['id']} ({run['origen']})" if run["origen"] != spec
                    else run["id"])
        ax.set_yscale("log")
        ax.set(title=S1_STYLE[spec][0], xlabel="iteración")
        ax.legend(fontsize=6)
    axes[0][0].set_ylabel("pérdida de entrenamiento")
    note = ("fina: antes de adaptar, gruesa: después de adaptar (en Preentrenado y Oráculo PyTorch ambas coinciden)"
            if code == "pytorch" else "fina: antes de adaptar, gruesa: después de adaptar")
    fig.suptitle(f"E6: curvas de entrenamiento por corrida ({CODE_LABEL[code]}); {note}", fontsize=9)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------------- Nav2D


def model_std(folder):
    path = Path(folder) / "model.pt"
    if not path.exists():
        return {}
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return {key: ckpt[key]["log_std"].exp().tolist() for key in ("best", "last")
            if ckpt.get(key) is not None and "log_std" in ckpt[key]}


def model_finite(folder):
    path = Path(folder) / "model.pt"
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return all(torch.isfinite(v).all().item() for key in ("best", "last") if ckpt.get(key) is not None
               for v in ckpt[key].values())


def load_nav2d(smoke):
    """{spec: [run]} from load_runs (nav2d_report), with std, rejections, device; E6-N2-* added to their pair."""
    prefix = Path("results") / ("smoke" if smoke else "")
    out = {}
    sources = [(spec, spec, prefix / root) for spec, root in NAV_SPECS]
    sources += [(pair, e6, e6_folder(smoke)) for e6, pair in E6_PAIRS.items() if pair not in SIN_SPECS]
    for spec, origin, root in sources:
        for run in load_runs(root, [origin]).get(origin, []):
            folder = root / origin / f"seed{run['seed']}"
            run["origen"], run["carpeta"] = origin, str(folder)
            run["std"] = model_std(folder)
            history = run["metrics"].get("history", [])
            run["trpo"] = trpo_rejections(history) if history and "rejected" in history[0] else None
            run["device"] = (read_json(folder / "env.json") or {}).get("device")
            out.setdefault(spec, []).append(run)
    for spec in out:
        out[spec].sort(key=lambda r: r["seed"])
    return out


def _variants(spec, run):
    """(name, scale, model, per_goal (steps, goals)) summarized for one run."""
    reward = run["config"]["env"]["reward"]
    out = [("principal", "-dist²" if reward == "dist2" else "-dist", run["label"], run["per_goal"])]
    if spec.startswith("N1-"):
        out.append(("otra escala", "-dist", run["label"], run["per_goal_other"]))
    if spec in ALT_SPECS and "per_goal_alt" in run:
        out.append(("modelo alternativo", "-dist", {"best": "last", "last": "best"}[run["label"]], run["per_goal_alt"]))
    return out


def evaluated_iteration(run, model=None):
    """0-based iteration of `model` ('best' or 'last'), matching metrics['history']; None for 'random'."""
    model = run["label"] if model is None else model
    if model == "best":
        return run["metrics"].get("best_iteration")
    if model == "last":
        history = run["metrics"].get("history") or []
        if history:
            return int(history[-1]["iteration"])
        iters = (run["config"].get("training") or {}).get("iterations")
        return None if iters is None else int(iters) - 1
    return None


def nav2d_summary(nav):
    rows, seed_rows, summary = [], [], {}
    for spec, runs in nav.items():
        entry = summary[spec] = {"semillas": [r["seed"] for r in runs], "origen": [r["origen"] for r in runs],
                                 "variantes": {}, "por_semilla": []}
        for run in runs:
            std = run["std"].get(run["label"]) if run["label"] in ("best", "last") else None
            rec = {"semilla": run["seed"], "origen": run["origen"], "modelo": run["label"], "device": run["device"],
                   "media_por_paso": run["per_goal"].mean(1).tolist(), "ic95": ci95(run["per_goal"]).tolist()}
            if spec.startswith("N1-"):
                rec["media_por_paso_otra_escala"] = run["per_goal_other"].mean(1).tolist()
            if "per_goal_alt" in run:
                rec["media_por_paso_modelo_alternativo"] = run["per_goal_alt"].mean(1).tolist()
            if run["label"] != "random":
                rec["mejor_iteracion"] = run["metrics"].get("best_iteration")
                rec["iteracion_evaluada"] = evaluated_iteration(run)
                rec["iteracion_last"] = evaluated_iteration(run, "last")
                rec["std_best"], rec["std_last"] = run["std"].get("best"), run["std"].get("last")
                rec["std_medio_evaluado"] = None if std is None else float(np.mean(std))
                rec["std_medio_best"] = None if rec["std_best"] is None else float(np.mean(rec["std_best"]))
                rec["std_medio_last"] = None if rec["std_last"] is None else float(np.mean(rec["std_last"]))
            if spec in TRPO_SPECS and run["trpo"] is not None:
                rec["rechazos_trpo"] = run["trpo"]
            entry["por_semilla"].append(rec)
            seed_rows.append([spec, run["seed"], run["origen"], run["label"],
                              " / ".join(f"{m:.2f} ± {c:.2f}" for m, c in zip(rec["media_por_paso"], rec["ic95"])),
                              fmt(rec.get("mejor_iteracion")), fmt(rec.get("iteracion_evaluada")),
                              fmt(rec.get("std_medio_best")), fmt(rec.get("std_medio_last")),
                              "" if "rechazos_trpo" not in rec else
                              f"{rec['rechazos_trpo']['total']} ({rec['rechazos_trpo']['nan']} NaN, "
                              f"{rec['rechazos_trpo']['loss_no_mejora']} no mejora, {rec['rechazos_trpo']['kl_mayor']} KL)"])
        names = [v[0] for v in _variants(spec, runs[0])]
        for vi, name in enumerate(names):
            per_run = [(r, _variants(spec, r)[vi]) for r in runs if len(_variants(spec, r)) > vi]
            scale, model = per_run[0][1][1], per_run[0][1][2]
            steps = per_run[0][1][3].shape[0]
            vcell = entry["variantes"][name] = {"escala": scale, "modelo": model, "pasos": {}}
            # Half-width of the 68% bootstrap band over goals (seaborn tsplot default, as Fig. 4), per run and step.
            halves = [(lambda lo_hi: (lo_hi[1] - lo_hi[0]) / 2)(bootstrap_band(pg.T)) for _, (_, _, _, pg) in per_run]
            std_key = {"best": "std_medio_best", "last": "std_medio_last"}.get(model)
            it_key = {"best": "mejor_iteracion", "last": "iteracion_last"}.get(model)
            stds = [rec.get(std_key) for rec in entry["por_semilla"]] if std_key else []
            its = [rec.get(it_key) for rec in entry["por_semilla"]] if it_key else []
            rej = [rec["rechazos_trpo"]["total"] for rec in entry["por_semilla"] if "rechazos_trpo" in rec]
            for step in range(steps):
                means = [pg[step].mean() for _, (_, _, _, pg) in per_run]
                ic = float(np.mean([ci95(pg)[step] for _, (_, _, _, pg) in per_run]))
                se = ic / 1.96
                band = float(np.mean([h[step] for h in halves]))
                spread = between_runs(means)
                vcell["pasos"][str(step)] = {**spread, "por_semilla": [float(m) for m in means], "se_metas": se,
                                             "ic95_metas": ic, "semiancho_banda68": band, **ratios(spread, se, ic)}
                c = vcell["pasos"][str(step)]
                rows.append([spec, f"{name} ({scale}, {model})", step, spread["n"], fmt(c["media"], 2), fmt(c["sigma"], 2),
                             f"{fmt(c['min'], 2)}–{fmt(c['max'], 2)}", fmt(se, 2), fmt(ic, 2), fmt(band, 2),
                             fmt(c["sigma_sobre_se"], 2), fmt(c["sigma_sobre_ic95"], 2),
                             "/".join(fmt(s, 2) for s in stds) if any(s is not None for s in stds) else "",
                             "/".join(fmt(i) for i in its) if any(i is not None for i in its) else "",
                             "/".join(map(str, rej))])
    return rows, seed_rows, summary


def _pooled_stats(items):
    ok_std = [s for _, _, s in items if s["std_medio"] is not None]
    ok_it = [s for _, _, s in items if s["iteracion_evaluada"] is not None]
    return {
        "n_modelos_distintos": len(items),
        "paper_en_ic_semilla": float(np.mean([s["paper_en_ic_semilla"] for _, _, s in items])) if items else None,
        "en_ic_pkl_publicado": float(np.mean([s["en_ic_pkl_publicado"] for _, _, s in items])) if items else None,
        "spearman_std_paso3": spearman([s["std_medio"] for s in ok_std], [s["paso3"] for s in ok_std]),
        "spearman_iteracion_evaluada_paso3": spearman([s["iteracion_evaluada"] for s in ok_it],
                                                      [s["paso3"] for s in ok_it]),
    }


def regime(nav, published):
    """H4: fraction of seeds in the regime of Table 4 and Spearman of std / evaluated iteration against step 3."""
    paper = TABLE4["MAML"][3]
    pkl = published[3]
    pkl_mean = float(pkl.mean())
    pkl_ic = float(1.96 * pkl.std(ddof=1) / np.sqrt(len(pkl)))
    out = {"tabla4_paso3": paper, "pkl_paso3": {"media": pkl_mean, "ic95": pkl_ic,
                                                "intervalo": [pkl_mean - pkl_ic, pkl_mean + pkl_ic]}, "specs": {}}
    pooled = []
    for spec in REGIME_SPECS:
        runs = nav.get(spec, [])
        if not runs or runs[0]["per_goal"].shape[0] <= 3:
            continue
        seeds = []
        for r in runs:
            mean, half = float(r["per_goal"][3].mean()), float(ci95(r["per_goal"])[3])
            std = r["std"].get(r["label"])
            seeds.append({"semilla": r["seed"], "origen": r["origen"], "modelo": r["label"], "paso3": mean,
                          "ic95": half, "paper_en_ic_semilla": bool(abs(paper - mean) <= half),
                          "en_ic_pkl_publicado": bool(pkl_mean - pkl_ic <= mean <= pkl_mean + pkl_ic),
                          "std_medio": None if std is None else float(np.mean(std)),
                          "mejor_iteracion": r["metrics"].get("best_iteration"),
                          "iteracion_evaluada": evaluated_iteration(r)})
            pooled.append((spec, r, seeds[-1]))
        std_ok = [s for s in seeds if s["std_medio"] is not None]
        it_ok = [s for s in seeds if s["iteracion_evaluada"] is not None]
        out["specs"][spec] = {
            "n": len(seeds), "semillas": seeds,
            "paper_en_ic_conteo": int(sum(s["paper_en_ic_semilla"] for s in seeds)),
            "paper_en_ic_semilla": float(np.mean([s["paper_en_ic_semilla"] for s in seeds])),
            "en_ic_pkl_conteo": int(sum(s["en_ic_pkl_publicado"] for s in seeds)),
            "en_ic_pkl_publicado": float(np.mean([s["en_ic_pkl_publicado"] for s in seeds])),
            "spearman_std_paso3": spearman([s["std_medio"] for s in std_ok], [s["paso3"] for s in std_ok]),
            "spearman_iteracion_evaluada_paso3": spearman([s["iteracion_evaluada"] for s in it_ok],
                                                          [s["paso3"] for s in it_ok])}
    # Pooled over specs, counting each distinct model once: a seed whose best model falls inside the first 100
    # iterations is the same model in the 500- and the 100-iteration spec (e.g. N2-MAML / E9-N2-100IT seed 2).
    unique, duplicates = [], []
    for spec, r, s in pooled:
        twin = next((u for u in unique if u[1]["seed"] == r["seed"] and u[1]["per_goal"].shape == r["per_goal"].shape
                     and np.array_equal(u[1]["per_goal"], r["per_goal"])), None)
        if twin is None:
            unique.append((spec, r, s))
        else:
            duplicates.append({"spec": spec, "semilla": r["seed"], "igual_a": twin[0]})
    out["conjunto"] = {"duplicados": duplicates, **_pooled_stats(unique)}
    out["conjunto_solo_best"] = _pooled_stats([u for u in unique if u[2]["modelo"] == "best"])
    if {"N2-MAML", "E9-N2-100IT"} <= out["specs"].keys():
        m500, m100 = out["specs"]["N2-MAML"], out["specs"]["E9-N2-100IT"]
        fisher = lambda key: float(fisher_exact([[m100[key], m100["n"] - m100[key]],
                                                 [m500[key], m500["n"] - m500[key]]])[1])
        out["fisher_100it_vs_500it"] = {"paper_en_ic_semilla_p": fisher("paper_en_ic_conteo"),
                                        "en_ic_pkl_publicado_p": fisher("en_ic_pkl_conteo")}
    return out


def nav2d_seeds_figure(nav, published):
    specs = [s for s in FIG_NAV_SPECS if s in nav]
    steps = 4
    fig, axes = plt.subplots(1, steps, figsize=(4.3 * steps, 4.4), squeeze=False, sharey=False)
    pkl = published
    for step, ax in enumerate(axes[0]):
        for i, spec in enumerate(specs):
            runs = nav[spec]
            offsets = np.linspace(-0.3, 0.3, len(runs)) if len(runs) > 1 else [0.0]
            for j, r in enumerate(runs):
                s = min(step, r["per_goal"].shape[0] - 1)  # the oracle has step 0 only (repeated as in Fig. 4)
                marker = "o" if r["origen"] == spec else "s"
                ax.errorbar(i + offsets[j], r["per_goal"][s].mean(), yerr=ci95(r["per_goal"])[s], fmt=marker, ms=4,
                            color=NAV_COLORS[spec], capsize=2, lw=1, mfc="white" if r["origen"] != spec else None)
        mean, half = pkl[step].mean(), 1.96 * pkl[step].std(ddof=1) / np.sqrt(pkl.shape[1])
        ax.axhspan(mean - half, mean + half, color="#999999", alpha=0.25, lw=0,
                   label="icml_point_results_maml.pkl ± IC 95%")
        ax.axhline(TABLE4["MAML"][step], color="k", ls="--", lw=1, label="Tabla 4 (MAML)")
        ax.set_xticks(range(len(specs)), specs, rotation=40, ha="right", fontsize=7)
        ax.set_title(f"paso {step}")
        if step == 0:
            ax.set_ylabel("retorno medio (−dist) ± IC 95% sobre 40 metas")
            ax.legend(fontsize=6, loc="center left")
    fig.suptitle("E6: un punto por semilla en Nav2D (−dist). Círculos: semillas 0–2; cuadrados vacíos: semillas 3–9 "
                 "(E6-*). El oráculo repite su paso 0, como la Fig. 4", fontsize=9)
    fig.tight_layout()
    return fig


def nav2d_training_figure(nav):
    specs = [s for s, runs in nav.items() if any(r["metrics"].get("history") for r in runs)]
    cols = 4
    rows = int(np.ceil(len(specs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 3.3 * rows), squeeze=False)
    for ax, spec in zip(axes.flat, specs):
        for i, r in enumerate(nav[spec]):
            history = r["metrics"].get("history", [])
            if not history:
                continue
            its = [h["iteration"] for h in history]
            color = SEED_COLORS[i % len(SEED_COLORS)]
            ax.plot(its, [h["pre_return"] for h in history], color=color, lw=0.6, alpha=0.5)
            if "post_return" in history[0]:
                ax.plot(its, [h["post_return"] for h in history], color=color, lw=1.1, label=f"s{r['seed']}")
            else:
                ax.plot([], [], color=color, label=f"s{r['seed']}")
            best = r["metrics"].get("best_iteration")
            if best is not None:
                ax.axvline(best, color=color, lw=0.7, ls=":")
        ax.set_title(spec, fontsize=8)
        ax.set_xlabel("meta-iteración", fontsize=7)
        ax.legend(fontsize=6, ncol=2)
    for ax in list(axes.flat)[len(specs):]:
        ax.axis("off")
    axes[0][0].set_ylabel("retorno de entrenamiento")
    fig.suptitle("E6: meta-entrenamiento por semilla (fina: antes de adaptar; gruesa: después de 1 paso; "
                 "punteada: mejor iteración)", fontsize=9)
    fig.tight_layout()
    return fig


def std_figure(reg):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), squeeze=False)
    dup_keys = {(d["spec"], d["semilla"]) for d in reg["conjunto"]["duplicados"]}
    spec_labels = {
        "N2-MAML": "MAML (500 it.)",
        "E9-N2-100IT": "MAML (100 it.)",
        "E9-N2-COD": "MAML (valores del código)",
        "E1-N2-FOMAML": "FOMAML (500 it.)",
        "E1-N2-FOMAML-100IT": "FOMAML (100 it.)",
    }
    for ax, (key, label) in zip(axes[0], (("std_medio", "std medio del modelo evaluado (exp(log_std))"),
                                          ("iteracion_evaluada", "iteración del modelo evaluado (best o last)"))):
        xs = []
        for spec, part in reg["specs"].items():
            labeled = False
            legend_name = spec_labels.get(spec, spec)
            for s in part["semillas"]:
                if s[key] is None:
                    continue
                xs.append(s[key])
                is_dup = (spec, s["semilla"]) in dup_keys
                marker = "o" if s["origen"] == spec else "s"
                if is_dup:  # same model as an earlier spec: larger hollow ring so the underlying dot stays visible
                    ax.scatter(s[key], s["paso3"], edgecolors=NAV_COLORS[spec], facecolors="none", marker=marker,
                               s=82, linewidths=1.7, zorder=4, label=legend_name if not labeled else None)
                else:
                    ax.scatter(s[key], s["paso3"], edgecolors=NAV_COLORS[spec], marker=marker,
                               facecolors="white" if s["origen"] != spec else NAV_COLORS[spec], s=30, zorder=3,
                               label=legend_name if not labeled else None)
                labeled = True
        low, high = reg["pkl_paso3"]["intervalo"]
        ax.axhspan(low, high, color="#999999", alpha=0.25, lw=0, label="pkl publicado ± IC 95%")
        ax.axhline(reg["tabla4_paso3"], color="k", ls="--", lw=1, label="Tabla 4, paso 3")
        ax.set(xlabel=label, ylabel="retorno medio en el paso 3 (−dist)")
        if key == "iteracion_evaluada" and xs:
            ax.set_xscale("symlog", linthresh=10)
            lo_x, hi_x = min(xs), max(xs)
            ticks = [t for t in (0, 1, 2, 5, 10, 20, 50, 100, 200, 500) if lo_x * 0.7 <= t <= hi_x * 1.25]
            if len(ticks) >= 2:
                ax.set_xticks(ticks, [str(t) for t in ticks])
    axes[0][0].legend(fontsize=6)
    fig.suptitle("Desviación estándar e iteración del modelo evaluado frente al paso 3 (cuadrados vacíos: semillas extra; círculos: modelo compartido)", fontsize=9)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------- controls


def _close(a, b, rtol=1e-5, atol=1e-6):
    """Compare value lists where JSON stores non-finite floats as null."""
    x = np.array([np.nan if v is None else v for v in np.ravel(a)], dtype=float)
    y = np.array([np.nan if v is None else v for v in np.ravel(b)], dtype=float)
    if x.shape != y.shape:
        return False
    same_bad = ~np.isfinite(x) == ~np.isfinite(y)
    fin = np.isfinite(x) & np.isfinite(y)
    return bool(same_bad.all() and np.allclose(x[fin], y[fin], rtol=rtol, atol=atol))


def control_parity(sin_data, nav, smoke):
    """Control 1: recomputed means, IC95 and medians equal the replica summaries (when they exist on disk)."""
    checks, missing = [], []
    s1_path = Path("figures") / "01_sinusoides" / ("smoke" if smoke else "") / "s1_resumen.json"
    s1 = read_json(s1_path)
    if s1 is None:
        missing.append(str(s1_path))
    else:
        for protocol in ("oficial", "grilla"):
            for spec in SIN_SPECS:
                runs = {r["id"]: r for r in sin_data["pytorch"].get(spec, []) if r["origen"] == spec}
                for k in KS:
                    theirs = s1["protocolos"].get(protocol, {}).get(spec, {}).get("mse", {}).get(str(k))
                    if not theirs:
                        continue
                    seeds = s1["protocolos"][protocol][spec]["seeds"]
                    for idx, (seed, part) in enumerate(zip(seeds, theirs["per_seed"])):
                        run = runs.get(f"s{seed}")
                        if run is None or k not in run["errors"][protocol]:
                            continue
                        mat = run["errors"][protocol][k]
                        ours = task_interval(mat, protocol)
                        name = f"{protocol} {spec} K={k} s{seed}"
                        ic = part["ci95"] if "ci95" in part else [None if h is None or m is None else h - m
                                                                    for h, m in zip(part["ci95_high"], part["mean"])]
                        med = part["median"] if "median" in part else theirs["stability_by_seed"][idx]["median"]
                        checks += [{"fuente": "s1_resumen.json", "celda": f"{name} media", "ok": _close(part["mean"], ours["media"])},
                                   {"fuente": "s1_resumen.json", "celda": f"{name} ic95", "ok": _close(ic, ours["ic95"])},
                                   {"fuente": "s1_resumen.json", "celda": f"{name} mediana",
                                    "ok": _close(med, median_with_diverged(mat, axis=0))}]
        for spec in SIN_SPECS:
            for k in KS:
                theirs = (s1.get("codigo_oficial") or {}).get(f"{spec} K={k}")
                mats = [r["errors"]["oficial"][k] for r in sin_data["tf1"].get(spec, []) if k in r["errors"]["oficial"]]
                if theirs and mats:
                    with np.errstate(invalid="ignore", over="ignore"):
                        ours = np.mean(mats, axis=0, dtype=np.float64).mean(0)
                    checks.append({"fuente": "s1_resumen.json", "celda": f"tf1 {spec} K={k} media de corridas",
                                   "ok": _close(theirs["codigo_oficial"], ours)})
    base = Path("figures") / ("smoke" if smoke else "")
    e1 = read_json(base / "03_experimentos" / "E1" / "e1_resumen.json")
    if e1 is None:
        missing.append(str(base / "03_experimentos" / "E1" / "e1_resumen.json"))
    else:
        for code in ("pytorch", "tf1"):
            for protocol, ks in (e1.get("sinusoides", {}).get(code) or {}).items():
                for k, cell in ks.items():
                    for spec in ("S1-MAML", "S1-FOMAML"):
                        runs = {r["id"]: r for r in sin_data[code].get(spec, []) if r["origen"] == spec}
                        for rec in cell.get(spec, {}).get("corridas", []):
                            rid = ("s" + rec["corrida"].removeprefix("seed")) if code == "pytorch" \
                                else ("c" + rec["corrida"].removeprefix("corrida"))
                            run = runs.get(rid)
                            if run is None or int(k) not in run["errors"].get(protocol, {}):
                                continue
                            mat = run["errors"][protocol][int(k)]
                            ours = task_interval(mat, protocol)
                            name = f"{code} {protocol} {spec} K={k} {rid}"
                            checks += [{"fuente": "e1_resumen.json", "celda": f"{name} media", "ok": _close(rec["media"], ours["media"])},
                                       {"fuente": "e1_resumen.json", "celda": f"{name} ic95", "ok": _close(rec["ic95"], ours["ic95"])},
                                       {"fuente": "e1_resumen.json", "celda": f"{name} mediana",
                                        "ok": _close(rec["mediana"], median_with_diverged(mat, axis=0))}]
        for panel in (e1.get("nav2d") or {}).values():
            for role in ("MAML", "FOMAML"):
                for rec in panel.get(role, []):
                    run = next((r for r in nav.get(rec["spec"], []) if r["seed"] == rec["semilla"]
                                and r["origen"] == rec["spec"]), None)
                    if run is None:
                        continue
                    name = f"{rec['spec']} s{rec['semilla']}"
                    checks += [{"fuente": "e1_resumen.json", "celda": f"{name} media", "ok": _close(rec["media"], run["per_goal"].mean(1))},
                               {"fuente": "e1_resumen.json", "celda": f"{name} ic95", "ok": _close(rec["ic95"], ci95(run["per_goal"]))},
                               {"fuente": "e1_resumen.json", "celda": f"{name} otra escala",
                                "ok": _close(rec["media_otra_escala"], run["per_goal_other"].mean(1))}]
    for name, path in (("n1_resumen.json", base / "02_nav2d" / "n1_resumen.json"),
                       ("e9_resumen.json", base / "03_experimentos" / "E9" / "e9_resumen.json")):
        ref = read_json(path)
        if ref is None:
            missing.append(str(path))
            continue
        for spec, recs in ref["corridas"].items():
            for rec in recs:
                run = next((r for r in nav.get(spec, []) if r["seed"] == rec["semilla"] and r["origen"] == spec), None)
                if run is None:
                    continue
                cell = f"{spec} s{rec['semilla']}"
                checks += [{"fuente": name, "celda": f"{cell} media", "ok": _close(rec["media_por_paso"], run["per_goal"].mean(1))},
                           {"fuente": name, "celda": f"{cell} ic95", "ok": _close(rec["ic95"], ci95(run["per_goal"]))}]
                if "media_por_paso_otra_recompensa" in rec:
                    checks.append({"fuente": name, "celda": f"{cell} otra escala",
                                   "ok": _close(rec["media_por_paso_otra_recompensa"], run["per_goal_other"].mean(1))})
                for key in ("media_por_paso_modelo_alternativo", "media_por_paso_alternativo"):
                    if rec.get(key) is not None and "per_goal_alt" in run:
                        checks.append({"fuente": name, "celda": f"{cell} modelo alternativo",
                                       "ok": _close(rec[key], run["per_goal_alt"].mean(1))})
    bad = [c for c in checks if not c["ok"]]
    for path in missing:
        print(f"Control 1: no existe {path} (se omite)", flush=True)
    print(f"Control 1: {len(checks)} comprobaciones contra los resúmenes de la réplica, "
          f"{'todas iguales' if not bad else f'{len(bad)} DIFIEREN: {bad[:10]}'}", flush=True)
    return {"comprobaciones": len(checks), "fallidas": bad, "resumenes_ausentes": missing, "ok": not bad}


SMOKE_KEYS = {"training.iterations", "training.tasks", "training.trajectories", "training.transitions",
              "training.gate_window", "evaluation.goals", "evaluation.trajectories", "evaluation.tasks"}
RUN_KEYS = {"spec", "seeds", "seed", "smoke", "validation_seed"}  # validation_seed: added by run_sinusoid.py


def _flat(d, prefix=""):
    out = {}
    for key, value in d.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def config_differences(run_config, pair_config, smoke):
    """Keys of the E6 run config.yaml that differ from configs/<pair>.yaml, ignoring spec / seeds / seed (and the
    smoke budget cuts in --smoke). Values are compared as JSON (keys of YAML maps may be int or str)."""
    a = _flat(json.loads(json.dumps(run_config)))
    b = _flat(json.loads(json.dumps(pair_config)))
    ignored = RUN_KEYS | (SMOKE_KEYS if smoke else set())
    return sorted(k for k in set(a) | set(b) if k not in ignored and a.get(k) != b.get(k))


def control_e6_runs(sin_data, nav, smoke):
    """Control 2: integrity of the optional E6-* runs (configs, smoke flag, device, finite weights and returns)."""
    out = []
    pairs = [(e6, pair, [r for r in sin_data["pytorch"].get(pair, []) if r["origen"] == e6],
              [r for r in sin_data["pytorch"].get(pair, []) if r["origen"] == pair]) for e6, pair in E6_PAIRS.items()
             if pair in SIN_SPECS]
    pairs += [(e6, pair, [r for r in nav.get(pair, []) if r["origen"] == e6],
               [r for r in nav.get(pair, []) if r["origen"] == pair]) for e6, pair in E6_PAIRS.items()
              if pair not in SIN_SPECS]
    for e6, pair, extra, original in pairs:
        devices = {r["device"] for r in original}
        for r in extra:
            folder = Path(r["carpeta"])
            config = read_yaml(folder / "config.yaml") or {}
            diffs = config_differences(config, load_config(pair), smoke)
            check = {"spec": e6, "par": pair, "corrida": folder.name, "diferencias_config": diffs,
                     "spec_ok": config.get("spec") == e6, "smoke": config.get("smoke")}
            ok = not diffs and check["spec_ok"]
            if not smoke:
                check["smoke_falso"] = config.get("smoke") is False
                check["device"], check["device_semillas_0_2"] = r["device"], sorted(d for d in devices if d)
                check["mismo_device"] = bool(devices) and devices == {r["device"]}
                ok = ok and check["smoke_falso"] and check["mismo_device"]
                if pair not in SIN_SPECS:
                    check["pesos_finitos"] = model_finite(folder)
                    with np.load(folder / "returns.npz") as arrays:
                        check["retornos_finitos"] = bool(all(np.isfinite(arrays[k]).all() for k in arrays.files
                                                             if k.startswith("returns")))
                    ok = ok and check["pesos_finitos"] is not False and check["retornos_finitos"]
            check["ok"] = bool(ok)
            out.append(check)
    bad = [c for c in out if not c["ok"]]
    print(f"Control 2: {len(out)} corridas E6-* revisadas"
          + (", todas coinciden con su spec par" if not bad else f", {len(bad)} CON PROBLEMAS: {bad}"), flush=True)
    return {"corridas": out, "ok": not bad}


def control_tf1_logs(sin_data, smoke):
    """Control 3: every train.log of the authors' code gives 69 finite points 1000..69000 (only in a real run)."""
    out = []
    for spec, runs in sin_data["tf1"].items():
        for r in runs:
            its = [p["iteration"] for p in r["log_puntos"]]
            finite = all(np.isfinite([p["pre"], p["post"]]).all() for p in r["log_puntos"])
            ok = its == list(range(1000, 1000 * TF1_POINTS + 1, 1000)) and finite
            out.append({"spec": spec, "corrida": r["id"], "puntos": len(its), "finitos": finite,
                        "pretrain": any(p["pretrain"] for p in r["log_puntos"]), "ok": ok})
    expected = 12
    bad = [c for c in out if not c["ok"]]
    if smoke:
        print(f"Control 3: {len(out)} train.log de TF1 en smoke (no se exige el tamaño completo)", flush=True)
        return {"logs": out, "ok": True, "omitido_en_smoke": True}
    ok = not bad and len(out) == expected
    print(f"Control 3: {len(out)}/{expected} train.log de TF1"
          + (f", todos con {TF1_POINTS} puntos finitos" if ok else f", PROBLEMAS: {bad}"), flush=True)
    return {"logs": out, "ok": ok}


# ----------------------------------------------------------------------------------------- hypotheses


def _overlap_stats(part):
    pairs = [p for p in part["pares"] if p["jaccard"] is not None]
    nonempty = [p for p in part["pares"] if p["tam_a"] > 0 and p["tam_b"] > 0]
    obs = int(sum(p["interseccion"] for p in part["pares"]))
    exp = float(sum(p["esperada"] for p in part["pares"]))
    rep = part["tareas_en_2_o_mas_corridas"]
    return {
        "jaccard_medio": float(np.mean([p["jaccard"] for p in pairs])) if pairs else None,
        "jaccard_medio_pares_no_vacios": float(np.mean([p["jaccard"] for p in nonempty])) if nonempty else None,
        "n_pares_no_vacios": len(nonempty),
        "jaccard_max": float(np.max([p["jaccard"] for p in pairs])) if pairs else None,
        "interseccion_observada_total": obs,
        "interseccion_esperada_total": exp,
        "razon_observada_sobre_esperada": float(obs / exp) if exp > 0 else None,
        "union": part["union"],
        "tareas_en_2_o_mas_corridas": len(rep),
        "amplitud_media_repetidas": float(np.mean([t["amplitud"] for t in rep])) if rep else None,
        "amplitud_media_union": part["amplitud_media_union"],
    }


def hypotheses(sin_summary, nav_summary, ov, reg):
    """Numbers of H1-H4 (written before the analysis; reported whether they hold or not).

    H1 and H2 have a non-arbitrary scale threshold from the paper's own variance (sigma/SE = 1).
    H3 and H4 are reported descriptively against their natural references (independence E[|A ∩ B|] = |A||B|/N,
    A ~ U[0.1, 5.0], Table 4 / published pkl and 100 vs 500 it.), without invented binary cutoffs.
    """
    out = {}
    h1 = {"sinusoides_mediana": {}, "nav2d": {}}
    for code in ("pytorch", "tf1"):
        cell = sin_summary.get(code, {}).get("oficial", {}).get("S1-MAML", {}).get("5")
        if cell:
            h1["sinusoides_mediana"][code] = {
                step: {"n": cell["pasos"][step]["mediana"]["n"],
                       "sigma_sobre_se": cell["pasos"][step]["mediana"]["sigma_sobre_se"],
                       "sigma_sobre_ic95": cell["pasos"][step]["mediana"]["sigma_sobre_ic95"]}
                for step in ("5", "10") if step in cell["pasos"]}
    variant = (nav_summary.get("N2-MAML") or {}).get("variantes", {}).get("principal")
    if variant:
        h1["nav2d"]["N2-MAML"] = {step: {"n": variant["pasos"][step]["n"],
                                         "sigma_sobre_se": variant["pasos"][step]["sigma_sobre_se"],
                                         "sigma_sobre_ic95": variant["pasos"][step]["sigma_sobre_ic95"]}
                                  for step in ("2", "3") if step in variant["pasos"]}
    values = [v["sigma_sobre_se"] for c in h1["sinusoides_mediana"].values() for v in c.values()] + \
             [v["sigma_sobre_se"] for v in h1["nav2d"].get("N2-MAML", {}).values()]
    nav_ic = [v["sigma_sobre_ic95"] for v in h1["nav2d"].get("N2-MAML", {}).values()]
    h1["criterio"] = "σ/SE > 1 en todos (mediana: sinusoides pasos 5 y 10; N2-MAML pasos 2 y 3) y σ/IC95 > 1 en N2-MAML"
    h1["se_cumple"] = None if not values or any(v is None for v in values + nav_ic) else \
        bool(all(v > 1 for v in values) and all(v > 1 for v in nav_ic))
    out["H1"] = h1
    h2 = {}
    for code in ("pytorch", "tf1"):
        cell = sin_summary.get(code, {}).get("oficial", {}).get("S1-PRE", {}).get("5")
        if cell:
            h2[code] = {step: {"n": cell["pasos"][step]["media"]["n"],
                               "sigma_sobre_se": cell["pasos"][step]["media"]["sigma_sobre_se"],
                               "diverge": cell["pasos"][step]["media"]["diverge"]}
                        for step in ("1", "5", "10") if step in cell["pasos"]}
    vals = [v["sigma_sobre_se"] for c in h2.values() for v in c.values()]
    h2["criterio"] = "σ/SE < 1 en S1-PRE (media, K = 5, oficial, pasos 1, 5 y 10)"
    h2["se_cumple"] = None if not vals or any(v is None for v in vals) else bool(all(v < 1 for v in vals))
    out["H2"] = h2
    if ov:
        out["H3"] = {
            "evaluacion": "descriptiva sin umbral binario (D8; referencias: independencia E[|A ∩ B|] = |A||B|/N y A ~ U[0.1, 5.0])",
            "amplitud_media_teorica": 2.55,
            "amplitud_media_todas": ov["umbrales"]["mayor_100"]["amplitud_media_todas"],
            "mayor_100": _overlap_stats(ov["umbrales"]["mayor_100"]),
            "mayor_10": _overlap_stats(ov["umbrales"]["mayor_10"]),
        }
    if reg:
        h4 = {
            "evaluacion": "descriptiva sin umbral binario (D8; referencias: Tabla 4, icml_point_results_maml.pkl y 100 vs 500 it.)",
            **{spec: {"n": p["n"], "paper_en_ic_conteo": p["paper_en_ic_conteo"],
                      "paper_en_ic_semilla": p["paper_en_ic_semilla"],
                      "en_ic_pkl_conteo": p["en_ic_pkl_conteo"], "en_ic_pkl_publicado": p["en_ic_pkl_publicado"],
                      "spearman_std_paso3": p["spearman_std_paso3"],
                      "spearman_iteracion_evaluada_paso3": p["spearman_iteracion_evaluada_paso3"]}
               for spec, p in reg["specs"].items() if spec in ("N2-MAML", "E9-N2-100IT")},
            "conjunto": {k: reg["conjunto"][k] for k in ("n_modelos_distintos", "spearman_std_paso3",
                                                         "spearman_iteracion_evaluada_paso3")},
            "conjunto_solo_best": {k: reg["conjunto_solo_best"][k] for k in ("n_modelos_distintos", "spearman_std_paso3",
                                                                             "spearman_iteracion_evaluada_paso3")},
        }
        if "fisher_100it_vs_500it" in reg:
            h4["fisher_100it_vs_500it"] = reg["fisher_100it_vs_500it"]
        out["H4"] = h4
    return out


# ----------------------------------------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = Path("figures") / ("smoke" if args.smoke else "") / "03_experimentos" / "E6"
    out.mkdir(parents=True, exist_ok=True)
    with log_to_file(out / "eval.log"):
        resumen = {"smoke": args.smoke, "E6_BOOT_SEED": E6_BOOT_SEED, "n_boot": N_BOOT, "umbral_diverge": DIVERGE_MSE,
                   "umbral_secundario": SECONDARY_MSE}

        sin = load_sinusoids(args.smoke)
        resumen["conjuntos_sinusoides"] = {code: {spec: [{"corrida": r["id"], "origen": r["origen"]} for r in runs]
                                                  for spec, runs in specs.items()} for code, specs in sin.items()}
        mean_rows, median_rows, sin_summary = sinusoid_summary(sin)
        head = ["código", "protocolo", "método", "K", "paso", "n corridas"]
        if mean_rows:
            write_table(out, "tab_e6_sinusoides", head + ["media", "σ entre corridas", "rango", "SE tareas",
                                                          "IC95 tareas", "σ/SE", "σ/IC95"], mean_rows)
            write_table(out, "tab_e6_sinusoides_mediana", head + ["mediana (media entre corridas)", "σ entre corridas",
                                                                  "rango", "SE boot", "IC95 boot", "σ/SE boot",
                                                                  "σ/IC95 boot"], median_rows)
            for code in sin_summary:
                cell = sin_summary[code].get("oficial", {}).get("S1-MAML", {}).get("5")
                if cell:
                    for step in ("1", "5", "10"):
                        m, d = cell["pasos"][step]["media"], cell["pasos"][step]["mediana"]
                        mean_txt = "diverge" if m["diverge"] else f"{m['media']:.3f} (sigma {fmt(m['sigma'])}, sigma/SE {fmt(m['sigma_sobre_se'], 2)})"
                        print(f"[sinusoides] {CODE_LABEL[code]:<27} S1-MAML K=5 paso {step:>2} (n={m['n']}): media "
                              f"{mean_txt} | mediana {d['media']:.3f} (sigma {fmt(d['sigma'])}, sigma/SE_boot "
                              f"{fmt(d['sigma_sobre_se'], 2)}, sigma/IC95_boot {fmt(d['sigma_sobre_ic95'], 2)})", flush=True)
                if sin_summary[code].get("oficial", {}).get("S1-MAML", {}).get("5"):
                    save_fig(sinusoid_runs_figure(sin_summary, code), out, f"fig_e6_sinusoides_por_corrida_{code}")
        resumen["sinusoides"] = sin_summary

        ov = divergence_overlap(sin)
        if ov:
            for label, part in ov["umbrales"].items():
                print(f"[solapamiento] {label}: tareas por corrida {part['conteo_por_corrida']} | unión {part['union']} | "
                      f"en >= 2 corridas {len(part['tareas_en_2_o_mas_corridas'])}", flush=True)
            write_table(out, "tab_e6_tareas_divergentes", ["umbral", "corrida A", "corrida B", "tipo", "|A|", "|B|",
                                                           "|A ∩ B|", "esperada por azar", "Jaccard"],
                        [[f"MSE > {part['umbral']:g}", p["a"], p["b"], p["tipo"], p["tam_a"], p["tam_b"],
                          p["interseccion"], fmt(p["esperada"], 2), fmt(p["jaccard"], 2)]
                         for part in ov["umbrales"].values() for p in part["pares"]])
            if len(ov["corridas"]) >= 2:
                save_fig(overlap_figure(ov), out, "fig_e6_tareas_divergentes_comparativa")
            counts = [[5, f"MSE > {part['umbral']:g}", name, c] for part in ov["umbrales"].values()
                      for name, c in part["conteo_por_corrida"].items()]
            counts += [[int(k), f"MSE > {DIVERGE_MSE if label == 'mayor_100' else SECONDARY_MSE:g}", name, c]
                       for k, by_label in ov["conteos_otros_k"].items() for label, runs in by_label.items()
                       for name, c in runs.items()]
            write_table(out, "tab_e6_tareas_divergentes_conteos", ["K", "umbral (pasos 1-10)", "corrida",
                                                                   "tareas"], counts)
        resumen["solapamiento"] = ov

        for code in ("pytorch", "tf1"):
            if any(r["curva"] for runs in sin[code].values() for r in runs):
                save_fig(sinusoid_training_figure(sin, code), out, f"fig_e6_entrenamiento_sinusoides_{code}")

        nav = load_nav2d(args.smoke)
        resumen["conjuntos_nav2d"] = {spec: [{"semilla": r["seed"], "origen": r["origen"]} for r in runs]
                                      for spec, runs in nav.items()}
        nav_rows, seed_rows, nav_summary = nav2d_summary(nav)
        published = read_published("maml")
        reg = regime(nav, published) if nav else None
        if nav_rows:
            write_table(out, "tab_e6_nav2d", ["spec", "variante", "paso", "n", "media", "σ entre semillas", "rango",
                                              "SE metas", "IC95 metas", "semiancho banda 68%", "σ/SE", "σ/IC95",
                                              "std por semilla", "it. evaluada", "rechazos TRPO"], nav_rows)
            write_table(out, "tab_e6_nav2d_semillas", ["spec", "semilla", "origen", "modelo", "media ± IC95 (pasos)",
                                                       "mejor it.", "it. evaluada", "std best", "std last",
                                                       "rechazos TRPO"], seed_rows)
            for spec in ("N2-MAML", "E9-N2-100IT", "E1-N2-FOMAML", "E1-N2-FOMAML-100IT", "N2-ORACLE"):
                part = (nav_summary.get(spec) or {}).get("variantes", {}).get("principal")
                if part:
                    last = str(min(3, len(part["pasos"]) - 1))
                    c = part["pasos"][last]
                    print(f"[nav2d] {spec:<19} paso {last} (n={c['n']}): por semilla "
                          + " / ".join(f"{v:.2f}" for v in c["por_semilla"])
                          + f" | sigma {fmt(c['sigma'], 2)} | IC95 metas {c['ic95_metas']:.2f} | sigma/SE {fmt(c['sigma_sobre_se'], 2)}"
                          f" | sigma/IC95 {fmt(c['sigma_sobre_ic95'], 2)}", flush=True)
            save_fig(nav2d_seeds_figure(nav, published), out, "fig_e6_nav2d_por_semilla_pytorch")
            save_fig(nav2d_training_figure(nav), out, "fig_e6_entrenamiento_nav2d_pytorch")
            if reg and reg["specs"]:
                save_fig(std_figure(reg), out, "fig_e6_nav2d_std_vs_paso3_pytorch")
                for spec, part in reg["specs"].items():
                    print(f"[H4] {spec:<19} n={part['n']}: paper en IC {part['paper_en_ic_conteo']}/{part['n']} "
                          f"({part['paper_en_ic_semilla']:.0%}), en IC del pkl {part['en_ic_pkl_conteo']}/{part['n']} "
                          f"({part['en_ic_pkl_publicado']:.0%}) | Spearman std {part['spearman_std_paso3']} | Spearman "
                          f"it. evaluada {part['spearman_iteracion_evaluada_paso3']}", flush=True)
                print(f"[H4] conjunto ({reg['conjunto']['n_modelos_distintos']} modelos distintos; duplicados "
                      f"{reg['conjunto']['duplicados']}): Spearman std {reg['conjunto']['spearman_std_paso3']} | "
                      f"Spearman it. evaluada {reg['conjunto']['spearman_iteracion_evaluada_paso3']}", flush=True)
                print(f"[H4] solo best ({reg['conjunto_solo_best']['n_modelos_distintos']} modelos): "
                      f"Spearman std {reg['conjunto_solo_best']['spearman_std_paso3']} | "
                      f"Spearman it. evaluada {reg['conjunto_solo_best']['spearman_iteracion_evaluada_paso3']}", flush=True)
                if "fisher_100it_vs_500it" in reg:
                    print(f"[H4] Fisher 100 vs 500 it.: {reg['fisher_100it_vs_500it']}", flush=True)
        resumen["nav2d"] = nav_summary
        resumen["regimen_tabla4"] = reg
        resumen["hipotesis"] = hypotheses(sin_summary, nav_summary, ov, reg)
        h = resumen["hipotesis"]
        summary_h = {"H1": h["H1"].get("se_cumple"), "H2": h["H2"].get("se_cumple")}
        if "H3" in h:
            m100 = h["H3"]["mayor_100"]
            summary_h["H3"] = (f"descriptiva: Jaccard {fmt(m100['jaccard_medio'], 2)} "
                               f"(no vacios {fmt(m100['jaccard_medio_pares_no_vacios'], 2)}), "
                               f"obs/esp {m100['interseccion_observada_total']}/{fmt(m100['interseccion_esperada_total'], 2)}")
        if "H4" in h and {"N2-MAML", "E9-N2-100IT"} <= h["H4"].keys():
            m500, m100 = h["H4"]["N2-MAML"], h["H4"]["E9-N2-100IT"]
            summary_h["H4"] = (f"descriptiva: N2-MAML {m500['en_ic_pkl_conteo']}/{m500['n']} vs "
                               f"E9-N2-100IT {m100['en_ic_pkl_conteo']}/{m100['n']} en IC del pkl")
        print("[hipótesis] " + json.dumps(summary_h, ensure_ascii=False), flush=True)

        controls = {"control_1": control_parity(sin, nav, args.smoke), "control_2": control_e6_runs(sin, nav, args.smoke),
                    "control_3": control_tf1_logs(sin, args.smoke)}
        resumen["controles"] = controls
        save_json(out / "e6_resumen.json", resumen)
        failed = [name for name, c in controls.items() if not c["ok"]]
        if failed:
            raise SystemExit(f"Controles fallidos: {failed} (ver eval.log)")
        print(json.dumps({"salida": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
