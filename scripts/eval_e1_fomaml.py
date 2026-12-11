"""Tables and figures of experiment E1: MAML vs FOMAML, cost and quality. Pure aggregator.

    uv run python scripts/eval_e1_fomaml.py [--smoke]

Reads only run files (never diagnostics), without training or re-evaluating anything:
- sinusoids: errors.npz of S1-MAML / S1-FOMAML (results/01_sinusoides/) and mse_k*.npy of the authors' code
  (results/01_sinusoides/oficial_tf1/), plus metrics.json["performance"];
- Nav2D: returns.npz, metrics.json and model.pt (log_std) of N1-MAML / N1-FOMAML, N2-MAML / E1-N2-FOMAML and
  E9-N2-100IT / E1-N2-FOMAML-100IT;
- results/03_experimentos/E1/costo/costo.json and gradientes/gradientes.json.
Smoke: results/01_sinusoides/smoke/, results/smoke/02_nav2d/, results/smoke/03_experimentos/{E9,E1}/; sources
that are missing are skipped. Output: figures/03_experimentos/E1/ (smoke: figures/smoke/03_experimentos/E1/).
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from maml.common import log_to_file, save_json  # noqa: E402
from maml.nav2d_report import TABLE4, bootstrap_band, ci95, load_runs  # noqa: E402
from maml.sinusoid_eval import interval, median_with_diverged, official_interval, stability  # noqa: E402
from maml.sinusoid_report import METHODS as S1_STYLE, diverging, official_code_runs  # noqa: E402

KS = (5, 10, 20)
SIN_STEPS = (0, 1, 5, 10)
NAV_STEPS = 5  # steps 0..4 (test_maml_point.py)
MIB = 2 ** 20
NAV_PAIRS = [  # (panel, MAML spec, its root, FOMAML spec, its root)
    ("N1", "N1-MAML", "02_nav2d", "N1-FOMAML", "02_nav2d"),
    ("N2", "N2-MAML", "02_nav2d", "E1-N2-FOMAML", "03_experimentos/E1"),
    ("100IT", "E9-N2-100IT", "03_experimentos/E9", "E1-N2-FOMAML-100IT", "03_experimentos/E1"),
]
NAV_TITLES = {"N1": "N1 (−dist², 500 it.)", "N2": "N2 (−dist, 500 it.)", "100IT": "100 it. (−dist)"}
NAV_COLORS = {"MAML": "g", "FOMAML": "#d97706"}  # nav2d_report.STYLE
CODE_LABEL = {"pytorch": "PyTorch", "tf1": "código de los autores (TF1)"}


# ------------------------------------------------------------------------------------------- helpers


def _tex_escape(value):
    """Escape a cell for standard pdflatex (booktabs), converting Unicode math symbols and < / >."""
    s = str(value).replace("\\", "/")
    for old, new in (("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"),
                     ("±", r"$\pm$"), ("−", r"$-$"), ("‖", r"$\|$"), ("Δ", r"$\Delta$"),
                     ("²", r"$^2$"), ("ᵀ", r"$^\top$"), ("≤", r"$\le$"), ("≥", r"$\ge$"),
                     ("×", r"$\times$"), ("<=", r"$\le$"), (">=", r"$\ge$"), ("<", r"$<$"), (">", r"$>$")):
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
        return ""
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return "inf" if np.isinf(x) else "nan" if np.isnan(x) else f"{x:.{digits}f}"


def save_fig(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


# ----------------------------------------------------------------------------------------- sinusoids


def load_sinusoids(smoke):
    """{code: {protocol: {spec: [ (run id, {K: tasks x steps}) ]}}} plus performance of our runs."""
    root = Path("results") / "01_sinusoides" / ("smoke" if smoke else "")
    data = {"pytorch": {"oficial": {}, "grilla": {}}, "tf1": {"oficial": {}}}
    performance = {}
    for spec in ("S1-MAML", "S1-FOMAML"):
        for folder in sorted((root / spec).glob("seed*")):
            if not (folder / "errors.npz").exists():
                continue
            with np.load(folder / "errors.npz") as arrays:
                for protocol in ("oficial", "grilla"):
                    mats = {k: arrays[f"{protocol}_k{k}"].astype(np.float64) for k in KS
                            if f"{protocol}_k{k}" in arrays.files}
                    if mats:
                        data["pytorch"][protocol].setdefault(spec, []).append((folder.name, mats))
            metrics = read_json(folder / "metrics.json") or {}
            env = read_json(folder / "env.json") or {}
            if "performance" in metrics:
                perf = dict(metrics["performance"])
                perf["device"] = env.get("device") or ("cuda" if any("cuda" in k for k in perf) else "cpu")
                performance.setdefault(spec, []).append(perf)
    tf1_root = Path("results") / "01_sinusoides" / "oficial_tf1" / ("smoke" if smoke else "")
    for spec, runs in official_code_runs(tf1_root).items():
        if spec in ("S1-MAML", "S1-FOMAML"):
            data["tf1"]["oficial"][spec] = [(r["corrida"], {k: m.astype(np.float64) for k, m in r["mse"].items()})
                                            for r in runs]
    return data, performance


def paired(fo, maml):
    """Per-task FOMAML - MAML on the same tasks (one run pair). Non-finite tasks are counted, not used."""
    fo_inf = np.where(np.isnan(fo), np.inf, fo)
    maml_inf = np.where(np.isnan(maml), np.inf, maml)
    finite = np.isfinite(fo_inf) & np.isfinite(maml_inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        diff = (fo - maml)[finite]
        log_ratio = np.log10(fo[finite] / maml[finite])
    log_ratio = log_ratio[np.isfinite(log_ratio)]
    return {"mediana_diferencia": float(np.median(diff)) if diff.size else float("nan"),
            "media_diferencia": float(np.mean(diff)) if diff.size else float("nan"),
            "mediana_log10_cociente": float(np.median(log_ratio)) if log_ratio.size else float("nan"),
            "fraccion_fomaml_mejor": float(np.mean(fo_inf < maml_inf)),
            "tareas_no_finitas": int((~finite).sum()), "n": int(fo.size),
            "_diferencia": diff, "_log10": log_ratio}


def sinusoid_summary(data):
    """Per code, protocol, K, method and run: mean ± CI, median, diverging; ratios and paired differences."""
    rows, summary = [], {}
    for code, protocols in data.items():
        for protocol, specs in protocols.items():
            if not {"S1-MAML", "S1-FOMAML"} <= specs.keys():
                continue
            for k in KS:
                cell = summary.setdefault(code, {}).setdefault(protocol, {}).setdefault(str(k), {})
                for spec in ("S1-MAML", "S1-FOMAML"):
                    runs = [(rid, m[k]) for rid, m in specs[spec] if k in m]
                    per_run = []
                    for rid, mat in runs:
                        part = official_interval(mat) if protocol == "oficial" else interval(mat)
                        margin = part["ci95"] if "ci95" in part else (np.array(part["ci95_high"]) - part["mean"]).tolist()
                        stab = stability(mat)
                        per_run.append({"corrida": rid, "media": part["mean"], "ic95": margin,
                                        "mediana": median_with_diverged(mat, axis=0).tolist(),
                                        "diverge": [diverging(mat, s) for s in range(mat.shape[1])], "n": len(mat),
                                        "tareas_no_finitas": stab["tasks_non_finite"],
                                        "tareas_subida_10pc": stab["tasks_with_increase"],
                                        "tareas_rebote_2x": stab["tasks_rebound_2x"]})
                        rows.append([CODE_LABEL[code], protocol, k, spec, rid]
                                    + [(f"{fmt(part['mean'][s])} ± {fmt(margin[s])}" if not diverging(mat, s)
                                        else f"diverge ({diverging(mat, s)}/{len(mat)})") for s in SIN_STEPS]
                                    + [fmt(per_run[-1]["mediana"][s]) for s in SIN_STEPS]
                                    + [stab["tasks_non_finite"], stab["tasks_with_increase"], stab["tasks_rebound_2x"]])
                    medians = np.array([r["mediana"] for r in per_run])
                    cell[spec] = {"corridas": per_run, "promedio_medianas": medians.mean(0).tolist()}
                    rows.append([CODE_LABEL[code], protocol, k, spec, f"promedio de {len(per_run)} medianas"]
                                + [""] * len(SIN_STEPS) + [fmt(medians.mean(0)[s]) for s in SIN_STEPS] + ["", "", ""])
                maml_runs = [m[k] for _, m in specs["S1-MAML"] if k in m]
                fo_runs = [m[k] for _, m in specs["S1-FOMAML"] if k in m]
                ratio = np.array(cell["S1-FOMAML"]["promedio_medianas"]) / np.array(cell["S1-MAML"]["promedio_medianas"])
                cell["cociente_medianas_fo_sobre_maml"] = ratio.tolist()
                cell["cociente_medianas_por_corrida"] = [
                    (np.array(f["mediana"]) / np.array(m["mediana"])).tolist()
                    for f, m in zip(cell["S1-FOMAML"]["corridas"], cell["S1-MAML"]["corridas"])]
                rows.append([CODE_LABEL[code], protocol, k, "FOMAML / MAML", "cociente de promedios de medianas"]
                            + [""] * len(SIN_STEPS) + [fmt(ratio[s]) for s in SIN_STEPS] + ["", "", ""])
                pairs = [{s: paired(fo[:, s], ma[:, s]) for s in range(fo.shape[1])}
                         for fo, ma in zip(fo_runs, maml_runs)]
                # Average paired statistics across run pairs (immune to a single seed diverging in entre_promedios).
                pair_avg = {}
                for s in range(fo_runs[0].shape[1]):
                    pair_avg[str(s)] = {
                        "mediana_diferencia_media": float(np.nanmean([p[s]["mediana_diferencia"] for p in pairs])),
                        "mediana_log10_cociente_media": float(np.nanmean([p[s]["mediana_log10_cociente"] for p in pairs])),
                        "fraccion_fomaml_mejor_media": float(np.mean([p[s]["fraccion_fomaml_mejor"] for p in pairs])),
                        "tareas_no_finitas_total": int(sum(p[s]["tareas_no_finitas"] for p in pairs)),
                    }
                with np.errstate(invalid="ignore", over="ignore"):
                    averaged = {s: paired(np.mean(fo_runs, 0)[:, s], np.mean(maml_runs, 0)[:, s])
                                for s in range(fo_runs[0].shape[1])}
                cell["diferencia_pareada"] = {
                    "por_par": [{str(s): {kk: v for kk, v in d.items() if not kk.startswith("_")}
                                 for s, d in p.items()} for p in pairs],
                    "resumen_por_par": pair_avg,
                    "entre_promedios": {str(s): {kk: v for kk, v in d.items() if not kk.startswith("_")}
                                        for s, d in averaged.items()}}
                cell["_pares"] = pairs
                cell["_raw_runs"] = {"S1-MAML": maml_runs, "S1-FOMAML": fo_runs}
    return rows, summary


def sinusoid_curves_figure(summary, codes, title):
    fig, axes = plt.subplots(1, len(KS), figsize=(4.2 * len(KS), 3.4), squeeze=False)
    for ax, k in zip(axes[0], KS):
        for code in codes:
            cell = summary.get(code, {}).get("oficial", {}).get(str(k))
            if not cell:
                continue
            for spec in ("S1-MAML", "S1-FOMAML"):
                label, color, marker, _ = S1_STYLE[spec]
                style = "-" if code == "pytorch" else "--"
                for run in cell[spec]["corridas"]:
                    ax.plot(run["mediana"], color=color, lw=.6, alpha=.35, ls=style)
                ax.plot(cell[spec]["promedio_medianas"], color=color, marker=marker, ms=4, ls=style,
                        label=f"{label} ({CODE_LABEL[code]})" if len(codes) > 1 else label)
        ax.set_yscale("log")
        ax.set(title=f"K = {k}", xlabel="pasos de gradiente en test", xticks=range(0, 11))
    axes[0][0].set_ylabel("MSE mediano por corrida (protocolo oficial)")
    axes[0][0].legend(fontsize=7)
    fig.suptitle(title + " (líneas finas: cada corrida; gruesa: promedio de las medianas)", fontsize=9)
    fig.tight_layout()
    return fig


def difference_figure(summary, sources, title):
    """sources: [(code, protocol)]. Rows: FOMAML - MAML (clipped to p1-p99) and log10(FO / MAML)."""
    fig, axes = plt.subplots(2, len(KS), figsize=(4.5 * len(KS), 6.8), squeeze=False)
    colors = {"pytorch": "#257de0", "tf1": "#6a4ce2"}
    for col, k in enumerate(KS):
        positions, labels = [], []
        annotations = [[], []]
        for j, step in enumerate((1, 10)):
            for i, (code, protocol) in enumerate(sources):
                cell = summary.get(code, {}).get(protocol, {}).get(str(k))
                if not cell:
                    continue
                pos = j * (len(sources) + 1) + i
                diff = np.concatenate([p[step]["_diferencia"] for p in cell["_pares"]])
                log_ratio = np.concatenate([p[step]["_log10"] for p in cell["_pares"]])
                n_bad = sum(p[step]["tareas_no_finitas"] for p in cell["_pares"])
                for row, values in ((0, diff), (1, log_ratio)):
                    if not values.size:
                        continue
                    low, high = np.percentile(values, [1, 99])
                    parts = axes[row][col].violinplot(values[(values >= low) & (values <= high)], [pos],
                                                      showmedians=True, widths=.8)
                    for body in parts["bodies"]:
                        body.set_color(colors[code])
                    for key in ("cmedians", "cmins", "cmaxes", "cbars"):
                        parts[key].set_color(colors[code])
                    annotations[row].append((pos, f"rango real\n[{values.min():.3g}, {values.max():.3g}]"
                                             + (f"\n{n_bad} no finitas" if row == 0 else "")))
                positions.append(pos)
                labels.append(f"paso {step}\n{'PyT' if code == 'pytorch' else 'TF1'} {protocol}")
        for row in (0, 1):
            ax = axes[row][col]
            ax.axhline(0, color="#666666", lw=.8)
            lo_y, hi_y = ax.get_ylim()
            span = (hi_y - lo_y) or 1.0
            ax.set_ylim(lo_y - 0.04 * span, hi_y + 0.34 * span)
            for pos, text in annotations[row]:
                ax.annotate(text, (pos, 0.98), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=6)
            ax.set_xticks(positions, labels, fontsize=6)
        axes[0][col].set_title(f"K = {k}")
    axes[0][0].set_ylabel("MSE FOMAML − MSE MAML\n(recortado a p1–p99; > 0: FOMAML peor)")
    axes[1][0].set_ylabel("log10(MSE FOMAML / MSE MAML)\n(recortado a p1–p99)")
    fig.suptitle(title + " — diferencia tarea por tarea, juntando los pares de semillas/corridas", fontsize=9)
    fig.tight_layout(h_pad=2.0)
    return fig


# --------------------------------------------------------------------------------------------- Nav2D


def model_std(folder):
    path = folder / "model.pt"
    if not path.exists():
        return {}
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return {key: ckpt[key]["log_std"].exp().tolist() for key in ("best", "last")
            if ckpt.get(key) is not None and "log_std" in ckpt[key]}


def trpo_diagnostics(history):
    """Rejections by reason, negative CG curvature, non-positive dHd and mean backtracks."""
    nan = lambda x: x is None or (isinstance(x, float) and np.isnan(x))
    rejected = [r for r in history if r.get("rejected")]
    with_nan = [r for r in rejected if {"loss NaN", "KL NaN"} & set(r.get("reasons", []))]
    without_nan = [r for r in rejected if r not in with_nan]
    return {"iteraciones": len(history), "rechazos": len(rejected), "rechazos_nan": len(with_nan),
            "rechazos_loss_no_mejora": sum("loss no mejora" in r["reasons"] for r in without_nan),
            "rechazos_kl_mayor": sum("KL > max" in r["reasons"] for r in without_nan),
            "it_cg_min_pHp_negativa": sum((not nan(r.get("cg_min_pHp"))) and r["cg_min_pHp"] < 0 for r in history),
            "it_dHd_no_positiva_o_nan": sum(nan(r.get("dHd")) or r["dHd"] <= 0 for r in history),
            "backtracks_medios": float(np.mean([r.get("backtracks", 0) for r in history]))}


def load_nav2d(smoke):
    prefix = Path("results") / ("smoke" if smoke else "")
    out = {}
    for panel, maml_spec, maml_root, fo_spec, fo_root in NAV_PAIRS:
        entry = {}
        for role, spec, root in (("MAML", maml_spec, maml_root), ("FOMAML", fo_spec, fo_root)):
            runs = load_runs(prefix / root, [spec]).get(spec, [])
            for run in runs:
                folder = prefix / root / spec / f"seed{run['seed']}"
                run["std"] = model_std(folder)
                run["trpo"] = trpo_diagnostics(run["metrics"].get("history", []))
                run["device"] = (read_json(folder / "env.json") or {}).get("device", "")
            entry[role] = {"spec": spec, "runs": runs}
        if entry["MAML"]["runs"] and entry["FOMAML"]["runs"]:
            out[panel] = entry
    return out


def _fmt_std_pair(std_best, std_last):
    pair = lambda v: "/".join(f"{s:.3f}" for s in v) if v else "-"
    return f"{pair(std_best)} | {pair(std_last)}"


def nav2d_summary(nav):
    rows, summary = [], {}
    if any(p in nav for p in ("N2", "100IT")):
        t4 = [f"{v:.2f}" for v in TABLE4["MAML"]] + [""] * (NAV_STEPS - len(TABLE4["MAML"]))
        rows.append(["ref.", "Paper, Tabla 4 (MAML, referencia)", "", "dist", *t4, "", "", "", "", "", "", "", ""])
    for panel, entry in nav.items():
        part = summary[panel] = {}
        for role in ("MAML", "FOMAML"):
            spec = entry[role]["spec"]
            part[role] = []
            for run in entry[role]["runs"]:
                main, other = run["per_goal"], run["per_goal_other"]
                record = {"spec": spec, "semilla": run["seed"], "modelo": run["label"],
                          "recompensa": run["config"]["env"]["reward"],
                          "media": main.mean(1).tolist(), "ic95": ci95(main).tolist(),
                          "media_otra_escala": other.mean(1).tolist(), "ic95_otra_escala": ci95(other).tolist(),
                          "std_best": run["std"].get("best"), "std_last": run["std"].get("last"),
                          "mejor_iteracion": run["metrics"].get("best_iteration"),
                          "segundos_por_iteracion": run["metrics"].get("seconds_per_iteration"), **run["trpo"]}
                part[role].append(record)
                rows.append([panel, spec, run["seed"], record["recompensa"]]
                            + [f"{m:.2f} ± {c:.2f}" for m, c in zip(record["media"], record["ic95"])]
                            + [" / ".join(f"{m:.2f}" for m in record["media_otra_escala"]),
                               _fmt_std_pair(record["std_best"], record["std_last"]), record["mejor_iteracion"],
                               f"{record['rechazos']} ({record['rechazos_nan']} NaN, {record['rechazos_loss_no_mejora']}"
                               f" no mejora, {record['rechazos_kl_mayor']} KL)",
                               record["it_cg_min_pHp_negativa"], record["it_dHd_no_positiva_o_nan"],
                               f"{record['backtracks_medios']:.2f}", fmt(record["segundos_por_iteracion"])])
        # Paired by goal: the 40 goals are the same (goals_seed = 1); seed i with seed i.
        maml_by_seed = {r["seed"]: r for r in entry["MAML"]["runs"]}
        pairs = []
        for fo in entry["FOMAML"]["runs"]:
            ma = maml_by_seed.get(fo["seed"])
            if ma is None:
                continue
            d = fo["per_goal"] - ma["per_goal"]  # (steps, goals); > 0: FOMAML better (returns)
            pairs.append({"semilla": fo["seed"], "mediana_diferencia": np.median(d, 1).tolist(),
                          "fraccion_fomaml_mejor": (d > 0).mean(1).tolist()})
            rows.append([panel, "FOMAML − MAML (por meta)", fo["seed"], "mediana"]
                        + [f"{m:.2f} ({f:.0%} FO mejor)" for m, f in zip(pairs[-1]["mediana_diferencia"],
                                                                     pairs[-1]["fraccion_fomaml_mejor"])]
                        + [""] * 8)
        avg = {role: np.mean([r["per_goal"] for r in entry[role]["runs"]], 0) for role in ("MAML", "FOMAML")}
        d = avg["FOMAML"] - avg["MAML"]
        part["diferencia_pareada"] = {"por_semilla": pairs, "entre_promedios": {
            "mediana_diferencia": np.median(d, 1).tolist(), "fraccion_fomaml_mejor": (d > 0).mean(1).tolist()}}
        rows.append([panel, "FOMAML − MAML (por meta)", "promedio de semillas", "mediana"]
                    + [f"{m:.2f} ({f:.0%} FO mejor)" for m, f in zip(np.median(d, 1), (d > 0).mean(1))] + [""] * 8)
    return rows, summary


def nav2d_figure(nav):
    panels = [p for p in ("N1", "N2", "100IT") if p in nav]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.2), squeeze=False)
    for ax, panel in zip(axes[0], panels):
        vals = []
        for role, marker in (("MAML", "o"), ("FOMAML", "D")):
            rows = np.mean([r["per_goal"] for r in nav[panel][role]["runs"]], 0).T  # (goals, steps)
            steps = np.arange(rows.shape[1])
            low, high = bootstrap_band(rows)
            vals.extend([low, high, rows.mean(0)])
            ax.fill_between(steps, low, high, color=NAV_COLORS[role], alpha=.2, lw=0)
            ax.plot(steps, rows.mean(0), marker=marker, color=NAV_COLORS[role], lw=2,
                    label=f"{nav[panel][role]['spec']} ({len(nav[panel][role]['runs'])} sem.)")
        if panel in ("N2", "100IT"):
            ax.plot(range(len(TABLE4["MAML"])), TABLE4["MAML"], "kx--", lw=1, label="Tabla 4, MAML (referencia)")
            vals.append(np.array(TABLE4["MAML"]))
        linthresh = 0.1 if panel == "N1" else 2.0
        ax.set_yscale("symlog", linthresh=linthresh)
        all_y = np.concatenate(vals)
        if panel in ("N2", "100IT") and all_y.min() >= -100 and all_y.max() <= -1.5:
            ax.set_ylim([-100, -2.0])
        else:
            ax.set_ylim([all_y.min() * 1.18, min(all_y.max() * 0.75, -0.05 if panel == "N1" else -1.5)])
        ax.yaxis.set_major_locator(mticker.SymmetricalLogLocator(linthresh=linthresh, base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.set(title=NAV_TITLES[panel], xlabel="pasos de gradiente en test", xticks=steps)
        ax.legend(fontsize=8, loc="lower right")
    axes[0][0].set_ylabel("retorno medio (escala log)")
    fig.suptitle("E1: MAML vs FOMAML en Nav2D (media de semillas por meta; banda bootstrap 68%)", fontsize=9)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------- cost & gradients


def cost_tables(costo, performance, nav):
    rows, real = [], {}
    for case in (costo or {}).get("casos", []):
        rows.append(["benchmark aislado", case["dominio"], case["spec"], case["pasos_internos"], case["device"],
                     f"{case['s_por_it_media'] * 1e3:.3f} ± {case['s_por_it_desvio'] * 1e3:.3f}",
                     f"{case['memoria_pico_mib']:.2f} ({case['memoria_clave']})",
                     f"{case['iteraciones']} ({case['descartadas']} descartadas)"])
    for spec, perfs in performance.items():
        key = next(k for k in perfs[0] if k.endswith("_bytes"))
        secs = [p["seconds_per_iteration"] for p in perfs]
        device = perfs[0].get("device", "")
        real[spec] = {"s_por_it": float(np.mean(secs)), "memoria_mib": float(np.mean([p[key] for p in perfs])) / MIB,
                      "device": device, "memoria_clave": key}
        rows.append(["corrida completa", "sinusoides", spec, 1, f"{device} ({key})", f"{np.mean(secs) * 1e3:.3f}",
                     f"{real[spec]['memoria_mib']:.2f}", f"{perfs[0]['timed_iterations']} it., {len(perfs)} sem."])
    for panel, entry in nav.items():
        for role in ("MAML", "FOMAML"):
            runs = entry[role]["runs"]
            secs = [r["metrics"]["seconds_per_iteration"] for r in runs]
            device = runs[0].get("device", "")
            train_cfg = runs[0]["config"]["training"]
            real[entry[role]["spec"]] = {"s_por_it": float(np.mean(secs)), "device": device,
                                         "tasks": train_cfg["tasks"], "trajectories": train_cfg["trajectories"]}
            rows.append(["corrida completa", "nav2d", entry[role]["spec"], 1, device, f"{np.mean(secs) * 1e3:.1f}", "",
                         f"{train_cfg['iterations']} it., {len(runs)} sem."])
    ratios = []
    for r in (costo or {}).get("cocientes", []):
        ratios.append(["benchmark aislado", r["dominio"], r["pasos_internos"], r["device"],
                       fmt(r["tiempo_fomaml_sobre_maml"]), fmt(r["velocidad_maml_sobre_fomaml"], 2),
                       fmt(r["memoria_fomaml_sobre_maml"])])
    for fo, ma, dom in (("S1-FOMAML", "S1-MAML", "sinusoides"), ("N1-FOMAML", "N1-MAML", "nav2d N1 500 it."),
                        ("E1-N2-FOMAML", "N2-MAML", "nav2d N2 500 it."),
                        ("E1-N2-FOMAML-100IT", "E9-N2-100IT", "nav2d 100 it.")):
        if fo in real and ma in real:
            t = real[fo]["s_por_it"] / real[ma]["s_por_it"]
            mem = (fmt(real[fo]["memoria_mib"] / real[ma]["memoria_mib"]) if "memoria_mib" in real[fo] else "")
            ratios.append(["corrida completa", dom, 1, real[fo].get("device", ""), fmt(t), fmt(1 / t, 2), mem])
    return rows, ratios, real


def cost_figure(costo):
    devices = list(dict.fromkeys(c["device"] for c in costo["casos"]))
    figures = {}
    for device in devices:
        cases = [c for c in costo["casos"] if c["device"] == device]
        groups = [(d, s) for d, s in (("sinusoides", 1), ("sinusoides", 5), ("nav2d", 1))
                  if any(c["dominio"] == d and c["pasos_internos"] == s for c in cases)]
        fig, axes = plt.subplots(2, len(groups), figsize=(3.2 * len(groups), 5.2), squeeze=False)
        for col, (domain, steps) in enumerate(groups):
            for row, (key, scale, label) in enumerate((("s_por_it_media", 1e3, "ms por meta-iteración"),
                                                      ("memoria_pico_mib", 1, "memoria pico (MiB)"))):
                ax = axes[row][col]
                values, tops = [], []
                for x, method in enumerate(("MAML", "FOMAML")):
                    case = next((c for c in cases if c["dominio"] == domain and c["pasos_internos"] == steps
                                 and c["spec"].endswith("-" + method)), None)
                    if case is None:
                        continue
                    value = case[key] * scale
                    values.append(value)
                    err = case["s_por_it_desvio"] * scale if key == "s_por_it_media" else None
                    top = value + (err or 0.0)
                    tops.append(top)
                    ax.bar(x, value, yerr=err, color=S1_STYLE[f"S1-{method}"][1], width=.6, capsize=3)
                    ax.annotate(f"{value:.3g}", (x, top), xytext=(0, 4), textcoords="offset points",
                                ha="center", va="bottom", fontsize=7)
                if tops:
                    ax.set_ylim(0, max(tops) * 1.18)
                if len(values) == 2:
                    ax.set_title(f"{domain}, {steps} paso(s): FO/MAML = {values[1] / values[0]:.2f}", fontsize=8)
                ax.set_xticks([0, 1], ["MAML", "FOMAML"])
                if col == 0:
                    ax.set_ylabel(label)
        fig.suptitle(f"E1: costo aislado ({device}, un subproceso por caso)", fontsize=9)
        fig.tight_layout()
        figures[device] = fig
    return figures


def gradient_rows(grad):
    rows, structured = [], []
    groups = {}
    for e in grad.get("sinusoides", []):
        groups.setdefault(("sinusoides", f"{e['pasos_internos']} paso(s)", e["modelo"]), []).append(e["resumen"])
    for e in grad.get("nav2d", []):
        groups.setdefault(("nav2d", "gradiente de surr", e["modelo"]), []).append(e["surr"]["resumen"])
        groups.setdefault(("nav2d", "HVP de la KL", e["modelo"]), []).append(
            {**e["hvp_kl"]["resumen"], "_vhv": e["hvp_kl"].get("fraccion_vHv_negativa"),
             "_asim": e["hvp_kl"].get("asimetria"),
             "_neg": e.get("fraccion_cg_min_pHp_negativa"),
             "_nan": e.get("fraccion_cg_min_pHp_no_finita"),
             "_dhd": e.get("fraccion_dHd_no_positiva_o_nan")})
    for (domain, what, model), parts in groups.items():
        mean = lambda key: float(np.mean([p[key]["media"] for p in parts]))
        lo = lambda key: float(np.min([p[key]["min"] for p in parts]))
        hi = lambda key: float(np.max([p[key]["max"] for p in parts]))
        vhv_txt = asim_txt = cg_txt = dhd_txt = ""
        extra = {}
        if "_neg" in parts[0]:
            vhv_m = float(np.mean([p["_vhv"]["maml"] for p in parts]))
            vhv_f = float(np.mean([p["_vhv"]["fo"] for p in parts]))
            vhv_txt = f"{vhv_m:.0%} / {vhv_f:.0%}"
            if parts[0]["_asim"]:
                am = float(np.mean([p["_asim"]["maml"]["media"] for p in parts]))
                af = float(np.mean([p["_asim"]["fo"]["media"] for p in parts]))
                asim_txt = f"{am:.4f} / {af:.4f}"
                extra["asimetria_media"] = {"maml": am, "fo": af}
            nm = float(np.mean([p["_neg"]["maml"] for p in parts]))
            nf = float(np.mean([p["_neg"]["fo"] for p in parts]))
            nan_m = float(np.mean([(p["_nan"] or {}).get("maml", 0.0) for p in parts]))
            nan_f = float(np.mean([(p["_nan"] or {}).get("fo", 0.0) for p in parts]))
            cg_txt = f"{nm:.0%} [{nan_m:.0%}] / {nf:.0%} [{nan_f:.0%}]"
            dm = float(np.mean([(p["_dhd"] or {}).get("maml", 0.0) for p in parts]))
            df = float(np.mean([(p["_dhd"] or {}).get("fo", 0.0) for p in parts]))
            dhd_txt = f"{dm:.0%} / {df:.0%}"
            extra.update(fraccion_vHv_negativa={"maml": vhv_m, "fo": vhv_f},
                         fraccion_cg_min_pHp_negativa={"maml": nm, "fo": nf},
                         fraccion_cg_min_pHp_no_finita={"maml": nan_m, "fo": nan_f},
                         fraccion_dHd_no_positiva_o_nan={"maml": dm, "fo": df})
        rows.append([domain, what, model, len(parts),
                     f"{mean('cos'):.4f} [{lo('cos'):.4f}, {hi('cos'):.4f}]",
                     f"{mean('dif_rel'):.4f} [{lo('dif_rel'):.4f}, {hi('dif_rel'):.4f}]",
                     f"{mean('norma_fo_sobre_maml'):.4f}", vhv_txt, asim_txt, cg_txt, dhd_txt])
        structured.append({"dominio": domain, "que": what, "modelo": model, "modelos": len(parts),
                           "cos_media": mean("cos"), "cos_min": lo("cos"), "cos_max": hi("cos"),
                           "dif_rel_media": mean("dif_rel"), "dif_rel_min": lo("dif_rel"), "dif_rel_max": hi("dif_rel"),
                           "norma_fo_sobre_maml_media": mean("norma_fo_sobre_maml"), **extra})
    return rows, structured


def gradient_figure(grad):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8), squeeze=False)
    panels = [("sinusoides", [(f"{s} paso(s)", [e for e in grad.get("sinusoides", []) if e["pasos_internos"] == s],
                               lambda e: e["resumen"]) for s in (1, 5)]),
              ("nav2d", [("gradiente de surr", grad.get("nav2d", []), lambda e: e["surr"]["resumen"]),
                         ("HVP de la KL (dir. g_MAML)", grad.get("nav2d", []), lambda e: e["hvp_kl"]["resumen"])])]
    colors = ["#257de0", "#f47230"]
    model_labels = {
        "inicializacion": "Inicialización",
        "S1-MAML": "MAML",
        "S1-FOMAML": "FOMAML",
        "inicializacion (-dist2)": "Inic. (-dist²)",
        "inicializacion (-dist)": "Inic. (-dist)",
        "N1-MAML": "MAML (-dist²)",
        "N1-FOMAML": "FOMAML (-dist²)",
        "N2-MAML": "MAML (500 it.)",
        "E9-N2-100IT": "MAML (100 it.)",
        "E1-N2-FOMAML": "FOMAML (500 it.)",
        "E1-N2-FOMAML-100IT": "FOMAML (100 it.)",
    }
    for col, (domain, series) in enumerate(panels):
        models = list(dict.fromkeys(e["modelo"] for _, entries, _ in series for e in entries))
        for row, key in enumerate(("cos", "dif_rel")):
            ax = axes[row][col]
            for i, (label, entries, getter) in enumerate(series):
                by_model = {}
                for e in entries:
                    by_model.setdefault(e["modelo"], []).append(e)
                first = True
                for model_name, group in by_model.items():
                    base_x = models.index(model_name) + (i - .5) * .30
                    for k_idx, e in enumerate(group):
                        offset = (k_idx - (len(group) - 1) / 2) * .065
                        s = getter(e)[key]
                        ax.errorbar(base_x + offset, s["media"],
                                    yerr=[[s["media"] - s["min"]], [s["max"] - s["media"]]],
                                    fmt="o", color=colors[i], ms=4, capsize=2, label=label if first else None)
                        first = False
            ax.ticklabel_format(axis="y", useOffset=False)
            ax.set_xticks(range(len(models)), [model_labels.get(m, m) for m in models], rotation=25, ha="right", fontsize=7)
            if col == 0:
                ax.set_ylabel("cos(g_MAML, g_FOMAML)" if key == "cos" else "‖g_MAML − g_FOMAML‖ / ‖g_MAML‖")
            else:
                ax.set_ylabel("cos(MAML, FOMAML)" if key == "cos" else "‖MAML − FOMAML‖ / ‖MAML‖")
            if row == 0:
                ax.set_title(domain)
                ax.legend(fontsize=7)
    fig.suptitle("Término de 2.º orden (cada punto: media sobre lotes de una semilla; barra: mín–máx)",
                 fontsize=9)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------- controls


def _allclose_nonfinite(a, b, rtol=1e-9):
    """Compare arrays where JSON stores non-finite floats (inf / NaN) as null."""
    x = np.array([np.nan if v is None else v for v in a], dtype=float)
    y = np.array([np.nan if v is None else v for v in b], dtype=float)
    same_bad = ~np.isfinite(x) == ~np.isfinite(y)
    return bool(same_bad.all() and np.allclose(x[np.isfinite(x)], y[np.isfinite(y)], rtol=rtol, atol=1e-12))


def controls(summary_sin, nav_summary, smoke):
    """Control 1: every recomputed mean, CI and median equals the replica summaries."""
    base = Path("figures") / ("smoke" if smoke else "")
    checks = []
    s1 = read_json(base / "01_sinusoides" / "s1_resumen.json")
    if s1 and "pytorch" in summary_sin:
        for protocol in ("oficial", "grilla"):
            for spec in ("S1-MAML", "S1-FOMAML"):
                for k in KS:
                    theirs = s1["protocolos"].get(protocol, {}).get(spec, {}).get("mse", {}).get(str(k))
                    ours = summary_sin["pytorch"].get(protocol, {}).get(str(k), {}).get(spec)
                    if not (theirs and ours):
                        continue
                    for idx, (a, b) in enumerate(zip(theirs["per_seed"], ours["corridas"])):
                        checks.append({"fuente": "s1_resumen.json", "celda": f"{protocol} {spec} K={k} s{idx} media",
                                       "ok": _allclose_nonfinite(a["mean"], b["media"])})
                        theirs_ci = (a["ci95"] if "ci95" in a else
                                     [None if (h is None or m is None) else h - m
                                      for h, m in zip(a["ci95_high"], a["mean"])])
                        checks.append({"fuente": "s1_resumen.json", "celda": f"{protocol} {spec} K={k} s{idx} ic95",
                                       "ok": _allclose_nonfinite(theirs_ci, b["ic95"])})
                        theirs_med = (a["median"] if "median" in a
                                      else theirs["stability_by_seed"][idx]["median"])
                        checks.append({"fuente": "s1_resumen.json", "celda": f"{protocol} {spec} K={k} s{idx} mediana",
                                       "ok": _allclose_nonfinite(theirs_med, b["mediana"])})
        if "tf1" in summary_sin and s1.get("codigo_oficial"):
            for spec in ("S1-MAML", "S1-FOMAML"):
                for k in KS:
                    theirs = s1["codigo_oficial"].get(f"{spec} K={k}")
                    ours_raw = summary_sin["tf1"].get("oficial", {}).get(str(k), {}).get("_raw_runs", {}).get(spec)
                    if theirs and ours_raw:
                        with np.errstate(invalid="ignore", over="ignore"):
                            ours_mean = np.mean(ours_raw, axis=0, dtype=np.float64).mean(0)
                        checks.append({"fuente": "s1_resumen.json", "celda": f"tf1 {spec} K={k} media",
                                       "ok": _allclose_nonfinite(theirs["codigo_oficial"], ours_mean)})
    for name, path, panels in (("n1_resumen.json", base / "02_nav2d" / "n1_resumen.json", ("N1", "N2")),
                               ("e9_resumen.json", base / "03_experimentos" / "E9" / "e9_resumen.json", ("N2", "100IT"))):
        ref = read_json(path)
        if not ref:
            continue
        for panel in panels:
            for role in ("MAML", "FOMAML"):
                for rec in nav_summary.get(panel, {}).get(role, []):
                    for theirs in ref["corridas"].get(rec["spec"], []):
                        if theirs["semilla"] == rec["semilla"]:
                            checks.append({"fuente": name, "celda": f"{rec['spec']} s{rec['semilla']} media",
                                           "ok": _allclose_nonfinite(theirs["media_por_paso"], rec["media"])})
                            checks.append({"fuente": name, "celda": f"{rec['spec']} s{rec['semilla']} ic95",
                                           "ok": _allclose_nonfinite(theirs["ic95"], rec["ic95"])})
                            if "media_por_paso_otra_recompensa" in theirs:
                                checks.append({
                                    "fuente": name, "celda": f"{rec['spec']} s{rec['semilla']} otra_escala",
                                    "ok": _allclose_nonfinite(theirs["media_por_paso_otra_recompensa"],
                                                              rec["media_otra_escala"])})
    bad = [c for c in checks if not c["ok"]]
    print(f"Control 1: {len(checks)} comprobaciones contra los resúmenes de la réplica, "
          f"{'todas iguales' if not bad else f'{len(bad)} DIFIEREN: {bad}'}", flush=True)
    return checks


# ----------------------------------------------------------------------------------------------- main


def strip_private(obj):
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    prefix = Path("results") / ("smoke" if args.smoke else "")
    out = Path("figures") / ("smoke" if args.smoke else "") / "03_experimentos" / "E1"
    out.mkdir(parents=True, exist_ok=True)
    with log_to_file(out / "eval.log"):
        resumen = {"smoke": args.smoke}

        sin_data, performance = load_sinusoids(args.smoke)
        sin_rows, sin_summary = sinusoid_summary(sin_data)
        if sin_rows:
            write_table(out, "tab_e1_sinusoides",
                        ["código", "protocolo", "K", "método", "corrida"]
                        + [f"media paso {s}" for s in SIN_STEPS] + [f"mediana paso {s}" for s in SIN_STEPS]
                        + ["tareas no finitas", "tareas sube > 10%", "tareas rebote > 2x"], sin_rows)
            for code in sin_summary:
                for protocol, ks in sin_summary[code].items():
                    for k, cell in ks.items():
                        r = cell["cociente_medianas_fo_sobre_maml"]
                        dp_par = cell["diferencia_pareada"]["resumen_por_par"]
                        dp_avg = cell["diferencia_pareada"]["entre_promedios"]
                        print(f"[sinusoides] {CODE_LABEL[code]:<27} {protocol:<7} K={k:>2}: mediana MAML "
                              f"{cell['S1-MAML']['promedio_medianas'][1]:.3f} / {cell['S1-MAML']['promedio_medianas'][10]:.3f}, "
                              f"FOMAML {cell['S1-FOMAML']['promedio_medianas'][1]:.3f} / "
                              f"{cell['S1-FOMAML']['promedio_medianas'][10]:.3f} (pasos 1 / 10) | FO/MAML {r[1]:.2f} / "
                              f"{r[10]:.2f} | FO mejor por par {dp_par['1']['fraccion_fomaml_mejor_media']:.0%} / "
                              f"{dp_par['10']['fraccion_fomaml_mejor_media']:.0%} "
                              f"(entre promedios {dp_avg['1']['fraccion_fomaml_mejor']:.0%} / "
                              f"{dp_avg['10']['fraccion_fomaml_mejor']:.0%})", flush=True)
            for codes, suffix in ((["pytorch"], "pytorch"), (["tf1"], "tf1"), (["pytorch", "tf1"], "comparativa")):
                if all(c in sin_summary for c in codes):
                    save_fig(sinusoid_curves_figure(sin_summary, codes, f"E1: MAML vs FOMAML en sinusoides "
                                                                        f"({', '.join(CODE_LABEL[c] for c in codes)})"),
                             out, f"fig_e1_sinusoides_{suffix}")
            if "grilla" in sin_summary.get("pytorch", {}):
                save_fig(difference_figure(sin_summary, [("pytorch", "grilla")], "PyTorch, grilla (1 000 tareas)"),
                         out, "fig_e1_diferencia_por_tarea_pytorch")
            if "tf1" in sin_summary:
                save_fig(difference_figure(sin_summary, [("pytorch", "oficial"), ("tf1", "oficial")],
                                           "Protocolo oficial (600 tareas), PyTorch vs TF1"),
                         out, "fig_e1_diferencia_por_tarea_comparativa")
        resumen["sinusoides"] = strip_private(sin_summary)

        nav = load_nav2d(args.smoke)
        nav_rows, nav_summary = nav2d_summary(nav)
        if nav_rows:
            write_table(out, "tab_e1_nav2d", ["par", "spec", "semilla", "recompensa"]
                        + [f"paso {s}" for s in range(NAV_STEPS)]
                        + ["otra escala (pasos 0-4)", "std best | last", "mejor it.",
                           "rechazos TRPO", "it. cg_min_pHp<0", "it. dHd<=0/NaN", "backtracks medios", "s/it"],
                        nav_rows)
            for panel, part in nav_summary.items():
                for role in ("MAML", "FOMAML"):
                    for rec in part[role]:
                        print(f"[nav2d] {panel:<5} {rec['spec']:<19} s{rec['semilla']}: "
                              + " / ".join(f"{m:.2f}" for m in rec["media"])
                              + f" | std best {rec['std_best']} | rechazos {rec['rechazos']} ({rec['rechazos_nan']} NaN)"
                              f" | cg_min_pHp<0 en {rec['it_cg_min_pHp_negativa']} it. | backtracks "
                              f"{rec['backtracks_medios']:.2f}", flush=True)
            save_fig(nav2d_figure(nav), out, "fig_e1_nav2d_pytorch")
        resumen["nav2d"] = nav_summary

        costo = read_json(prefix / "03_experimentos" / "E1" / "costo" / "costo.json")
        cost_rows, ratio_rows, real = cost_tables(costo, performance, nav)
        if cost_rows:
            write_table(out, "tab_e1_costo", ["medición", "dominio", "spec", "pasos internos", "device / memoria",
                                              "ms/it", "memoria pico MiB", "presupuesto"], cost_rows)
            write_table(out, "tab_e1_costo_cocientes", ["medición", "dominio", "pasos internos", "device",
                                                        "tiempo FO/MAML", "MAML/FO (x más lento)",
                                                        "memoria FO/MAML"], ratio_rows)
            for row in ratio_rows:
                print("[costo] " + " | ".join(str(c) for c in row), flush=True)
        if costo:
            for device, fig in cost_figure(costo).items():
                save_fig(fig, out, "fig_e1_costo_pytorch" if device == costo["casos"][0]["device"]
                         else f"fig_e1_costo_{device}_pytorch")
            # Control 2: isolated benchmark (1 inner step) against full runs on the same device (time + memory).
            for case in costo["casos"]:
                if case["pasos_internos"] != 1 or case["spec"] not in real:
                    continue
                ref = real[case["spec"]]
                if ref.get("device") and ref["device"] != case["device"]:
                    print(f"Control 2: {case['spec']} omitido (benchmark en {case['device']}, "
                          f"corrida en {ref['device']})", flush=True)
                    continue
                mem_part = ""
                if "memoria_mib" in ref:
                    mem_part = (f" | memoria {case['memoria_pico_mib']:.2f} vs {ref['memoria_mib']:.2f} MiB "
                                f"(cociente {case['memoria_pico_mib'] / ref['memoria_mib']:.2f})")
                if case["dominio"] == "sinusoides":
                    note = ("el benchmark sincroniza la GPU en cada paso" if case["device"] == "cuda"
                            else "mismo bucle en CPU con 1 hilo")
                elif args.smoke:
                    note = (f"en smoke el benchmark usa tamaño completo y la corrida smoke "
                            f"{ref.get('tasks')}x{ref.get('trajectories')} (no comparables en tiempo absoluto)")
                else:
                    note = "pocas iteraciones, sin los rechazos/backtracks de TRPO de la corrida completa"
                print(f"Control 2: {case['spec']} ({case['device']}) benchmark {case['s_por_it_media'] * 1e3:.3f} "
                      f"ms/it vs corrida {ref['s_por_it'] * 1e3:.3f} ms/it "
                      f"(cociente {case['s_por_it_media'] / ref['s_por_it']:.2f}){mem_part} — {note}",
                      flush=True)
        resumen["costo"] = {"benchmark": costo, "corridas_completas": real}

        grad = read_json(prefix / "03_experimentos" / "E1" / "gradientes" / "gradientes.json")
        if grad:
            grad_rows, grad_structured = gradient_rows(grad)
            write_table(out, "tab_e1_gradientes", ["dominio", "qué", "modelo", "modelos", "cos [mín, máx]",
                                                   "‖Δg‖/‖g‖ [mín, máx]", "‖g_FO‖/‖g_MAML‖",
                                                   "vᵀHv < 0 (MAML/FO)", "asimetría H_KL (MAML/FO)",
                                                   "cg_min_pHp < 0 [NaN] (MAML/FO)", "dHd <= 0/NaN (MAML/FO)"],
                        grad_rows)
            for row in grad_rows:
                print("[H4] " + " | ".join(str(c) for c in row), flush=True)
            kl_norms = [v for e in grad.get("nav2d", []) for k in e.get("norma_grad_kl", []) for v in k.values()]
            max_kl_grad = max(kl_norms) if kl_norms else None
            if max_kl_grad is not None:
                print(f"[H4] Control ||grad KL(theta)|| max = {max_kl_grad:.2e} (esperado ~0)", flush=True)
            save_fig(gradient_figure(grad), out, "fig_e1_gradientes_pytorch")
            resumen["gradientes"] = {"control_dif_positiva": grad["control_dif_positiva"],
                                     "faltantes": grad.get("faltantes", []),
                                     "max_norma_grad_kl": max_kl_grad,
                                     "resumen": grad_structured, "tabla": grad_rows}

        checks = controls(sin_summary, nav_summary, args.smoke)
        resumen["controles"] = checks
        save_json(out / "e1_resumen.json", resumen)
        if any(not c["ok"] for c in checks):
            raise SystemExit("Control 1 fallido: ver eval.log")
        print(json.dumps({"salida": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
