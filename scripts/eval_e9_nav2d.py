"""Tables and figures of experiment E9: Nav2D with 100 iterations and the official code parameters.

    uv run python scripts/eval_e9_nav2d.py [--smoke]

Reads results/03_experimentos/E9/ (E9-N2-100IT, E9-N2-COD) and results/02_nav2d/ (N2-MAML, N2-PRE,
N2-RANDOM, N2-ORACLE) and writes tables and Fig.-4-style plots to figures/03_experimentos/E9/.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from maml.common import log_to_file
from maml.nav2d_report import (FIG_STEPS, GOAL_FIG4, TABLE4, _rows, _save, bootstrap_band, ci95, load_runs,
                               published_all, returns_figure, write_table)

E9_SPECS = ["E9-N2-100IT", "E9-N2-COD"]
N2_REFS = ["N2-MAML", "N2-PRE", "N2-RANDOM", "N2-ORACLE"]


def _model_stds(root, spec, seed):
    ckpt_path = Path(root) / spec / f"seed{seed}" / "model.pt"
    if not ckpt_path.exists():
        return {}
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    out = {}
    for key in ("best", "last"):
        if ckpt.get(key) is not None and "log_std" in ckpt[key]:
            out[key] = ckpt[key]["log_std"].exp().tolist()
    return out


def _trajectories_e9(e9_runs, n2_runs, spec, seed):
    panels = [(spec, e9_runs.get(spec, []), ["dodgerblue", "darkblue"], "upper right"),
              ("N2-PRE", n2_runs.get("N2-PRE", []), ["limegreen", "darkgreen"], "lower left")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, (title, rs, colors, loc) in zip(axes, panels):
        run = next((r for r in rs if r["seed"] == seed), None)
        if run is not None and len(run["path"]) > 3:
            for step, style, color in ((0, ":", colors[0]), (3, "-", colors[1])):
                points = run["path"][step][: run["path_length"][step]]
                ax.plot(points[:, 0], points[:, 1], style, color=color, lw=2)
        ax.plot(*GOAL_FIG4, "r*", markersize=22, markeredgewidth=0)
        ax.set_title(title, fontsize=18)
        ax.legend(["pre-update", "3 steps", "goal position"], fontsize=13, loc=loc)
        ax.set_xlim([-0.5, 0.3])
        ax.set_ylim([-0.2, 0.6])
    fig.suptitle(f"{spec}, semilla {seed}", fontsize=10, color="#555555", x=0.99, ha="right")
    fig.tight_layout()
    return fig


def _maml_comparison_figure(e9_runs, n2_runs, published):
    fig, ax = plt.subplots(figsize=(8, 6))
    series = [
        ("Paper / icml_maml.pkl", published["MAML"].T[:, :FIG_STEPS], "#111111", "--", "x"),
        ("N2-MAML (500 it, α=0.1)", _rows(n2_runs, "N2-MAML"), "g", ":", "o"),
        ("E9-N2-100IT (100 it, α=0.1)", _rows(e9_runs, "E9-N2-100IT"), "#0284c7", "-", "s"),
        ("E9-N2-COD (100 it, α=0.5, código)", _rows(e9_runs, "E9-N2-COD"), "#d97706", "-", "D"),
    ]
    for label, rows, color, ls, marker in series:
        if rows is None:
            continue
        rows = rows[:, :FIG_STEPS]
        steps = np.arange(rows.shape[1])
        low, high = bootstrap_band(rows)
        ax.fill_between(steps, low, high, color=color, alpha=0.15, lw=0)
        ax.plot(steps, rows.mean(0), linestyle=ls, marker=marker, color=color, label=label, lw=2, markersize=8)
    ax.set_yscale("symlog", linthresh=2)
    ax.set_ylim([-100, -2.0])
    ax.set_xticks(np.arange(FIG_STEPS))
    ax.set_xlabel("number of gradient steps", fontsize=15)
    ax.set_ylabel("average return (log scale)", fontsize=15)
    ax.set_title("E9: MAML en Nav2D (−distancia), paper vs código", fontsize=15)
    ax.legend(loc="lower right", fontsize=11)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    prefix = Path("results") / ("smoke" if args.smoke else "")
    e9_root = prefix / "03_experimentos" / "E9"
    n2_root = prefix / "02_nav2d"
    out = Path("figures") / ("smoke" if args.smoke else "") / "03_experimentos" / "E9"
    out.mkdir(parents=True, exist_ok=True)
    seeds = [0] if args.smoke else [0, 1, 2]

    with log_to_file(out / "eval.log"):
        e9_runs = load_runs(e9_root, E9_SPECS)
        n2_runs = load_runs(n2_root, N2_REFS)
        published = published_all()

        rows = [
            {"fila": "Paper, Tabla 4 (MAML)", "valores": TABLE4["MAML"], "ic": None},
            {"fila": "Datos publicados (icml_point_results_maml.pkl)",
             "valores": published["MAML"][:FIG_STEPS].mean(1).tolist(), "ic": None},
        ]
        summary = {"tabla4": TABLE4, "corridas": {}}
        for src_root, runs_dict, specs in ((n2_root, n2_runs, ["N2-MAML", "N2-PRE"]),
                                           (e9_root, e9_runs, E9_SPECS)):
            for spec in specs:
                for run in runs_dict.get(spec, []):
                    pg = run["per_goal"][:FIG_STEPS]
                    stds = _model_stds(src_root, spec, run["seed"])
                    rows.append({"fila": f"{spec} semilla {run['seed']} ({run['label']})",
                                 "valores": pg.mean(1).tolist(), "ic": ci95(pg).tolist()})
                    entry = {
                        "semilla": run["seed"], "modelo_evaluado": run["label"],
                        "mejor_iteracion": run["metrics"].get("best_iteration"),
                        "media_por_paso": run["per_goal"].mean(1).tolist(),
                        "ic95": ci95(run["per_goal"]).tolist(),
                        "media_por_paso_alternativo": (run["per_goal_alt"].mean(1).tolist()
                                                       if "per_goal_alt" in run else None),
                        "std_modelos": stds,
                        "segundos_por_iteracion": run["metrics"].get("seconds_per_iteration"),
                        "rechazos_trpo": run["metrics"].get("trpo_rejections"),
                    }
                    summary["corridas"].setdefault(spec, []).append(entry)
                    line = " / ".join(f"{m:.2f} ± {c:.2f}" for m, c in zip(entry["media_por_paso"], entry["ic95"]))
                    std_sel = stds.get(run["label"])
                    std_txt = f" | std={[round(x, 3) for x in std_sel]}" if std_sel else ""
                    print(f"{spec:<12} s{run['seed']} ({run['label']:<4}, best_it={entry['mejor_iteracion']}): "
                          f"{line}{std_txt}")

        write_table(out, rows)
        (out / "tab_n1.csv").replace(out / "tab_e9.csv")
        (out / "tab_n1.tex").replace(out / "tab_e9.tex")
        (out / "e9_resumen.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float),
                                             encoding="utf-8")

        for spec, tag in (("E9-N2-100IT", "100it"), ("E9-N2-COD", "cod")):
            maml_rows = _rows(e9_runs, spec)
            if maml_rows is None:
                continue
            curves = {"MAML": maml_rows}
            for m in ("PRE", "RANDOM", "ORACLE"):
                if (r := _rows(n2_runs, f"N2-{m}")) is not None:
                    curves[m] = r
            note = f"{spec} (media 3 semillas) vs N2-PRE / N2-RANDOM / N2-ORACLE; banda bootstrap 68%."
            _save(returns_figure(curves, f"point robot, 2d navigation ({spec})", [-100, -2.0], 2, note),
                  out, f"fig_e9_retorno_pasos_{tag}_pytorch")
            for seed in seeds:
                if any(r["seed"] == seed for r in e9_runs.get(spec, [])):
                    suffix = "" if seed == seeds[0] else f"_semilla{seed}"
                    _save(_trajectories_e9(e9_runs, n2_runs, spec, seed),
                          out, f"fig_e9_trayectorias_{tag}{suffix}_pytorch")

        _save(_maml_comparison_figure(e9_runs, n2_runs, published), out, "fig_e9_comparativa_maml_pytorch")
        print(json.dumps({"salida": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
