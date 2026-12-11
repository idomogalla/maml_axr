"""Compare the Omniglot runs with Table 1 of the paper. Only numbers: no pass/fail.

Reads results/04_omniglot/O1-*/seed<N>/ (metrics.json, errors.npz) and writes, under figures/04_omniglot/
(figures/smoke/04_omniglot/ with --smoke): tab_o1.csv / tab_o1.tex (Table 1 rows: paper vs ours at the paper's test step),
o1_resumen.json (all steps), fig_o1_curvas_pytorch.{pdf,png} (accuracy vs test steps 0-10, paper value
as a marker) and fig_o1_entrenamiento_pytorch.{pdf,png}; appends a summary to eval_omniglot.log.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from maml.common import log_to_file, save_json  # noqa: E402
from maml.omniglot import official_interval  # noqa: E402

EXPERIMENT = "04_omniglot"
SPECS = ("O1-5w1s", "O1-5w5s", "O1-20w1s", "O1-20w5s", "O1-5w1s-fc", "O1-5w5s-fc")
LABELS = {"O1-5w1s": "5 clases, 1 ej.", "O1-5w5s": "5 clases, 5 ej.", "O1-20w1s": "20 clases, 1 ej.",
          "O1-20w5s": "20 clases, 5 ej.", "O1-5w1s-fc": "5 clases, 1 ej. (sin conv)",
          "O1-5w5s-fc": "5 clases, 5 ej. (sin conv)"}


def load_runs(root):
    runs = {}
    for spec in SPECS:
        for path in sorted((root / spec).glob("seed*")):
            metrics_file = path / "metrics.json"
            if not metrics_file.is_file():
                continue
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            if "test" not in metrics:
                continue
            with np.load(path / "errors.npz") as data:
                accuracy = data["accuracy"]
            runs.setdefault(spec, []).append({"path": path, "metrics": metrics, "accuracy": accuracy})
    return runs


def summarize(runs):
    rows = []
    for spec, items in runs.items():
        for item in items:
            m = item["metrics"]
            test = official_interval(item["accuracy"])
            step = m["paper_step"]
            ours, ci = 100 * test["mean"][step], 100 * test["ci95"][step]
            paper, paper_ci = m["paper"]["accuracy"], m["paper"]["ci95"]
            rows.append({"spec": spec, "seed": item["path"].name, "paso": step, "paper": paper,
                         "paper_ic95": paper_ci, "nuestro": round(ours, 2), "nuestro_ic95": round(ci, 2),
                         "diferencia": round(ours - paper, 2),
                         "paper_dentro_del_ic": abs(ours - paper) <= ci,
                         "ics_se_solapan": abs(ours - paper) <= ci + paper_ci,
                         "por_paso": [round(100 * v, 2) for v in test["mean"]],
                         "ms_por_iteracion": 1e3 * (m["performance"]["seconds_per_iteration"] or float("nan")),
                         "sesiones": m["performance"].get("sessions")})
    return rows


def write_tables(out, rows):
    fields = ["spec", "seed", "paso", "paper", "paper_ic95", "nuestro", "nuestro_ic95", "diferencia",
              "paper_dentro_del_ic", "ics_se_solapan"]
    with open(out / "tab_o1.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Configuración & Paso & Paper (Tabla 1) & Nuestro \\", r"\midrule"]
    for r in rows:
        lines.append(f"{LABELS[r['spec']]} & {r['paso']} & ${r['paper']:.1f} \\pm {r['paper_ic95']:.1f}\\%$ & "
                     f"${r['nuestro']:.1f} \\pm {r['nuestro_ic95']:.1f}\\%$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_o1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def figures(out, runs):
    specs = [s for s in SPECS if s in runs]
    if not specs:
        return
    cols = min(3, len(specs))
    rows_n = -(-len(specs) // cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.2 * rows_n), squeeze=False)
    for ax, spec in zip(axes.flat, specs):
        for item in runs[spec]:
            test = official_interval(item["accuracy"])
            mean, ci = 100 * np.array(test["mean"]), 100 * np.array(test["ci95"])
            steps = np.arange(len(mean))
            ax.plot(steps, mean, marker="o", ms=3, label=f"nuestro ({item['path'].name})")
            ax.fill_between(steps, mean - ci, mean + ci, alpha=0.2)
            m = item["metrics"]
        ax.errorbar([m["paper_step"]], [m["paper"]["accuracy"]], yerr=[m["paper"]["ci95"]], fmt="D",
                    color="black", label="paper (Tabla 1)")
        ax.set_title(LABELS[spec])
        ax.set_xlabel("pasos de gradiente en test")
        ax.set_ylabel("precisión (%)")
        ax.set_ylim(max(0, ax.get_ylim()[0]), 100.5)
        ax.legend(fontsize=7)
    for ax in axes.flat[len(specs):]:
        ax.axis("off")
    fig.tight_layout()
    _save(fig, out, "fig_o1_curvas_pytorch")

    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.2 * rows_n), squeeze=False)
    for ax, spec in zip(axes.flat, specs):
        for item in runs[spec]:
            curve = item["metrics"]["training_curve"]
            val = item["metrics"]["validation_curve"]
            ax.plot([c["iteration"] for c in curve], [100 * c["post_accuracy"] for c in curve], lw=0.8,
                    label="entrenamiento, después de adaptar")
            ax.plot([v["iteration"] for v in val], [100 * v["post_accuracy"] for v in val], lw=0.8,
                    label="validación, después de adaptar")
        ax.set_title(LABELS[spec])
        ax.set_xlabel("iteración")
        ax.set_ylabel("precisión (%)")
        ax.legend(fontsize=7)
    for ax in axes.flat[len(specs):]:
        ax.axis("off")
    fig.tight_layout()
    _save(fig, out, "fig_o1_entrenamiento_pytorch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = Path("results") / ("smoke" if args.smoke else "") / EXPERIMENT
    out = Path("figures") / ("smoke" if args.smoke else "") / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    with log_to_file(out / "eval_omniglot.log", append=True):
        runs = load_runs(root)
        missing = [s for s in SPECS if s not in runs]
        rows = summarize(runs)
        print("Omniglot contra la Tabla 1 (precisión media en las 600 tareas de test, IC 95% = 1.96*desvío/raíz(600)):")
        for r in rows:
            print(f"  {LABELS[r['spec']]:28s} paso {r['paso']}: nuestro {r['nuestro']:.2f} ± {r['nuestro_ic95']:.2f}% "
                  f"| paper {r['paper']} ± {r['paper_ic95']}% | diferencia {r['diferencia']:+.2f} "
                  f"| paper dentro de nuestro IC: {'sí' if r['paper_dentro_del_ic'] else 'no'} "
                  f"| {r['ms_por_iteracion']:.1f} ms/it, {r['sesiones']} sesión(es)")
            print(f"      por paso 0-10: {r['por_paso']}")
        if missing:
            print(f"  Sin resultados: {', '.join(missing)}")
        write_tables(out, rows)
        save_json(out / "o1_resumen.json", {"filas": rows, "faltan": missing})
        figures(out, runs)
    print(out)


if __name__ == "__main__":
    main()
