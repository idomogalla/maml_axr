"""Figures in the style of the paper (Fig. 2, 6 and 7) drawn from the output of the authors' own code.

The authors' repository has no plotting code: test() (main.py:165-213) only saves the MSE of every
task and step (.pkl -> mse_k*.npy, scripts/run_oficial_tf1.py). Names end in _tf1 (only the authors'
code, drawn with the same functions as our *_pytorch figures of scripts/eval_sinusoid.py) or in
_comparativa (authors' code next to our port):

1. Curves, Fig. 6 style (no Docker), from mse_k*.npy of every Docker run; our port from errors.npz
   (key oficial_k*). Same 600 tasks per K in both.
   fig_s1_curvas_oficial_tf1 (same figure as fig_s1_curvas_oficial_pytorch);
   fig_s1_curvas_comparativa (mean, as the paper) and fig_s1_curvas_mediana_comparativa (median per
   task, ours), one line per run.
2. Qualitative, Fig. 2 and 7 style (with --predecir, needs Docker): the authors' trained model, built
   and adapted with their MAML class (scripts/tf1/predecir_oficial.py, Repositorio Paper/maml-master/ mounted
   read-only), on the SAME tasks and support points as our fig_s1_cualitativo_pytorch /
   fig_s1_muestras_pytorch (qualitative_tasks() in src/maml/sinusoid_eval.py, taken from
   results/01_sinusoides/S1-MAML/seed<corrida>/metrics.json). Each task is adapted only with its own K, as in the
   paper. Predictions are saved in results/01_sinusoides/oficial_tf1/<spec>/corrida<n>/predicciones.json; the
   figures are drawn from them. The run folder is always mounted at /out: the TensorFlow checkpoint
   file stores that absolute path.
   fig_s1_cualitativo_tf1, fig_s1_muestras_tf1; fig_s1_cualitativo_comparativa,
   fig_s1_muestras_k{5,10}_comparativa.

    uv run python scripts/figuras_oficial_tf1.py               # curves + qualitative if already predicted
    uv run python scripts/figuras_oficial_tf1.py --predecir    # first runs the predictions in Docker
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maml.common import load_config  # noqa: E402
from maml.sinusoid_eval import median_with_diverged, official_interval  # noqa: E402
from maml.sinusoid_report import TF1 as SUFFIX_TF1  # noqa: E402
from maml.sinusoid_report import (COMPARATIVA, FIG6_STEPS, INK, METHODS, QUALITATIVE_COLUMNS, TABLE2,  # noqa: E402
                                  TABLE2_STEPS, Y_TOP, _curves, _qualitative, _save, fig7_rows, linear_axis,
                                  out_of_scale_y, plt, qualitative_figure, qualitative_title)

IMAGE = "tensorflow/tensorflow:1.15.5-py3"
OFFICIAL = Path("Repositorio Paper") / "maml-master"
TF1 = Path("results") / "01_sinusoides" / "oficial_tf1"
OURS = Path("results") / "01_sinusoides"
SPECS = ("S1-MAML", "S1-FOMAML", "S1-PRE", "S1-ORACLE")
QUALITATIVE_SPECS = ("S1-MAML", "S1-FOMAML", "S1-PRE")  # Fig. 2 and 7: MAML and pretrained (+ FOMAML, ours)
KS = (5, 10, 20)
SOURCES = {"autores": "Código de los autores (TF1, Docker)", "nuestra": "Traducción del trabajo (PyTorch)"}


def official_runs(spec):
    """{"autores": [600x11 per corrida], "nuestra": [600x11 per seed]} for each K."""
    out = {"autores": {}, "nuestra": {}}
    for k in KS:
        out["autores"][k] = [np.load(f).astype(np.float64)
                             for f in sorted((TF1 / spec).glob(f"corrida*/mse_k{k}.npy"))]
        out["nuestra"][k] = [np.load(f)[f"oficial_k{k}"].astype(np.float64)
                             for f in sorted((OURS / spec).glob("seed*/errors.npz"))]
    return out


def curves(path, statistic, name):
    """Rows: authors' code / our port. Columns: K. One thin line per run (corrida or seed), so the
    spread between runs is visible; the paper shows one run per method."""
    data = {spec: official_runs(spec) for spec in SPECS}
    fig, axes = plt.subplots(2, len(KS), figsize=(2.9 * len(KS) + .8, 6.4), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    steps = np.arange(FIG6_STEPS)
    for row, source in enumerate(SOURCES):
        for col, k in enumerate(KS):
            ax = axes[row, col]
            for spec in SPECS:
                label, color, marker, style = METHODS[spec]
                for i, mses in enumerate(data[spec][source][k]):
                    with np.errstate(invalid="ignore", over="ignore"):
                        values = statistic(mses[:, :FIG6_STEPS], axis=0)
                    shown = np.where(np.isfinite(values) & (values <= Y_TOP), values, np.nan)
                    ax.plot(steps, shown, style, color=color, marker=marker, markersize=3, lw=1.1, alpha=.85,
                            label=label if i == 0 else None)
                    out = ~(np.isfinite(values) & (values <= Y_TOP))
                    if out.any():
                        ax.plot(steps[out], np.full(out.sum(), out_of_scale_y(spec)), "^", color=color, markersize=5)
            if k == 5 and statistic is np.mean:
                for spec, values in TABLE2.items():
                    shown = [(s, v) for s, v in zip(TABLE2_STEPS, values, strict=True) if s < FIG6_STEPS]
                    ax.plot(*zip(*shown), "D", mfc="white", mec=METHODS[spec][1], mew=1.4, markersize=6,
                            linestyle="none", label=f"{METHODS[spec][0]} (paper, Tabla 2)")
            ax.set(xticks=steps)
            linear_axis(ax)
            if row == 0:
                ax.set_title(f"K = {k}")
        axes[row, 0].set_ylabel(f"{SOURCES[source]}\nMSE ({'media' if statistic is np.mean else 'mediana'} de 600 tareas)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=INK, marker="^", linestyle="none"))
    labels.append(f"Fuera de escala: > {Y_TOP:g} o infinito (franja gris)")
    fig.legend(handles, labels, loc="outside lower center", ncol=4, title="Pasos de gradiente en test (eje x)")
    fig.suptitle("Una línea por corrida (autores) o semilla (trabajo); protocolo oficial, mismas 600 tareas", fontsize=9)
    _save(fig, path, name, COMPARATIVA)


def tf1_curves(path):
    """fig_s1_curvas_oficial_tf1: the same function and summary as fig_s1_curvas_oficial_pytorch
    (per-task mean over the runs, ±1.96σ/√600)."""
    summary = {}
    for spec in SPECS:
        runs = official_runs(spec)["autores"]
        with np.errstate(invalid="ignore", over="ignore"):
            summary[spec] = {"mse": {k: {"official": official_interval(np.mean(runs[k], axis=0))} for k in KS}}
    _curves(path, summary, list(KS), log=False, name="fig_s1_curvas_oficial", official=True, suffix=SUFFIX_TF1)
    for k in KS:  # one image per K, as Fig. 6 (three images) and Fig. 3 (= the K = 10 one)
        _curves(path, summary, [k], log=False, name=f"fig_s1_curvas_oficial_k{k}", official=True, suffix=SUFFIX_TF1)


def docker_predict(spec, corrida, tasks):
    run_dir = TF1 / spec / f"corrida{corrida}"
    [checkpoint_dir] = (run_dir / "logs").iterdir()
    alphas = load_config(spec)["evaluation"]["alpha_by_k"]
    entrada = {"grid": tasks["grid"], "alpha_by_k": {str(k): alphas[k] for k in (5, 10)},
               "tasks": [{**{key: t[key] for key in ("name", "level", "amplitude", "phase", "x", "y")},
                          "ks": [int(k) for k in t["predictions"]]} for t in tasks["tasks"]]}
    (run_dir / "predicciones_entrada.json").write_text(json.dumps(entrada), encoding="utf-8")
    extra = Path(__file__).resolve().parent / "tf1"
    args = ["--datasource=sinusoid", "--norm=None", "--entrada=/out/predicciones_entrada.json",
            "--salida=/out/predicciones.json", f"--checkpoint_dir=/out/logs/{checkpoint_dir.name}"]
    if spec == "S1-ORACLE":
        args.append("--baseline=oracle")
    command = ["docker", "run", "--rm", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONUNBUFFERED=1",
               "-v", f"{OFFICIAL.resolve()}:/maml:ro", "-v", f"{extra}:/extra:ro", "-v", f"{run_dir.resolve()}:/out",
               IMAGE, "python", "/extra/predecir_oficial.py", *args]
    print(f"{spec} corrida {corrida}: prediciendo con el modelo de los autores", flush=True)
    process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (run_dir / "predicciones.log").write_text("$ " + " ".join(command) + "\n" + process.stdout + process.stderr,
                                              encoding="utf-8")
    if process.returncode:
        raise SystemExit(f"docker devolvio {process.returncode}; ver {run_dir / 'predicciones.log'}")


def check_predictions(spec, corrida, ours_tasks):
    """Sanity check of the driver's output: the same tasks and K as ours, steps 0..10 on the grid, and,
    except for the oracle (its input includes amplitude and phase), the prediction before adapting
    (step 0) is the same function for every task, because it only depends on the trained weights."""
    pred = json.loads((TF1 / spec / f"corrida{corrida}" / "predicciones.json").read_text(encoding="utf-8"))
    expected = {t["name"]: sorted(t["predictions"]) for t in ours_tasks["tasks"]}
    got = {t["name"]: sorted(t["predictions"]) for t in pred["tasks"]}
    assert got == expected, f"{spec}: tareas o K distintos de los nuestros; correr con --predecir"
    n = len(pred["grid"])
    steps0 = []
    for task in pred["tasks"]:
        for k, curve in task["predictions"].items():
            assert sorted(curve, key=int) == [str(i) for i in range(11)] and all(len(c) == n for c in curve.values())
            steps0.append(curve["0"])
    if spec != "S1-ORACLE":
        assert np.allclose(steps0, steps0[0], atol=1e-5), f"{spec}: el paso 0 depende de la tarea"
    return pred


def qualitative(path, corrida):
    specs = sorted({spec for spec, _ in QUALITATIVE_COLUMNS})
    pred = {spec: json.loads((TF1 / spec / f"corrida{corrida}" / "predicciones.json").read_text(encoding="utf-8"))
            for spec in specs}
    ours = {spec: json.loads((OURS / spec / f"seed{corrida}" / "metrics.json").read_text(encoding="utf-8"))
            ["qualitative"] for spec in specs}
    data = {"autores": pred, "nuestra": ours}
    by_name = {(source, spec): {t["name"]: t for t in data[source][spec]["tasks"]} for source in SOURCES for spec in specs}
    grid = np.asarray(ours["S1-MAML"]["grid"])
    tag = {"autores": f"autores (corrida {corrida})", "nuestra": f"trabajo (semilla {corrida})"}

    def cell(source, name, spec, k, title=None):
        alpha = data[source][spec]["alpha_by_k"][str(k)]
        return by_name[source, spec][name], spec, k, title or qualitative_title(spec, k, alpha)

    # Fig. 2: one row per code, the columns of the paper (+ FOMAML), the same two tasks in both rows.
    qualitative_figure(path, grid, [[cell(source, f"fig2_k{k}", spec, k) for spec, k in QUALITATIVE_COLUMNS]
                                    for source in SOURCES], "fig_s1_cualitativo", COMPARATIVA,
                       row_labels=[f"{tag[s]}\ny" for s in SOURCES],
                       suptitle="Fig. 2: mismas tareas y mismos puntos en las dos filas")

    # Fig. 7, one image per K: the 6 rows of the paper; each method with the authors' code next to ours.
    for k in (5, 10):
        cols = [(spec, source) for spec in ("S1-MAML", "S1-PRE", "S1-FOMAML") for source in SOURCES]
        cells = [[cell(source, f"fig7_{row}_k{k}", spec, k,
                       f"{qualitative_title(spec, k, data[source][spec]['alpha_by_k'][str(k)])}\n{tag[source]}")
                  for spec, source in cols] for row in fig7_rows(ours["S1-MAML"])]
        qualitative_figure(path, grid, cells, f"fig_s1_muestras_k{k}", COMPARATIVA,
                           suptitle=f"Fig. 7, columnas K = {k}: mismas tareas y mismos puntos en los dos códigos")

    # Only the authors' code, drawn exactly like fig_s1_cualitativo_pytorch / fig_s1_muestras_pytorch.
    _qualitative(path, {spec: [{"qualitative": pred[spec]}] for spec in specs}, suffix=SUFFIX_TF1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--predecir", action="store_true", help="correr las predicciones en Docker antes de dibujar")
    parser.add_argument("--corrida", type=int, default=0, help="corrida de los autores y semilla nuestra a dibujar")
    parser.add_argument("--salida", type=Path, default=Path("figures") / "01_sinusoides")
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    tf1_curves(args.salida)
    curves(args.salida, np.mean, "fig_s1_curvas")
    curves(args.salida, median_with_diverged, "fig_s1_curvas_mediana")
    print("Curvas: fig_s1_curvas_oficial_tf1, fig_s1_curvas_oficial_k{5,10,20}_tf1, fig_s1_curvas_comparativa, fig_s1_curvas_mediana_comparativa")

    tasks = json.loads((OURS / "S1-MAML" / f"seed{args.corrida}" / "metrics.json").read_text(encoding="utf-8"))["qualitative"]
    if args.predecir:
        subprocess.run(["docker", "pull", "-q", IMAGE], check=True)
        for spec in SPECS:
            docker_predict(spec, args.corrida, tasks)
    if all((TF1 / spec / f"corrida{args.corrida}" / "predicciones.json").is_file() for spec in QUALITATIVE_SPECS):
        for spec in QUALITATIVE_SPECS:
            check_predictions(spec, args.corrida, tasks)
        qualitative(args.salida, args.corrida)
        print("Cualitativas: fig_s1_cualitativo_tf1, fig_s1_muestras_tf1, fig_s1_cualitativo_comparativa, "
              "fig_s1_muestras_k5_comparativa, fig_s1_muestras_k10_comparativa")
    else:
        print("Faltan predicciones.json: correr con --predecir para las figuras cualitativas")


if __name__ == "__main__":
    main()
