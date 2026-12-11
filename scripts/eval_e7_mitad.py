"""Experiment E7: support points in one half, does MAML infer the other?
Evaluation only, no training.

    uv run python scripts/eval_e7_mitad.py [--smoke] [--device cuda]   # PyTorch (S1-* models) + report
    uv run python scripts/eval_e7_mitad.py --tf1 [--smoke]              # authors' code in Docker + report
    uv run python scripts/eval_e7_mitad.py --solo-reporte [--smoke]     # only tables and figures

Conditions (configs/E7-MITAD.yaml), all on the same 1 000 S1 grid tasks (A, phase): "derecha" (support
in [0, 5], HALF_SEED = 2018), "izquierda" (support in [-5, 0], same generator, drawn after "derecha") and "todo"
(the very x of the S1 grid, seed 1234). K = 5 and 10 (nested), steps 0..10, test alpha of S1. The
error is measured on the 100-point grid of [-5, 5], split into izq (x < 0, 50 points), der (x > 0, 50 points)
and todo (whole grid).

Reads only the models it evaluates: results/01_sinusoides/<spec>/seed<N>/{config.yaml, model.pt} and, with
--tf1, the authors' checkpoints (results/01_sinusoides/oficial_tf1/<spec>/corrida<N>/, mounted at /out:ro).
The report reads only the files of this experiment (results/03_experimentos/E7/).
Output: results/03_experimentos/E7/{pytorch/<spec>/seed<N>, tf1/<spec>/corrida<N>}/{errores.npz, metrics.json,
eval.log}; tables and figures in figures/03_experimentos/E7/ (smoke: results/smoke/... and figures/smoke/...).
"""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maml.experiment_sinusoid import (HALF_SEED, S1_ROOT, e7_condition_tasks, curve_summary,  # noqa: E402
                                    evaluate_tasks, load_s1_model, measure_batch, overfit_stats, paired_ratio,
                                    paired_task_difference, percentile_with_diverged, run_folder, step_cell)
from maml.common import environment, get_device, load_config, log_to_file, save_json  # noqa: E402
from maml.sinusoid_eval import _evaluate_grid, median_with_diverged  # noqa: E402
from maml.sinusoid_report import METHODS, plt  # noqa: E402  (also sets the Agg backend and the style)

CONFIG = Path("configs") / "E7-MITAD.yaml"
IMAGE = "tensorflow/tensorflow:1.15.5-py3"
OFFICIAL = Path("Repositorio Paper") / "maml-master"
TF1_RUNS = S1_ROOT / "oficial_tf1"
CONDITIONS = ("derecha", "izquierda", "todo")
HALVES = ("derecha", "izquierda")
REGIONS = ("izq", "der", "todo")
# measuring region of each label in each condition
LABELS = {"derecha": {"sin_puntos": "izq", "con_puntos": "der"},
          "izquierda": {"sin_puntos": "der", "con_puntos": "izq"},
          "todo": {"izq": "izq", "der": "der", "todo": "todo"}}
COND_LABEL = {"derecha": "Derecha", "izquierda": "Izquierda", "todo": "Todo"}
CODE_LABEL = {"pytorch": "PyTorch", "tf1": "autores (TF1)"}
REGION_TEXT = {"izq": "[-5, 0]", "der": "[0, 5]", "todo": "[-5, 5]"}


def check_config(cfg):
    """The config must mirror the experiment design: if someone edits it, the run stops before evaluating."""
    assert cfg["specs"] == ["S1-MAML", "S1-FOMAML", "S1-PRE"], "specs distintas del diseño de E7"
    assert cfg["tasks"] == {"count": 1000, "base_points": 20, "seed": 1234}, "tasks distinto del diseño de E7"
    assert cfg["half_points"] == 10 and cfg["half_seed"] == HALF_SEED, "half_points o half_seed distinto del diseño de E7"
    assert cfg["conditions"] == {"derecha": [0.0, 5.0], "izquierda": [-5.0, 0.0], "todo": [-5.0, 5.0]}
    assert cfg["grid"] == [-5.0, 5.0, 100] and cfg["ks"] == [5, 10] and cfg["steps"] == 10
    assert cfg["diverge_mse"] == 100.0 and cfg["summary_steps"] == [0, 1, 5, 10]
    assert cfg["ratio_steps"] == [1, 5, 10] and cfg["pair_steps"] == [0, 1, 5, 10] and cfg["overfit_steps"] == [1, 10]


def grid_and_regions(cfg, device):
    lo, hi, n = cfg["grid"]
    grid = torch.linspace(lo, hi, int(n), device=device).reshape(1, -1, 1)
    flat = grid[0, :, 0]
    return grid, {"izq": flat < 0, "der": flat > 0, "todo": None}


def condition_tasks(cfg, task_cfg, count):
    return e7_condition_tasks(task_cfg, count, cfg["tasks"]["base_points"], cfg["half_points"], cfg["tasks"]["seed"],
                              cfg["half_seed"])


def task_arrays(tasks, grid):
    arrays = {"amplitud": tasks["todo"].amplitude.flatten().numpy(), "fase": tasks["todo"].phase.flatten().numpy(),
              "grid": grid.flatten().cpu().numpy()}
    arrays.update({f"{cond}_x": tasks[cond].x[..., 0].numpy() for cond in CONDITIONS})
    return arrays


def store(arrays, cond, k, mse, energy):
    for region in REGIONS:
        arrays[f"{cond}_k{k}_{region}_mse"] = mse[region]
        arrays[f"energia_{region}"] = energy[region]  # depends only on (A, phase): equal in every condition


def step0_control(arrays, cfg):
    """Before adapting, the MSE of each region is the same in the 3 conditions and for both K (bit for bit)."""
    same = {region: all(np.array_equal(arrays[f"{c}_k{k}_{region}_mse"][:, 0],
                                       arrays[f"todo_k{cfg['ks'][0]}_{region}_mse"][:, 0])
                        for c in CONDITIONS for k in cfg["ks"]) for region in REGIONS}
    return {"regiones": same, "ok": bool(all(same.values()))}


# ------------------------------------------------------------------------------------------------- PyTorch


def evaluate_pytorch(cfg, spec, seed, s1_root, device, count):
    """The 3 conditions and both K for one S1 model. Returns (arrays for errores.npz, metrics)."""
    model, _ = load_s1_model(spec, seed, device, s1_root)
    s1 = load_config(spec)  # the test protocol of S1 (alpha_by_k, task ranges), never the run's copy
    tasks = condition_tasks(cfg, s1["task"], count)
    grid, regions = grid_and_regions(cfg, device)
    arrays, timing = task_arrays(tasks, grid), {}
    for cond in CONDITIONS:
        for k in cfg["ks"]:
            start = time.perf_counter()
            alphas = [s1["evaluation"]["alpha_by_k"][k]] * cfg["steps"]
            result = evaluate_tasks(model, tasks[cond], grid, k, alphas, regions, device=device)
            timing[f"{cond}_k{k}"] = time.perf_counter() - start
            store(arrays, cond, k, result["mse"], result["energy"])
    return arrays, {"pasos": cfg["steps"], "alpha_by_k": {str(k): s1["evaluation"]["alpha_by_k"][k] for k in cfg["ks"]},
                    "segundos": timing, "control_spec01": control_spec01(model, s1, device, count, cfg, arrays),
                    "control_paso0": step0_control(arrays, cfg)}


def control_spec01(model, s1, device, count, cfg, arrays):
    """"Todo" on the whole grid must equal the S1 grid protocol (_evaluate_grid) exactly: same model, tasks,
    supports, alpha and grid. Computed here from the model (no file of results/ is read)."""
    config = {**s1, "evaluation": {**s1["evaluation"], "tasks": count}}
    errors, tasks, _ = _evaluate_grid(model, config, device, torch.Generator().manual_seed(s1["evaluation"]["seed"]))
    same_tasks = (np.array_equal(tasks.amplitude.flatten().numpy(), arrays["amplitud"])
                  and np.array_equal(tasks.phase.flatten().numpy(), arrays["fase"])
                  and np.array_equal(tasks.x[..., 0].numpy(), arrays["todo_x"]))
    same_mse = {str(k): bool(np.array_equal(errors[k][:, :cfg["steps"] + 1], arrays[f"todo_k{k}_todo_mse"],
                                            equal_nan=True)) for k in cfg["ks"]}
    return {"tareas_iguales": bool(same_tasks), "mse_iguales": same_mse,
            "ok": bool(same_tasks and all(same_mse.values()))}


# ----------------------------------------------------------------------------------------------- TF1 (Docker)


def evaluate_tf1(cfg, spec, corrida, count, log):
    """The authors' trained model through scripts/tf1/predecir_oficial.py, one Docker call per condition (both K
    in the same call: no "ks" per task, nested supports x[:K]).

    The run folder is mounted read-only at /out (the checkpoint file stores /out/...). The large
    JSON of predictions lives only in a TemporaryDirectory mounted at /io; only compact arrays are kept.
    """
    run_dir = (TF1_RUNS / spec / f"corrida{corrida}").resolve()
    [checkpoint_dir] = (run_dir / "logs").iterdir()
    s1 = load_config(spec)
    alpha_by_k = {str(k): s1["evaluation"]["alpha_by_k"][k] for k in cfg["ks"]}
    extra = Path(__file__).resolve().parent / "tf1"
    tasks = condition_tasks(cfg, s1["task"], count)
    grid, regions = grid_and_regions(cfg, torch.device("cpu"))
    arrays, timing, step0 = task_arrays(tasks, grid), {}, {}
    targets = tasks["todo"].targets(grid.expand(count, -1, -1))
    for cond in CONDITIONS:
        part = tasks[cond]
        y = part.targets(part.x)
        entrada = {"grid": grid.flatten().tolist(), "alpha_by_k": alpha_by_k,
                   "tasks": [{"name": str(i), "level": 3, "amplitude": float(part.amplitude[i]),
                              "phase": float(part.phase[i]), "x": part.x[i, :, 0].tolist(), "y": y[i, :, 0].tolist()}
                             for i in range(count)]}
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="e7_tf1_") as io:
            (Path(io) / "entrada.json").write_text(json.dumps(entrada), encoding="utf-8")
            command = ["docker", "run", "--rm", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONUNBUFFERED=1",
                       "-v", f"{OFFICIAL.resolve()}:/maml:ro", "-v", f"{extra}:/extra:ro",
                       "-v", f"{run_dir}:/out:ro", "-v", f"{Path(io).resolve()}:/io",
                       IMAGE, "python", "/extra/predecir_oficial.py", "--datasource=sinusoid", "--norm=None",
                       "--entrada=/io/entrada.json", "--salida=/io/salida.json",
                       f"--checkpoint_dir=/out/logs/{checkpoint_dir.name}"]
            print(f"{spec} corrida {corrida} {cond}: Docker ({count} tareas)", flush=True)
            process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
            log.write("$ " + " ".join(command) + "\n" + process.stdout + process.stderr + "\n")
            if process.returncode:
                raise SystemExit(f"docker devolvio {process.returncode}:\n{process.stderr[-3000:]}")
            salida = json.loads((Path(io) / "salida.json").read_text(encoding="utf-8"))
        timing[cond] = time.perf_counter() - start
        for k in cfg["ks"]:
            predictions = np.asarray([[t["predictions"][str(k)][str(s)] for s in range(cfg["steps"] + 1)]
                                      for t in salida["tasks"]], dtype=np.float32)  # tasks x steps x G
            check_tf1(spec, cond, k, predictions, len(entrada["grid"]))
            step0[f"{cond}_k{k}"] = predictions[0, 0]
            curve = [torch.from_numpy(predictions[:, s, :, None]) for s in range(predictions.shape[1])]
            measured, _ = measure_batch(curve, targets, regions)
            store(arrays, cond, k, {r: m for r, (m, _) in measured.items()}, {r: e for r, (_, e) in measured.items()})
    reference = step0[f"todo_k{cfg['ks'][0]}"]
    diff = max(float(np.abs(v - reference).max()) for v in step0.values())
    assert diff <= 1e-5, f"{spec} corrida {corrida}: el paso 0 cambia entre condiciones o K ({diff:.2e})"
    return arrays, {"pasos": cfg["steps"], "alpha_by_k": alpha_by_k, "segundos": timing,
                    "checkpoint": checkpoint_dir.name,
                    "control_paso0": {"max_dif_prediccion": diff, "atol": 1e-5, "ok": True}}


def check_tf1(spec, cond, k, predictions, grid_points):
    """As figuras_oficial_tf1.check_predictions: 11 steps on the whole grid, and step 0 (before adapting) is
    the same function for every task, because it only depends on the trained weights."""
    assert predictions.shape[1:] == (11, grid_points), f"{spec} {cond} K={k}: forma {predictions.shape}"
    assert np.allclose(predictions[:, 0], predictions[0, 0], atol=1e-5), f"{spec} {cond}: paso 0 depende de la tarea"


# ------------------------------------------------------------------------------------------------ statistics


def cell_stats(get, cfg, cond, k, label, pair_get=None):
    """Every statistic of the experiment for one (condition, K, region label). `get(key)` returns an array
    (one run or the pooled runs); `pair_get[spec](key)` the same for the methods it is paired with."""
    region = LABELS[cond][label]
    mse, energy = get(f"{cond}_k{k}_{region}_mse"), get(f"energia_{region}")
    item = curve_summary(mse, energy, cfg["summary_steps"], floor=cfg["diverge_mse"], factor=0.0)
    item["region"] = region
    item["celdas"] = [step_cell(mse, s, cfg["diverge_mse"]) for s in cfg["summary_steps"]]
    item["mediana_por_paso"] = median_with_diverged(mse, axis=0).tolist()
    item["sobreajuste"] = overfit_stats(mse, *cfg["overfit_steps"])
    if cond in HALVES:  # same task, same half, same step: "half condition / todo"
        todo = get(f"todo_k{k}_{region}_mse")
        cells = [paired_ratio(mse[:, s], todo[:, s]) for s in cfg["ratio_steps"]]
        item["cociente_todo"] = {"pasos": cfg["ratio_steps"], "mediana": [c[0] for c in cells],
                                 "ambas_divergen": [c[1] for c in cells], "solo_mitad_diverge": [c[2] for c in cells]}
    if pair_get:
        item["diferencias"] = {other: [paired_task_difference(mse, g(f"{cond}_k{k}_{region}_mse"), s)
                                       for s in cfg["pair_steps"]] for other, g in pair_get.items()}
    return item


def run_summary(arrays, cfg):
    """Per (condition, K, label) for one run, without the paired differences (they need the other methods)."""
    get = lambda key: arrays[key]
    return {f"{cond}_k{k}_{label}": cell_stats(get, cfg, cond, k, label)
            for cond in CONDITIONS for k in cfg["ks"] for label in LABELS[cond]}


def print_run(name, summary, controls):
    for key, control in controls.items():
        print(f"  {key}: {'OK' if control['ok'] else 'DISTINTO'} {control}", flush=True)
    for key, item in summary.items():
        if key.startswith("todo") and not key.endswith("todo"):
            continue
        med = " / ".join(fmt(v, 3) for v in item["mse_mediana"])
        ratio = item.get("cociente_todo")
        tail = f" | /todo {' / '.join(fmt(v, 3) for v in ratio['mediana'])}" if ratio else ""
        print(f"  {name} {key:<24} MSE mediana (pasos {item['pasos']}) {med} | mejoran 0-10 "
              f"{item['mejoran_0_a_ultimo']:.3f}{tail} | divergen {item['tareas_divergen_escala']}", flush=True)


def write_run(folder, arrays, metrics):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "errores.npz", **arrays)
    save_json(folder / "metrics.json", metrics)


# ------------------------------------------------------------------------------------------------- report


def load_runs(root):
    """{code: {spec: {run name: (npz dict, metrics)}}} from this experiment's own folders."""
    out = {}
    for code in ("pytorch", "tf1"):
        for folder in sorted((root / code).glob("S1-*/*")):
            if not (folder / "errores.npz").is_file():
                continue
            with np.load(folder / "errores.npz") as data:
                arrays = {key: data[key] for key in data.files}
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            out.setdefault(code, {}).setdefault(folder.parent.name, {})[folder.name] = (arrays, metrics)
    return out


def pooled_getter(spec_runs, names):
    """Concatenate one array over the runs `names` (in that order: the runs share tasks and supports, so the
    result has 3 x 1 000 (task, run) pairs; the methods are paired run i with run i)."""
    return lambda key: np.concatenate([spec_runs[name][0][key] for name in names])


def report(cfg, root, figures, smoke):
    runs = load_runs(root)
    if not runs:
        print(f"No hay corridas en {root}", flush=True)
        return
    figures.mkdir(parents=True, exist_ok=True)
    resumen = {"smoke": smoke, "HALF_SEED": HALF_SEED, "config": cfg, "controles": {}, "codigos": {}}
    csv_rows, tex_rows = [], []
    for code, specs in runs.items():
        counts = {(spec, name): len(a["amplitud"]) for spec, sr in specs.items() for name, (a, _) in sr.items()}
        if len(set(counts.values())) > 1:
            print(f"AVISO [{code}]: corridas con distinta cantidad de tareas en {root / code}: {counts}", flush=True)
        present = [s for s in cfg["specs"] if s in specs]
        for spec in present:
            for name, (_, metrics) in specs[spec].items():
                for control in ("control_spec01", "control_paso0"):
                    if control in metrics:
                        resumen["controles"][f"{code}/{spec}/{name}/{control}"] = bool(metrics[control]["ok"])
        for spec in present:
            names = sorted(specs[spec])
            # run i is paired with run i of the other method; pooled only if both have exactly the same runs
            partners = [b for a, b in cfg["pairs"] if a == spec and b in specs]
            pooled_pairs = {b: pooled_getter(specs[b], names) for b in partners if sorted(specs[b]) == names}
            for b in partners:
                if b not in pooled_pairs:
                    print(f"AVISO [{code}]: {spec} y {b} no tienen las mismas corridas; sin diferencia agrupada",
                          flush=True)
            for cond in CONDITIONS:
                for k in cfg["ks"]:
                    for label in LABELS[cond]:
                        item = {"todas": cell_stats(pooled_getter(specs[spec], names), cfg, cond, k, label,
                                                    pooled_pairs or None)}
                        item["todas"]["corridas"] = names
                        for name in names:
                            single = {b: pooled_getter(specs[b], [name]) for b in partners if name in specs[b]}
                            item[name] = cell_stats(pooled_getter(specs[spec], [name]), cfg, cond, k, label,
                                                    single or None)
                        key = f"{cond}_k{k}_{label}"
                        resumen["codigos"].setdefault(code, {}).setdefault(spec, {})[key] = item
                        for run_name, stats in item.items():
                            csv_rows += table_rows(code, run_name, spec, k, cond, label, stats, cfg)
        for cond in HALVES:
            for k in cfg["ks"]:
                for spec in present:
                    tex_rows.append(tex_row(code, cond, k, spec,
                                            resumen["codigos"][code][spec][f"{cond}_k{k}_sin_puntos"]["todas"], cfg))
    write_csv(figures / "tab_e7_mitad.csv", csv_rows)
    write_tex(figures / "tab_e7_mitad.tex", tex_rows, cfg)
    for code in runs:
        half_figure(figures, {code: runs[code]}, cfg, code)
        curves_figure(figures, runs[code], cfg, code)
    if {"pytorch", "tf1"} <= set(runs):
        half_figure(figures, runs, cfg, "comparativa")
    save_json(figures / "e7_resumen.json", resumen)
    print_report(resumen, cfg)


CSV_HEADER = ["codigo", "corrida", "metodo", "k", "condicion", "region", "x_region", "paso", "n", "texto",
              "mse_media", "mse_mediana", "mse_p10", "mse_p90", "rel_mediana", "rel_p10", "rel_p90", "rel_media",
              "divergen_paso", "no_finitas_paso", "cociente_todo_mediana", "cociente_ambas_divergen",
              "cociente_solo_mitad_diverge", "dif_maml_pre_mediana", "maml_mejor_que_pre", "ambas_divergen_pre",
              "dif_maml_fomaml_mediana", "maml_mejor_que_fomaml", "ambas_divergen_fomaml", "mejoran_0_a_10",
              "empeoran_1_a_10", "razon_mediana_10_sobre_1", "tareas_divergen_1_10", "tareas_no_finitas",
              "tareas_subida_10pc", "tareas_rebote_2x"]


def fmt(value, digits=4):
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    value = float(value)
    if np.isinf(value):
        return "-inf" if value < 0 else "inf"
    return "nan" if np.isnan(value) else f"{value:.{digits}g}"


def _difference(stats, other, step):
    cells = stats.get("diferencias", {}).get(other)
    if not cells:
        return ["", "", ""]
    c = next(c for c in cells if c["paso"] == step) if step in [c["paso"] for c in cells] else None
    return [fmt(c["mediana_diferencia"]), fmt(c["fraccion_a_mejor"]), c["ambas_divergen"]] if c else ["", "", ""]


def table_rows(code, run_name, spec, k, cond, label, stats, cfg):
    rows = []
    last = cfg["summary_steps"][-1]
    for i, step in enumerate(stats["pasos"]):
        ratio = stats.get("cociente_todo")
        r = ratio["pasos"].index(step) if ratio and step in ratio["pasos"] else None
        st = stats.get("estabilidad", {})
        end = step == last
        rows.append([code, run_name, spec, k, cond, label, REGION_TEXT[stats["region"]], step, stats["n"],
                     stats["celdas"][i]["texto"]] + [fmt(stats[key][i]) for key in (
            "mse_media", "mse_mediana", "mse_p10", "mse_p90", "rel_mediana", "rel_p10", "rel_p90", "rel_media")] + [
            stats["divergen_escala"][i], stats["no_finitas"][i],
            fmt(ratio["mediana"][r]) if r is not None else "", ratio["ambas_divergen"][r] if r is not None else "",
            ratio["solo_mitad_diverge"][r] if r is not None else ""]
            + _difference(stats, "S1-PRE", step) + _difference(stats, "S1-FOMAML", step) + [
            fmt(stats["mejoran_0_a_ultimo"]) if end else "",
            fmt(stats["sobreajuste"]["fraccion_empeora"]) if end else "",
            fmt(stats["sobreajuste"]["razon_mediana"]) if end else "",
            stats["tareas_divergen_escala"] if end else "", st.get("tasks_non_finite", "") if end else "",
            st.get("tasks_with_increase", "") if end else "", st.get("tasks_rebound_2x", "") if end else ""])
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)


def _tex(text):
    """A number in math mode (minus signs, infinity and exponents stay pdflatex-safe)."""
    return "$" + text.replace("inf", r"\infty") + "$"


def tex_row(code, cond, k, spec, stats, cfg):
    """Compact row (all runs pooled), half without points: median MSE at steps 0 and 10, relative MSE median
    at step 10, fraction that improves 0 -> 10, ratio "without points / todo" at step 10, MAML - PRE at step 10
    and tasks that diverge (steps 1-10)."""
    last = cfg["summary_steps"][-1]
    i0, i10 = stats["pasos"].index(0), stats["pasos"].index(last)
    ratio = stats["cociente_todo"]
    diff = stats.get("diferencias", {}).get("S1-PRE")
    diff = next((c for c in diff if c["paso"] == last), None) if diff else None
    return [CODE_LABEL[code], COND_LABEL[cond], str(k), METHODS[spec][0],
            _tex(fmt(stats["mse_mediana"][i0], 3)), _tex(fmt(stats["mse_mediana"][i10], 3)),
            _tex(fmt(stats["rel_mediana"][i10], 3)), f"{100 * stats['mejoran_0_a_ultimo']:.1f}" + r"\%",
            _tex(fmt(ratio["mediana"][ratio["pasos"].index(last)], 3)),
            _tex(fmt(diff["mediana_diferencia"], 3)) if diff and diff["mediana_diferencia"] is not None else "--",
            f"{stats['tareas_divergen_escala']}/{stats['n']}"]


def write_tex(path, rows, cfg):
    last = cfg["summary_steps"][-1]
    header = ["Código", "Condición", "$K$", "Método", "MSE med. paso 0", f"MSE med. paso {last}",
              f"rel. paso {last}", f"mejoran 0--{last}", f"sin puntos / todo paso {last}",
              f"MAML $-$ PRE paso {last}", "divergen (1--10)"]
    lines = [r"\begin{tabular}{llll" + "r" * (len(header) - 4) + "}", r"\toprule", " & ".join(header) + r" \\",
             r"\midrule"] + [" & ".join(row) + r" \\" for row in rows] + [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save(fig, figures, name):
    for ext in ("pdf", "png"):
        fig.savefig(figures / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _spread(values):
    """(median, p10, p90) per task, NaN counted as diverged (+inf)."""
    return (float(median_with_diverged(values)), float(percentile_with_diverged(values, 10)),
            float(percentile_with_diverged(values, 90)))


def half_figure(figures, runs_by_code, cfg, name):
    """Per K (rows) and half condition (columns): distribution over tasks (median, p10-p90) of the MSE in the
    half without points at steps 0 and 10, per method, with "todo" in that same half (step 10) as reference.
    Values that diverge (+inf) are drawn as a triangle at the top border, never dropped."""
    codes = list(runs_by_code)
    last = cfg["steps"]
    series = [(code, kind) for code in codes for kind in ("paso0", "paso_ultimo", "todo")]
    width = .8 / len(series)
    fig, axes = plt.subplots(len(cfg["ks"]), len(HALVES), figsize=(5.6 * len(HALVES) + 1.5 * (len(codes) - 1),
                                                                    3.6 * len(cfg["ks"])), squeeze=False)
    for r, k in enumerate(cfg["ks"]):
        for c, cond in enumerate(HALVES):
            ax = axes[r, c]
            region = LABELS[cond]["sin_puntos"]
            points, notes = [], []
            for m, spec in enumerate(cfg["specs"]):
                label, color, _, _ = METHODS[spec]
                for s, (code, kind) in enumerate(series):
                    spec_runs = runs_by_code[code].get(spec)
                    if not spec_runs:
                        continue
                    get = pooled_getter(spec_runs, sorted(spec_runs))
                    source = "todo" if kind == "todo" else cond
                    mse = get(f"{source}_k{k}_{region}_mse")
                    step = 0 if kind == "paso0" else last
                    med, p10, p90 = _spread(mse[:, step])
                    points.append((m - .4 + width * (s + .5), med, p10, p90, color, code, kind))
                    if kind == "paso_ultimo":
                        raw = np.where(np.isnan(mse), np.inf, mse)
                        improve = float(np.mean(raw[:, last] < raw[:, 0]))
                        div = int((raw[:, 1:] > cfg["diverge_mse"]).any(axis=1).sum())
                        notes.append((m - .4 + width * (s + .5), f"{100 * improve:.0f}%\ndiv {div}", color))
            finite = [v for p in points for v in p[1:4] if np.isfinite(v) and v > 0]
            normal = [v for v in finite if v <= cfg["diverge_mse"]]
            data_top = max(normal or finite)
            has_cap = any((not np.isfinite(v)) or v > cfg["diverge_mse"] for p in points for v in p[1:4])
            cap = max(data_top * 1.8, cfg["diverge_mse"]) if has_cap else data_top * 2
            bottom = min(finite) / 3
            top = cap * 4.5 if has_cap else data_top * 8
            for x, med, p10, p90, color, code, kind in points:
                hollow = kind == "paso0"
                marker = "D" if kind == "todo" else ("o" if code == "pytorch" else "s")
                face = "white" if hollow else ("#bbbbbb" if kind == "todo" else color)
                hi_capped = (not np.isfinite(p90)) or p90 > cap
                med_capped = (not np.isfinite(med)) or med > cap
                hi = cap if hi_capped else p90
                lo = cap if ((not np.isfinite(p10)) or p10 > cap) else max(p10, bottom)
                ax.plot([x, x], [lo, hi], color=color, lw=1.4, alpha=.8)
                if hi_capped:
                    ax.plot(x, cap, marker="^", color=color, ms=6)
                y = cap if med_capped else med
                ax.plot(x, y, marker="^" if med_capped else marker, mfc=face, mec=color, color=color, ms=6,
                        mew=1.3, ls="none")
            for x, text, color in notes:
                ax.text(x, top / 1.15, text, ha="center", va="top", fontsize=6, color=color)
            ax.set_yscale("log")
            ax.set_ylim(bottom, top)
            ax.set_xticks(range(len(cfg["specs"])))
            ax.set_xticklabels([METHODS[s][0] for s in cfg["specs"]])
            ax.set_title(f"{COND_LABEL[cond]} (puntos en {REGION_TEXT[LABELS[cond]['con_puntos']]}), K = {k}: "
                         f"MSE en {REGION_TEXT[region]}", fontsize=9)
            if c == 0:
                ax.set_ylabel("MSE por tarea (mediana, p10-p90)")
    base_marker = "s" if codes == ["tf1"] else "o"
    handles = [plt.Line2D([], [], marker=base_marker, mfc="white", mec="#444444", ls="none",
                          label="paso 0 (sin adaptar)"),
               plt.Line2D([], [], marker=base_marker, mfc="#444444", mec="#444444", ls="none", label=f"paso {last}"),
               plt.Line2D([], [], marker="D", mfc="#bbbbbb", mec="#444444", ls="none",
                          label=f"Todo (puntos en [-5, 5]), misma mitad, paso {last}"),
               plt.Line2D([], [], marker="^", color="#444444", ls="none",
                          label=f"diverge (+inf o > {cfg['diverge_mse']:g})")]
    if len(codes) > 1:
        handles += [plt.Line2D([], [], marker="o", color="#444444", ls="none", label="PyTorch"),
                    plt.Line2D([], [], marker="s", color="#444444", ls="none", label="autores (TF1)")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(.5, -.05), fontsize=8)
    where = " y ".join(CODE_LABEL[c] for c in codes)
    fig.suptitle(f"E7: MSE en la mitad sin puntos, {where}; todas las corridas juntas. Texto: % de tareas que "
                 f"mejoran del paso 0 al {last} y tareas que divergen (MSE > {cfg['diverge_mse']:g}, pasos 1-{last})",
                 fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, 1))
    save(fig, figures, f"fig_e7_mitad_{name}")


def curves_figure(figures, specs, cfg, code):
    """2 rows (K) x 2 columns (Derecha, Izquierda): median per task of the MSE vs steps, per method, in the half
    without points, in the half with points and with "todo" in the half without points. Thick: all runs pooled;
    thin: each run."""
    styles = {"sin_puntos": ("-", "sin puntos"), "con_puntos": ("--", "con puntos"), "todo": (":", "Todo, en la mitad sin puntos")}
    fig, axes = plt.subplots(len(cfg["ks"]), len(HALVES), figsize=(11, 7.2), sharex=True, squeeze=False)
    for r, k in enumerate(cfg["ks"]):
        for c, cond in enumerate(HALVES):
            ax = axes[r, c]
            for spec in [s for s in cfg["specs"] if s in specs]:
                label, color, marker, _ = METHODS[spec]
                spec_runs = specs[spec]
                for kind, (ls, kind_label) in styles.items():
                    region = LABELS[cond]["sin_puntos" if kind == "todo" else kind]
                    key = f"{'todo' if kind == 'todo' else cond}_k{k}_{region}_mse"
                    for name in sorted(spec_runs):
                        median = median_with_diverged(spec_runs[name][0][key], axis=0)
                        ax.plot(np.where(np.isfinite(median), median, np.nan), color=color, lw=.6, alpha=.3, ls=ls)
                    median = median_with_diverged(pooled_getter(spec_runs, sorted(spec_runs))(key), axis=0)
                    ax.plot(np.where(np.isfinite(median), median, np.nan), color=color, ls=ls, lw=1.6,
                            marker=marker, ms=3, label=f"{label}, {kind_label}")
            ax.set_yscale("log")
            ax.set_title(f"{COND_LABEL[cond]} (puntos en {REGION_TEXT[LABELS[cond]['con_puntos']]}), K = {k}", fontsize=9)
            if c == 0:
                ax.set_ylabel("MSE (mediana por tarea)")
            if r == len(cfg["ks"]) - 1:
                ax.set_xlabel("pasos de gradiente")
            ax.set_xticks(range(0, cfg["steps"] + 1, 2))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.08), fontsize=8)
    fig.suptitle(f"E7: MSE por mitad — {CODE_LABEL[code]}; línea gruesa: todas las corridas juntas, finas: cada "
                 f"corrida", fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, 1))
    save(fig, figures, f"fig_e7_curvas_{code}")


def print_report(resumen, cfg):
    bad = [name for name, ok in resumen["controles"].items() if not ok]
    print(f"\nControles (spec 01 y paso 0): {len(resumen['controles']) - len(bad)}/{len(resumen['controles'])} OK"
          + (f"; DISTINTOS: {bad}" if bad else ""), flush=True)
    last = cfg["summary_steps"][-1]
    for code, specs in resumen["codigos"].items():
        print(f"\n[{CODE_LABEL[code]}] mitad sin puntos, todas las corridas juntas: MSE mediana pasos "
              f"{cfg['summary_steps']} | rel. paso {last} | mejoran 0-{last} | sin/todo pasos {cfg['ratio_steps']} | "
              f"MAML-PRE paso {last} | divergen 1-{last}", flush=True)
        for spec, cells in specs.items():
            for key, item in cells.items():
                if not key.endswith("sin_puntos"):
                    continue
                s = item["todas"]
                med = " / ".join(fmt(v, 3) for v in s["mse_mediana"])
                ratio = " / ".join(fmt(v, 3) for v in s["cociente_todo"]["mediana"])
                diff = s.get("diferencias", {}).get("S1-PRE")
                diff = fmt(next(c for c in diff if c["paso"] == last)["mediana_diferencia"], 3) if diff else "-"
                print(f"  {METHODS[spec][0]:<13} {key:<24} {med:<30} rel {fmt(s['rel_mediana'][-1], 3):<7} "
                      f"mejoran {s['mejoran_0_a_ultimo']:.3f}  sin/todo {ratio:<20} MAML-PRE {diff:<8} "
                      f"divergen {s['tareas_divergen_escala']}/{s['n']}", flush=True)


# --------------------------------------------------------------------------------------------------- main


def s1_root_for(spec, seed, smoke):
    """In smoke, the real models if they are there, else the smoke models of run_sinusoid.py --smoke."""
    if smoke and not (run_folder(spec, seed) / "model.pt").is_file():
        return S1_ROOT / "smoke"
    return S1_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--smoke", action="store_true", help="20 tareas, semilla/corrida 0")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--tf1", action="store_true", help="evaluar el código de los autores en Docker")
    parser.add_argument("--solo-reporte", action="store_true", help="solo tablas y figuras")
    parser.add_argument("--specs", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, help="semillas (PyTorch) o corridas (TF1)")
    parser.add_argument("--tareas", type=int, help="cantidad de tareas (solo para medir costos; por defecto la del config)")
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    check_config(cfg)
    if args.specs:
        invalid = [s for s in args.specs if s not in cfg["specs"]]
        if invalid:
            parser.error(f"Specs no válidas para E7: {invalid} (permitidas: {cfg['specs']})")
    seeds = args.seeds or ([0] if args.smoke else cfg["seeds"])
    count = args.tareas or (cfg["smoke_tasks"] if args.smoke else cfg["tasks"]["count"])
    root = Path("results") / ("smoke" if args.smoke else "") / "03_experimentos" / "E7"
    figures = Path("figures") / ("smoke" if args.smoke else "") / "03_experimentos" / "E7"
    figures.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    with log_to_file(figures / "eval.log", append=True):
        if not args.solo_reporte and not args.tf1:
            for spec in args.specs or cfg["specs"]:
                for seed in seeds:
                    folder = root / "pytorch" / spec / f"seed{seed}"
                    folder.mkdir(parents=True, exist_ok=True)
                    with log_to_file(folder / "eval.log"):
                        s1_root = s1_root_for(spec, seed, args.smoke)
                        print(f"{spec} semilla {seed}: modelo {run_folder(spec, seed, s1_root) / 'model.pt'} "
                              f"({device}, {count} tareas)", flush=True)
                        start = time.perf_counter()
                        arrays, info = evaluate_pytorch(cfg, spec, seed, s1_root, device, count)
                        summary = run_summary(arrays, cfg)
                        print_run(spec, summary, {"control_spec01": info["control_spec01"],
                                                  "control_paso0": info["control_paso0"]})
                        info.update(spec=spec, semilla=seed, tareas=count, smoke=args.smoke,
                                    modelo=str(run_folder(spec, seed, s1_root) / "model.pt"),
                                    segundos_total=time.perf_counter() - start, config=cfg,
                                    resumen=summary, env=environment(device))
                        write_run(folder, arrays, info)
        if args.tf1 and not args.solo_reporte:
            subprocess.run(["docker", "pull", "-q", IMAGE], check=True)
            for spec in args.specs or cfg["specs"]:
                for corrida in seeds:
                    folder = root / "tf1" / spec / f"corrida{corrida}"
                    folder.mkdir(parents=True, exist_ok=True)
                    with open(folder / "eval.log", "w", encoding="utf-8") as log:
                        start = time.perf_counter()
                        arrays, info = evaluate_tf1(cfg, spec, corrida, count, log)
                        summary = run_summary(arrays, cfg)
                        info.update(spec=spec, corrida=corrida, tareas=count, smoke=args.smoke,
                                    segundos_total=time.perf_counter() - start, config=cfg, resumen=summary,
                                    env=environment(torch.device("cpu")))
                        log.write(f"segundos: {info['segundos']} (total {info['segundos_total']:.1f})\n")
                    print_run(f"{spec} corrida {corrida}", summary, {"control_paso0": info["control_paso0"]})
                    print(f"  {spec} corrida {corrida}: {info['segundos_total']:.1f} s", flush=True)
                    write_run(folder, arrays, info)
        report(cfg, root, figures, args.smoke)
    print(figures)


if __name__ == "__main__":
    main()
