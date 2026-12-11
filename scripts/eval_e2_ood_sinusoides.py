"""Experiment E2: sinusoids out of distribution. Evaluation only, no training.

    uv run python scripts/eval_e2_ood_sinusoides.py [--smoke] [--device cuda]   # PyTorch (S1-* models) + report
    uv run python scripts/eval_e2_ood_sinusoides.py --tf1 [--smoke]              # authors' code in Docker + report
    uv run python scripts/eval_e2_ood_sinusoides.py --solo-reporte [--smoke]     # only tables and figures

Variants (configs/E2-OOD.yaml), one change at a time, paired task by task with ID (same generator as the
S1 grid): ID, E2a (A ~ U[5, 10]), E2b (phase ~ U[pi, 2pi]) and E2c (same tasks as ID, error measured on
200 points in [-10, 10], split into |x| <= 5 and |x| > 5). K = 5 and 10, steps 0..10 (S1-ORACLE: step 0).

Reads only the models it evaluates: results/01_sinusoides/<spec>/seed<N>/{config.yaml, model.pt} and, with
--tf1, the authors' checkpoints (results/01_sinusoides/oficial_tf1/<spec>/corrida<N>/, mounted at /out:ro).
The report reads only the files of this experiment (results/03_experimentos/E2/).
Output: results/03_experimentos/E2/{pytorch/<spec>/seed<N>, tf1/<spec>/corrida<N>}/{errores.npz, metrics.json,
eval.log}; tables and figures in figures/03_experimentos/E2/ (smoke: results/smoke/... and figures/smoke/...).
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
from maml.experiment_sinusoid import (S1_ROOT, curve_summary, evaluate_tasks, load_s1_model,  # noqa: E402
                                    measure_batch, paired_ratio, relative_mse, run_folder, variant_tasks)
from maml.common import environment, get_device, load_config, log_to_file, save_json  # noqa: E402
from maml.sinusoid_eval import _evaluate_grid, median_with_diverged  # noqa: E402
from maml.sinusoid_report import METHODS, plt  # noqa: E402  (also sets the Agg backend and the style)

CONFIG = Path("configs") / "E2-OOD.yaml"
IMAGE = "tensorflow/tensorflow:1.15.5-py3"
OFFICIAL = Path("Repositorio Paper") / "maml-master"
TF1_RUNS = S1_ROOT / "oficial_tf1"
SMOKE_TASKS = 20
VARIANTS = ("ID", "E2a", "E2b", "E2c")
ROWS = ("ID", "E2a", "E2b", "E2c_dentro", "E2c_fuera")  # measuring regions reported as rows
ROW_LABEL = {"ID": "ID", "E2a": "E2a (A en [5, 10])", "E2b": "E2b (fase en [pi, 2pi])",
             "E2c_dentro": "E2c, |x| <= 5", "E2c_fuera": "E2c, |x| > 5"}
EXAMPLE_TITLE = {"ID": "ID", "E2a": "E2a (A en [5, 10])", "E2b": "E2b (fase en [pi, 2pi])",
                 "E2c": "E2c (x en [-10, 10])"}
CODE_LABEL = {"pytorch": "PyTorch", "tf1": "autores (TF1)"}


def row_names(variant):
    return ("E2c_dentro", "E2c_fuera") if variant == "E2c" else (variant,)


def grid_and_regions(vcfg, device):
    lo, hi, n = vcfg["grid"]
    grid = torch.linspace(lo, hi, int(n), device=device).reshape(1, -1, 1)
    if "regions" not in vcfg:
        return grid, {"todo": None}
    inside = grid[0, :, 0].abs() <= vcfg["regions"]["dentro"]
    return grid, {"dentro": inside, "fuera": ~inside}


def region_rows(variant, regions):
    """{row name: region name}."""
    return dict(zip(row_names(variant), regions, strict=True))


# ------------------------------------------------------------------------------------------------- PyTorch


def evaluate_pytorch(cfg, spec, seed, s1_root, device, count):
    """Every variant and K for one S1 model. Returns (arrays for errores.npz, metrics)."""
    model, run_cfg = load_s1_model(spec, seed, device, s1_root)
    s1 = load_config(spec)  # the test protocol of S1 (alpha_by_k, task ranges), never the run's copy
    oracle = run_cfg["model"].get("oracle", False)
    steps = cfg["oracle_steps"] if oracle else cfg["steps"]
    profile_steps = [s for s in cfg["profile_steps"] if s <= steps]
    arrays, timing = {}, {}
    for variant in VARIANTS:
        vcfg = cfg["variants"][variant]
        tasks = variant_tasks(s1["task"], vcfg, count, cfg["tasks"]["points"], cfg["tasks"]["seed"])
        grid, regions = grid_and_regions(vcfg, device)
        arrays.update({f"{variant}_amplitud": tasks.amplitude.flatten().numpy(),
                       f"{variant}_fase": tasks.phase.flatten().numpy(),
                       f"{variant}_x": tasks.x[..., 0].numpy(), f"{variant}_grid": grid.flatten().cpu().numpy()})
        for k in cfg["ks"]:
            start = time.perf_counter()
            alphas = [s1["evaluation"]["alpha_by_k"][k]] * steps
            result = evaluate_tasks(model, tasks, grid, k, alphas, regions, oracle=oracle,
                                    profile_steps=profile_steps, example=cfg["example_task"], device=device)
            timing[f"{variant}_k{k}"] = time.perf_counter() - start
            store_variant(arrays, variant, k, regions, result)
    control = control_spec01(model, s1, device, count, cfg, arrays, steps)
    return arrays, {"oracle": oracle, "pasos": steps, "alpha_by_k": {str(k): s1["evaluation"]["alpha_by_k"][k]
                                                                    for k in cfg["ks"]},
                    "segundos": timing, "control_spec01": control}


def store_variant(arrays, variant, k, regions, result):
    for row, region in region_rows(variant, regions).items():
        arrays[f"{row}_k{k}_mse"] = result["mse"][region]
        arrays[f"{row}_energia"] = result["energy"][region]
    for step, squared in result["profile"].items():
        if variant == "E2c":
            arrays[f"E2c_k{k}_perfil_paso{step}"] = median_with_diverged(squared, axis=0)
    arrays[f"{variant}_k{k}_ejemplo"] = result["example"]


def control_spec01(model, s1, device, count, cfg, arrays, steps):
    """ID must equal the S1 grid protocol (_evaluate_grid) exactly: same model, tasks, supports, alpha
    and grid. Computed here from the model (no file of results/ is read)."""
    config = {**s1, "evaluation": {**s1["evaluation"], "tasks": count}}
    errors, tasks, _ = _evaluate_grid(model, config, device, torch.Generator().manual_seed(s1["evaluation"]["seed"]))
    same_tasks = (np.array_equal(tasks.amplitude.flatten().numpy(), arrays["ID_amplitud"])
                  and np.array_equal(tasks.phase.flatten().numpy(), arrays["ID_fase"])
                  and np.array_equal(tasks.x[..., 0].numpy(), arrays["ID_x"]))
    same_mse = {str(k): bool(np.array_equal(errors[k][:, :steps + 1], arrays[f"ID_k{k}_mse"], equal_nan=True))
                for k in cfg["ks"]}
    return {"tareas_iguales": bool(same_tasks), "mse_iguales": same_mse,
            "ok": bool(same_tasks and all(same_mse.values()))}


# ----------------------------------------------------------------------------------------------- TF1 (Docker)


def evaluate_tf1(cfg, spec, corrida, count, log):
    """The authors' trained model through scripts/tf1/predecir_oficial.py, one Docker call per variant.

    The run folder is mounted read-only at /out (the checkpoint file stores /out/...). The large
    JSON of predictions lives only in a TemporaryDirectory mounted at /io; only compact arrays are kept.
    """
    if spec not in cfg["tf1_specs"]:
        raise SystemExit(f"{spec} no está habilitado para --tf1 (permitidos: {cfg['tf1_specs']})")
    run_dir = (TF1_RUNS / spec / f"corrida{corrida}").resolve()
    [checkpoint_dir] = (run_dir / "logs").iterdir()
    s1 = load_config(spec)
    alpha_by_k = {str(k): s1["evaluation"]["alpha_by_k"][k] for k in cfg["ks"]}
    extra = Path(__file__).resolve().parent / "tf1"
    arrays, timing = {}, {}
    for variant in VARIANTS:
        vcfg = cfg["variants"][variant]
        tasks = variant_tasks(s1["task"], vcfg, count, cfg["tasks"]["points"], cfg["tasks"]["seed"])
        grid, regions = grid_and_regions(vcfg, torch.device("cpu"))
        arrays.update({f"{variant}_amplitud": tasks.amplitude.flatten().numpy(),
                       f"{variant}_fase": tasks.phase.flatten().numpy(),
                       f"{variant}_x": tasks.x[..., 0].numpy(), f"{variant}_grid": grid.flatten().numpy()})
        y = tasks.targets(tasks.x)
        entrada = {"grid": grid.flatten().tolist(), "alpha_by_k": alpha_by_k,
                   "tasks": [{"name": str(i), "level": 3, "amplitude": float(tasks.amplitude[i]),
                              "phase": float(tasks.phase[i]), "x": tasks.x[i, :, 0].tolist(), "y": y[i, :, 0].tolist()}
                             for i in range(count)]}
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="e2_tf1_") as io:
            (Path(io) / "entrada.json").write_text(json.dumps(entrada), encoding="utf-8")
            command = ["docker", "run", "--rm", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONUNBUFFERED=1",
                       "-v", f"{OFFICIAL.resolve()}:/maml:ro", "-v", f"{extra}:/extra:ro",
                       "-v", f"{run_dir}:/out:ro", "-v", f"{Path(io).resolve()}:/io",
                       IMAGE, "python", "/extra/predecir_oficial.py", "--datasource=sinusoid", "--norm=None",
                       "--entrada=/io/entrada.json", "--salida=/io/salida.json",
                       f"--checkpoint_dir=/out/logs/{checkpoint_dir.name}"]
            print(f"{spec} corrida {corrida} {variant}: Docker ({count} tareas)", flush=True)
            process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
            log.write("$ " + " ".join(command) + "\n" + process.stdout + process.stderr + "\n")
            if process.returncode:
                raise SystemExit(f"docker devolvio {process.returncode}:\n{process.stderr[-3000:]}")
            salida = json.loads((Path(io) / "salida.json").read_text(encoding="utf-8"))
        timing[variant] = time.perf_counter() - start
        targets = tasks.targets(grid.expand(count, -1, -1))
        for k in cfg["ks"]:
            predictions = np.asarray([[t["predictions"][str(k)][str(s)] for s in range(cfg["steps"] + 1)]
                                      for t in salida["tasks"]], dtype=np.float32)  # tasks × steps × G
            check_tf1(spec, variant, k, predictions, len(entrada["grid"]))
            curve = [torch.from_numpy(predictions[:, s, :, None]) for s in range(predictions.shape[1])]
            measured, squared = measure_batch(curve, targets, regions)
            result = {"mse": {r: m for r, (m, _) in measured.items()},
                      "energy": {r: e for r, (_, e) in measured.items()},
                      "profile": {s: squared[s] for s in cfg["profile_steps"]},
                      "example": predictions[cfg["example_task"]]}
            store_variant(arrays, variant, k, regions, result)
    return arrays, {"oracle": False, "pasos": cfg["steps"], "alpha_by_k": alpha_by_k, "segundos": timing,
                    "checkpoint": f"{checkpoint_dir.name}"}


def check_tf1(spec, variant, k, predictions, grid_points):
    """As figuras_oficial_tf1.check_predictions: 11 steps on the whole grid, and step 0 (before adapting) is
    the same function for every task, because it only depends on the trained weights."""
    assert predictions.shape[1:] == (11, grid_points), f"{spec} {variant} K={k}: forma {predictions.shape}"
    assert np.allclose(predictions[:, 0], predictions[0, 0], atol=1e-5), f"{spec} {variant}: paso 0 depende de la tarea"


# --------------------------------------------------------------------------------------------- run summary


def _div_kwargs(cfg):
    div = cfg.get("divergence", {})
    return {"floor": div.get("floor", 100.0), "factor": div.get("energy_factor", 10.0)}


def run_summary(arrays, cfg, steps):
    """Per row and K: curve_summary at the summary steps, relative-MSE median per step and paired ratio."""
    summary_steps = [s for s in cfg["summary_steps"] if s <= steps]
    div_kw = _div_kwargs(cfg)
    out = {}
    for row in ROWS:
        for k in cfg["ks"]:
            mse, energy = arrays[f"{row}_k{k}_mse"], arrays[f"{row}_energia"]
            item = curve_summary(mse, energy, summary_steps, **div_kw)
            item["rel_mediana_por_paso"] = median_with_diverged(relative_mse(mse, energy), axis=0).tolist()
            if row != "ID":
                item["cociente_ood_id"] = ratio_cells(arrays, row, k, summary_steps)
            out[f"{row}_k{k}"] = item
    return out


def ratio_cells(arrays, row, k, steps, other=None):
    """Median of the per-task OOD / ID relative-MSE ratio at each step, with the divergence counts."""
    get = other or (lambda name: arrays[name])
    rel_ood = relative_mse(get(f"{row}_k{k}_mse"), get(f"{row}_energia"))
    rel_id = relative_mse(get(f"ID_k{k}_mse"), get("ID_energia"))
    cells = [paired_ratio(rel_ood[:, s], rel_id[:, s]) for s in steps]
    return {"mediana": [c[0] for c in cells], "ambas_divergen": [c[1] for c in cells],
            "solo_ood_diverge": [c[2] for c in cells]}


def print_run(name, summary, control=None):
    if control is not None:
        print(f"  control contra la spec 01 (_evaluate_grid): {'OK' if control['ok'] else 'DISTINTO'} {control}",
              flush=True)
    for key, item in summary.items():
        rel = " / ".join(f"{v:.3g}" for v in item["rel_mediana"])
        ratio = item.get("cociente_ood_id")
        tail = f" | cociente OOD/ID {' / '.join(f'{v:.3g}' for v in ratio['mediana'])}" if ratio else ""
        div = sum(item["divergen_escala"])
        print(f"  {name} {key:<16} MSE rel. mediana (pasos {item['pasos']}) {rel}{tail} | divergen {div}", flush=True)


def write_run(folder, arrays, metrics):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "errores.npz", **arrays)
    save_json(folder / "metrics.json", metrics)


# ------------------------------------------------------------------------------------------------- report


def load_runs(root):
    """{code: {spec: [(run name, npz dict, metrics)]}} from this experiment's own folders."""
    out = {}
    for code in ("pytorch", "tf1"):
        for folder in sorted((root / code).glob("S1-*/*")):
            if not (folder / "errores.npz").is_file():
                continue
            with np.load(folder / "errores.npz") as data:
                arrays = {key: data[key] for key in data.files}
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            out.setdefault(code, {}).setdefault(folder.parent.name, []).append((folder.name, arrays, metrics))
    return out


def pooled(runs, key):
    """Concatenate one array over the runs (seeds share the same tasks: 3 x 1 000 task-seed pairs)."""
    return np.concatenate([arrays[key] for _, arrays, _ in runs])


def report(cfg, root, figures, smoke):
    runs = load_runs(root)
    if not runs:
        print(f"No hay corridas en {root}", flush=True)
        return
    figures.mkdir(parents=True, exist_ok=True)
    resumen = {"smoke": smoke, "config": cfg, "controles": {}, "codigos": {}}
    div_kw = _div_kwargs(cfg)
    csv_rows, tex_rows = [], []
    for code, specs in runs.items():
        counts = {(spec, name): len(a["ID_energia"]) for spec, sruns in specs.items() for name, a, _ in sruns}
        if len(set(counts.values())) > 1:
            print(f"AVISO [{code}]: corridas con distinta cantidad de tareas en {root / code}: {counts}", flush=True)
        for spec in [s for s in cfg["specs"] if s in specs]:
            spec_runs = specs[spec]
            steps = spec_runs[0][2]["pasos"]
            resumen["controles"].update({f"{code}/{spec}/{name}": m["control_spec01"]["ok"]
                                         for name, _, m in spec_runs if "control_spec01" in m})
            summary_steps = [s for s in cfg["summary_steps"] if s <= steps]
            for k in cfg["ks"]:
                for row in ROWS:
                    mse, energy = pooled(spec_runs, f"{row}_k{k}_mse"), pooled(spec_runs, f"{row}_energia")
                    item = curve_summary(mse, energy, summary_steps, **div_kw)
                    item["corridas"] = [name for name, _, _ in spec_runs]
                    item["rel_mediana_por_corrida"] = [
                        curve_summary(a[f"{row}_k{k}_mse"], a[f"{row}_energia"], summary_steps, **div_kw)["rel_mediana"]
                        for _, a, _ in spec_runs]
                    if row != "ID":
                        item["cociente_ood_id"] = ratio_cells(None, row, k, summary_steps,
                                                              other=lambda name: pooled(spec_runs, name))
                    resumen["codigos"].setdefault(code, {}).setdefault(spec, {})[f"{row}_k{k}"] = item
                    csv_rows += table_rows(code, spec, k, row, item, cfg["summary_steps"])
                    tex_rows.append(tex_row(code, spec, k, row, item, cfg["summary_steps"]))
    write_csv(figures / "tab_e2_ood.csv", csv_rows)
    write_tex(figures / "tab_e2_ood.tex", tex_rows, cfg["summary_steps"])
    for code in runs:
        curves_figure(figures, runs[code], cfg, code)
    if "pytorch" in runs:
        profile_figure(figures, runs["pytorch"], cfg)
        examples_figure(figures, runs["pytorch"], cfg)
    save_json(figures / "e2_resumen.json", resumen)
    print_report(resumen, cfg)


CSV_HEADER = ["codigo", "metodo", "k", "variante", "paso", "n", "mse_media", "mse_mediana", "mse_p10", "mse_p90",
              "rel_mediana", "rel_p10", "rel_p90", "rel_media", "nmse_agregado", "cociente_ood_id_mediana",
              "ambas_divergen", "solo_ood_diverge", "divergen_escala", "no_finitas", "rel_mediana_por_corrida",
              "mejoran_0_a_10", "tareas_subida_10pc", "tareas_rebote_2x", "tareas_divergen_escala"]


def fmt(value, digits=4):
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    value = float(value)
    return "inf" if np.isinf(value) else "nan" if np.isnan(value) else f"{value:.{digits}g}"


def table_rows(code, spec, k, row, item, all_steps):
    rows = []
    for step in all_steps:
        head = [code, spec, k, row, step]
        if step not in item["pasos"]:  # S1-ORACLE: only step 0
            rows.append(head + ["—"] * (len(CSV_HEADER) - len(head)))
            continue
        i = item["pasos"].index(step)
        ratio = item.get("cociente_ood_id")
        last = step == all_steps[-1]
        st = item.get("estabilidad", {})
        rows.append(head + [item["n"]] + [fmt(item[key][i]) for key in (
            "mse_media", "mse_mediana", "mse_p10", "mse_p90", "rel_mediana", "rel_p10", "rel_p90", "rel_media",
            "nmse_agregado")] + [
            fmt(ratio["mediana"][i]) if ratio else "", ratio["ambas_divergen"][i] if ratio else "",
            ratio["solo_ood_diverge"][i] if ratio else "", item["divergen_escala"][i], item["no_finitas"][i],
            " / ".join(fmt(r[i], 3) for r in item["rel_mediana_por_corrida"]),
            fmt(item.get("mejoran_0_a_ultimo")) if last else "", st.get("tasks_with_increase", "") if last else "",
            st.get("tasks_rebound_2x", "") if last else "", item.get("tareas_divergen_escala", "") if last else ""])
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)


TEX_ROW = {"ID": "ID", "E2a": "E2a", "E2b": "E2b", "E2c_dentro": r"E2c, $|x|\le 5$", "E2c_fuera": r"E2c, $|x|>5$"}


def tex_row(code, spec, k, row, item, all_steps):
    """Compact row: relative-MSE median at the summary steps, NMSE and OOD/ID ratio at the last step,
    tasks over the scale-dependent threshold (steps 1-10)."""
    cells = []
    for step in all_steps:
        cells.append(fmt(item["rel_mediana"][item["pasos"].index(step)], 3) if step in item["pasos"] else "---")
    last = all_steps[-1]
    has_last = last in item["pasos"]
    i = item["pasos"].index(last) if has_last else 0
    ratio = item.get("cociente_ood_id")
    tex = lambda s: s.replace("inf", r"$\infty$")
    return [CODE_LABEL[code], METHODS[spec][0], str(k), TEX_ROW[row]] + [tex(c) for c in cells] + [
        tex(fmt(item["nmse_agregado"][i], 3)) if has_last and item["nmse_agregado"][i] is not None else "---",
        tex(fmt(ratio["mediana"][i], 3)) if ratio and has_last else "---",
        str(item["tareas_divergen_escala"]) if "tareas_divergen_escala" in item else "---"]


def write_tex(path, rows, steps):
    header = (["Código", "Método", "$K$", "Variante"] + [f"rel. paso {s}" for s in steps]
              + [f"NMSE paso {steps[-1]}", f"OOD/ID paso {steps[-1]}", "divergen (1--10)"])
    lines = [r"\begin{tabular}{llll" + "r" * (len(header) - 4) + "}", r"\toprule", " & ".join(header) + r" \\",
             r"\midrule"] + [" & ".join(row) + r" \\" for row in rows] + [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save(fig, figures, name):
    for ext in ("pdf", "png"):
        fig.savefig(figures / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _plot_median(ax, values, **style):
    values = np.asarray(values, dtype=np.float64)
    ax.plot(np.arange(len(values)), np.where(np.isfinite(values), values, np.nan), **style)


def curves_figure(figures, specs, cfg, code):
    """2 rows (K) x 4 columns (ID, E2a, E2b, E2c |x| > 5): median relative MSE vs steps, all runs pooled."""
    columns = ("ID", "E2a", "E2b", "E2c_fuera")
    fig, axes = plt.subplots(len(cfg["ks"]), len(columns), figsize=(12, 5.4), sharex=True, squeeze=False)
    fig_row_label = {"ID": "En distribución", "E2a": "Amplitud en [5, 10]", "E2b": "Fase en [pi, 2pi]",
                     "E2c_fuera": "Entradas |x| > 5"}
    for r, k in enumerate(cfg["ks"]):
        for c, row in enumerate(columns):
            ax = axes[r, c]
            for spec in [s for s in cfg["specs"] if s in specs]:
                label, color, marker, line = METHODS[spec]
                runs = specs[spec]
                rel = relative_mse(pooled(runs, f"{row}_k{k}_mse"), pooled(runs, f"{row}_energia"))
                median = median_with_diverged(rel, axis=0)
                if len(median) == 1:  # S1-ORACLE: step 0 only, as a reference line
                    if np.isfinite(median[0]):
                        ax.axhline(median[0], color=color, ls=line, lw=1.2, label=f"{label} (paso 0)")
                    continue
                for _, arrays, _ in runs:  # each seed / authors' run, thin
                    _plot_median(ax, median_with_diverged(relative_mse(arrays[f"{row}_k{k}_mse"],
                                                                       arrays[f"{row}_energia"]), axis=0),
                                 color=color, lw=.6, alpha=.35, ls=line)
                _plot_median(ax, median, color=color, marker=marker, ms=3.5, ls=line, label=label)
            ax.axhline(1.0, color="#999999", lw=.8, ls=(0, (1, 2)), label="predecir 0 (= 1)")
            ax.set_yscale("log")
            ax.set_title(f"{fig_row_label[row]}, K = {k}")
            if c == 0:
                ax.set_ylabel("MSE relativo (mediana por tarea)")
            if r == len(cfg["ks"]) - 1:
                ax.set_xlabel("pasos de gradiente")
            ax.set_xticks(range(0, cfg["steps"] + 1, 2))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(.5, -.04))
    fig.suptitle(f"MSE relativo fuera de distribución ({CODE_LABEL[code]}); línea gruesa: todas las "
                 f"corridas juntas, finas: cada corrida", fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, 1))
    save(fig, figures, f"fig_e2_curvas_{code}")


def profile_figure(figures, specs, cfg):
    """E2c: median per task of the squared error vs x in [-10, 10], steps 0 and 10 (oracle: step 0)."""
    fig, axes = plt.subplots(1, len(cfg["ks"]), figsize=(11, 3.8), sharey=True, squeeze=False)
    for c, k in enumerate(cfg["ks"]):
        ax = axes[0, c]
        ax.axvspan(-5, 5, color="#eeeeee", zorder=0, label="rango de entrenamiento")
        for spec in [s for s in cfg["specs"] if s in specs]:
            label, color, _, _ = METHODS[spec]
            runs = specs[spec]
            grid = runs[0][1]["E2c_grid"]
            for step, ls in ((0, ":"), (cfg["steps"], "-")):
                key = f"E2c_k{k}_perfil_paso{step}"
                if key not in runs[0][1]:
                    continue
                # mean over seeds of each seed's median profile
                profile = np.mean([arrays[key] for _, arrays, _ in runs], axis=0)
                ax.plot(grid, np.where(np.isfinite(profile), profile, np.nan), color=color, ls=ls, lw=1.3,
                        label=f"{label}, paso {step}")
        ax.set_yscale("log")
        ax.set_xlim(-10, 10)
        ax.set_xlabel("x")
        ax.set_title(f"E2c, K = {k} (puntos de soporte en [−5, 5])")
        if c == 0:
            ax.set_ylabel("error cuadrático (mediana por tarea)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(.5, -.12))
    fig.suptitle("E2c: dónde falla la extrapolación en x (media entre semillas de la mediana por tarea)", fontsize=9)
    fig.tight_layout()
    save(fig, figures, "fig_e2c_perfil_pytorch")


def examples_figure(figures, specs, cfg, k=10):
    """One task per variant (index 0, not chosen), seed 0 (or first run), K = 10: MAML, pretrained, FOMAML."""
    methods = [s for s in ("S1-MAML", "S1-PRE", "S1-FOMAML") if s in specs]
    if not methods:
        return
    chosen = {spec: next((r for r in specs[spec] if r[0] == "seed0"), specs[spec][0]) for spec in methods}
    first = {spec: run[1] for spec, run in chosen.items()}
    run_tag = chosen[methods[0]][0]
    run_label = f"semilla {run_tag.removeprefix('seed')}" if run_tag.startswith("seed") else run_tag
    i = cfg["example_task"]
    fig, axes = plt.subplots(len(VARIANTS), len(methods), figsize=(3.6 * len(methods), 2.6 * len(VARIANTS)),
                             squeeze=False)
    for r, variant in enumerate(VARIANTS):
        a = first[methods[0]]
        grid = a[f"{variant}_grid"]
        amplitude, phase, x = a[f"{variant}_amplitud"][i], a[f"{variant}_fase"][i], a[f"{variant}_x"][i, :k]
        truth = amplitude * np.sin(grid - phase)
        # y axis per row: everything drawn fits, up to a cap per variant (6.5 as QUALITATIVE_YLIM of S1;
        # 11.5 in E2a, whose amplitudes reach 10). Beyond the cap, ylim crops visually (no np.clip on the data,
        # so linear extrapolation in E2c exits the frame instead of flattening along the border).
        cap = 11.5 if variant == "E2a" else 6.5
        drawn = [np.abs(truth).max()] + [np.nanmax(np.abs(first[s][f"{variant}_k{k}_ejemplo"][[0, 1, -1]]))
                                         for s in methods]
        limit = min(cap, 1.1 * float(np.nanmax(drawn)) + .1)
        for c, spec in enumerate(methods):
            ax = axes[r, c]
            label, color, _, _ = METHODS[spec]
            if variant == "E2c":
                ax.axvspan(-5, 5, color="#eeeeee", zorder=0)
            ax.plot(grid, truth, color="#d62728", lw=1.6, label="función real")
            ax.scatter(x, amplitude * np.sin(x - phase), color="#191919", marker="^", s=18, zorder=5,
                       label=f"{k} puntos usados")
            curve = first[spec][f"{variant}_k{k}_ejemplo"]
            for step, ls, alpha in ((0, ":", .7), (1, "--", .9), (cfg["steps"], "-", 1)):
                ax.plot(grid, curve[step], color=color, ls=ls, alpha=alpha, lw=1.3, label=f"paso {step}")
            ax.set_ylim(-limit, limit)
            ax.set_xlim(grid[0], grid[-1])
            ax.set_title(f"{label}, {EXAMPLE_TITLE[variant]}")
            if c == 0:
                ax.set_ylabel(f"A = {amplitude:.2f}, fase = {phase:.2f}")
            if r == 0 and c == len(methods) - 1:
                ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(f"E2: tarea de índice {i} de cada variante (sin elegir), {run_label}, K = {k}", fontsize=9)
    fig.tight_layout()
    save(fig, figures, "fig_e2_ejemplos_pytorch")


def print_report(resumen, cfg):
    bad = [name for name, ok in resumen["controles"].items() if not ok]
    print(f"\nControl contra la spec 01: {len(resumen['controles']) - len(bad)}/{len(resumen['controles'])} OK"
          + (f"; DISTINTOS: {bad}" if bad else ""), flush=True)
    for code, specs in resumen["codigos"].items():
        print(f"\n[{CODE_LABEL[code]}] MSE relativo, mediana (todas las corridas juntas) en los pasos "
              f"{cfg['summary_steps']}; cociente OOD/ID y tareas que divergen (pasos 1-10)", flush=True)
        for spec, cells in specs.items():
            for key, item in cells.items():
                rel = " / ".join(fmt(v, 3) for v in item["rel_mediana"])
                ratio = item.get("cociente_ood_id")
                ratio = " / ".join(fmt(v, 3) for v in ratio["mediana"]) if ratio else "-"
                print(f"  {METHODS[spec][0]:<13} {key:<15} rel {rel:<32} OOD/ID {ratio:<28} "
                      f"divergen {item.get('tareas_divergen_escala', '-')}", flush=True)


# --------------------------------------------------------------------------------------------------- main


def s1_root_for(spec, seed, smoke):
    """In smoke, the real models if they are there, else the smoke models of run_sinusoid.py --smoke."""
    if smoke and not (run_folder(spec, seed) / "model.pt").is_file():
        return S1_ROOT / "smoke"
    return S1_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--smoke", action="store_true", help=f"{SMOKE_TASKS} tareas, semilla/corrida 0")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--tf1", action="store_true", help="evaluar el código de los autores en Docker")
    parser.add_argument("--solo-reporte", action="store_true", help="solo tablas y figuras")
    parser.add_argument("--specs", nargs="+")
    parser.add_argument("--tareas", type=int, help="cantidad de tareas (solo para medir costos; por defecto la del config)")
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    seeds = args.seeds or ([0] if args.smoke else cfg["seeds"])
    count = args.tareas or (SMOKE_TASKS if args.smoke else cfg["tasks"]["count"])
    root = Path("results") / ("smoke" if args.smoke else "") / "03_experimentos" / "E2"
    figures = Path("figures") / ("smoke" if args.smoke else "") / "03_experimentos" / "E2"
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
                        summary = run_summary(arrays, cfg, info["pasos"])
                        print_run(spec, summary, info["control_spec01"])
                        info.update(spec=spec, semilla=seed, tareas=count, smoke=args.smoke,
                                    modelo=str(run_folder(spec, seed, s1_root) / "model.pt"),
                                    segundos_total=time.perf_counter() - start, config=cfg,
                                    resumen=summary, env=environment(device))
                        write_run(folder, arrays, info)
        if args.tf1 and not args.solo_reporte:
            subprocess.run(["docker", "pull", "-q", IMAGE], check=True)
            for spec in args.specs or cfg["tf1_specs"]:
                for corrida in seeds:
                    folder = root / "tf1" / spec / f"corrida{corrida}"
                    folder.mkdir(parents=True, exist_ok=True)
                    with open(folder / "eval.log", "w", encoding="utf-8") as log:
                        start = time.perf_counter()
                        arrays, info = evaluate_tf1(cfg, spec, corrida, count, log)
                        summary = run_summary(arrays, cfg, info["pasos"])
                        info.update(spec=spec, corrida=corrida, tareas=count, smoke=args.smoke,
                                    segundos_total=time.perf_counter() - start, config=cfg, resumen=summary,
                                    env=environment(torch.device("cpu")))
                    print_run(f"{spec} corrida {corrida}", summary)
                    write_run(folder, arrays, info)
        report(cfg, root, figures, args.smoke)
    print(figures)


if __name__ == "__main__":
    main()
