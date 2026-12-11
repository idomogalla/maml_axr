"""Experiment E4: sensitivity to the amount of test data K. Evaluation only.

    uv run python scripts/eval_e4_k.py --dominio todos --smoke               # smoke (CPU), both domains
    uv run python scripts/eval_e4_k.py --dominio sinusoides --device cuda    # PC with the 4060
    uv run python scripts/eval_e4_k.py --dominio nav2d --device cuda
    uv run python scripts/eval_e4_k.py --dominio todos --solo-reporte        # tables and figures from the .npz
    uv run python scripts/eval_e4_k.py --dominio nav2d --reevaluar           # evaluate again finished runs

Sinusoids (configs/E4-K.yaml, block `sinusoides`): S1-MAML, S1-FOMAML and S1-PRE (seeds 0-2, model "last")
adapted with K in {1, 2, 5, 10, 20, 40}, steps 0..10, with two protocols: the grid (1 000 tasks, 100 fixed
points, nested supports; the first 20 points are the S1 grid and points 21-40 come from E4_EXTRA_SEED) and
the official one (copy of main.py test(), 600 tasks, 2K points). S1-ORACLE: step 0 only (reference floor).
Nav2D (block `nav2d`): 12 specs x 3 seeds, protocol of test_maml_point.py (40 official goals, steps 0..4, the
alpha, termination and reward of each spec) with trajectories in {5, 10, 20, 40, 80}.

Reads only the models it evaluates (results/01_sinusoides/<spec>/seed<N>/model.pt; results/02_nav2d/ and
results/03_experimentos/{E1,E9}/, model.pt). The report reads this experiment's own files and, for the optional
authors' column, the mse_k*.npy of results/03_experimentos/E4/sinusoides/tf1/ (K = 1, 2, 40, from
run_oficial_tf1.py --salida) and of results/01_sinusoides/oficial_tf1/ (K = 5, 10, 20).
The controls against S1 / Nav2D / E1 / E9 read their summaries in figures/ only if present.
Output: results/03_experimentos/E4/{sinusoides,nav2d}/...; tables, figures, summaries and logs in
figures/03_experimentos/E4/ (smoke: results/smoke/... and figures/smoke/...).
"""

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maml.experiment_nav2d import (bootstrap_median_band, evaluate_variant, goal_stats,  # noqa: E402
                                 load_nav2d_model, paired_difference, per_goal, result_stats)
from maml.experiment_sinusoid import (S1_ROOT, e4_grid_tasks, evaluate_official_tasks, evaluate_tasks,  # noqa: E402
                                    load_s1_model, overfit_stats, paired_task_difference, run_folder,
                                    step_cell)
from maml.common import environment, get_device, load_config, log_to_file, save_json  # noqa: E402
from maml.sinusoid_eval import _evaluate_grid, _evaluate_official, median_with_diverged, stability  # noqa: E402
from maml.sinusoid_report import METHODS, TABLE2, TABLE2_STEPS, plt  # noqa: E402  (Agg backend and style)

CONFIG = Path("configs") / "E4-K.yaml"
TF1_S1 = S1_ROOT / "oficial_tf1"
PROTOCOLS = ("grilla", "oficial")
CODE_LABEL = {"pytorch": "PyTorch", "tf1": "autores (TF1)"}
NPZ_KEYS = ("goals", "returns", "returns_other", "lengths", "final_distance", "terminated", "other_reward")
# fig_e4_retorno_vs_trayectorias: the colors of fig_e3_retorno_pasos (make_point_plots.py for MAML/PRE/RANDOM)
NAV_STYLE = {"E9-N2-100IT": ("g", "-", "o"), "E9-N2-COD": ("#0284c7", "-", "D"), "N2-MAML": ("#15803d", ":", "o"),
             "E1-N2-FOMAML-100IT": ("#d97706", "-", "s"), "E1-N2-FOMAML": ("#d97706", ":", "s"),
             "N2-PRE": ("b", "--", "s"), "N2-RANDOM": ("k", ":", "^")}


def fmt(value, digits=4):
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    value = float(value)
    return "inf" if np.isinf(value) else "nan" if np.isnan(value) else f"{value:.{digits}g}"


def as_json(data):
    """Normalize as JSON (keys become text) before comparing with something read from a JSON."""
    return json.loads(json.dumps(data))


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)


def tex_escape(text):
    return str(text).replace("_", r"\_").replace("%", r"\%")


def merge_summary(out, domain, summary):
    """e4_resumen.json: one block per domain, so evaluating one domain never erases the other."""
    path = out / "e4_resumen.json"
    merged = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    merged[domain] = summary
    save_json(path, merged)


# =========================================================================================== sinusoids


def s1_root_for(spec, seed, smoke):
    """In smoke, the real models if they are there, else the smoke models of run_sinusoid.py --smoke."""
    if smoke and not (run_folder(spec, seed) / "model.pt").is_file():
        return S1_ROOT / "smoke"
    return S1_ROOT


def sin_counts(scfg, cfg, smoke):
    n = cfg["smoke"]["sinusoides_tasks"] if smoke else None
    return n or scfg["grid_tasks"], n or scfg["official_tasks"]


def sin_protocol(scfg, spec, oracle, count, official_n, smoke, model_path):
    """What decides the numbers of one run (compared as JSON to reuse it)."""
    return as_json({"spec": spec, "ks": scfg["ks"], "alpha_by_k": None if oracle else scfg["alpha_by_k"][spec],
                    "steps": 0 if oracle else scfg["steps"], "grid_tasks": count, "grid_points": scfg["grid_points"],
                    "grid_seed": scfg["grid_seed"], "base_points": scfg["base_points"],
                    "extra_seed": scfg["extra_seed"], "official_tasks": official_n, "smoke": smoke,
                    "modelo": model_path})


def sin_specs(scfg):
    return scfg["specs"] + [scfg["oracle_spec"]]


def evaluate_sin_run(scfg, spec, seed, s1_root, device, count, official_n):
    """Every K and both protocols for one S1 model. Returns (arrays for errores.npz, info)."""
    model, run_cfg = load_s1_model(spec, seed, device, s1_root)
    s1 = load_config(spec)  # the task distribution and the S1 protocol (for the control)
    oracle = run_cfg["model"].get("oracle", False)
    tasks = e4_grid_tasks(s1["task"], count, scfg["base_points"], max(0, max(scfg["ks"]) - scfg["base_points"]),
                          scfg["grid_seed"], scfg["extra_seed"])
    lo, hi = s1["task"]["x"]
    grid = torch.linspace(lo, hi, scfg["grid_points"], device=device).reshape(1, -1, 1)
    arrays = {"grilla_amplitud": tasks.amplitude.flatten().numpy(), "grilla_fase": tasks.phase.flatten().numpy(),
              "grilla_x": tasks.x[..., 0].numpy()}
    seconds = {}
    for k in scfg["ks"]:
        alphas = [] if oracle else [scfg["alpha_by_k"][spec][k]] * scfg["steps"]
        start = time.perf_counter()
        arrays[f"grilla_k{k}"] = evaluate_tasks(model, tasks, grid, k, alphas, {"todo": None}, oracle=oracle,
                                                device=device)["mse"]["todo"]
        mse, otasks = evaluate_official_tasks(model, s1["task"], k, alphas, n=official_n, oracle=oracle, device=device)
        arrays[f"oficial_k{k}"] = mse
        arrays[f"oficial_k{k}_amplitud"] = otasks.amplitude.flatten().numpy()
        arrays[f"oficial_k{k}_fase"] = otasks.phase.flatten().numpy()
        seconds[f"k{k}"] = time.perf_counter() - start
    control = control_spec01(model, s1, device, count, official_n, scfg, arrays, oracle)
    return arrays, {"oracle": oracle, "pasos": 0 if oracle else scfg["steps"], "segundos": seconds,
                    "control_spec01": control}


def control_spec01(model, s1, device, count, official_n, scfg, arrays, oracle):
    """K = 5, 10, 20 must equal the S1 protocols bit for bit (same model, tasks, supports and alpha):
    the grid against _evaluate_grid and the official one against _evaluate_official (its first n tasks).
    Step 0 of the grid must be the same for every K. Computed from the model (no file of results/ is read)."""
    steps = 0 if oracle else scfg["steps"]
    config = {**s1, "evaluation": {**s1["evaluation"], "tasks": count}}
    grid_ref, tasks, _ = _evaluate_grid(model, config, device, torch.Generator().manual_seed(s1["evaluation"]["seed"]))
    official_ref, _ = _evaluate_official(model, s1, device)
    shared = [k for k in s1["evaluation"]["alpha_by_k"] if k in scfg["ks"]]
    same_tasks = (np.array_equal(tasks.amplitude.flatten().numpy(), arrays["grilla_amplitud"])
                  and np.array_equal(tasks.phase.flatten().numpy(), arrays["grilla_fase"])
                  and np.array_equal(tasks.x[..., 0].numpy(), arrays["grilla_x"][:, :scfg["base_points"]]))
    alpha_ok = oracle or all(s1["evaluation"]["alpha_by_k"][k] == scfg["alpha_by_k"][s1["spec"]][k] for k in shared)
    grid = {str(k): bool(np.array_equal(grid_ref[k][:, :steps + 1], arrays[f"grilla_k{k}"], equal_nan=True))
            for k in shared}
    official = {str(k): bool(np.array_equal(official_ref[k][:official_n, :steps + 1], arrays[f"oficial_k{k}"],
                                            equal_nan=True)) for k in shared}
    step0 = arrays[f"grilla_k{scfg['ks'][0]}"][:, 0]
    step0_same = all(np.array_equal(arrays[f"grilla_k{k}"][:, 0], step0) for k in scfg["ks"])
    return {"tareas_iguales": bool(same_tasks), "alpha_igual_spec01": bool(alpha_ok), "grilla": grid,
            "oficial": official, "paso0_igual_todos_k": bool(step0_same),
            "ok": bool(same_tasks and alpha_ok and all(grid.values()) and all(official.values()) and step0_same)}


def cell_summary(mse, scfg, protocol):
    """Section 5 statistics of one tasks x steps matrix: per summary step mean / "diverge (d/N)", median,
    p10 and p90; stability over steps 1-10; overfitting step 1 -> 10 (grid only)."""
    thr = scfg["diverge_mse"]
    mse = np.asarray(mse, dtype=np.float64)
    out = {"n": int(len(mse)),
           "pasos": [step_cell(mse, s, thr) for s in scfg["summary_steps"] if s < mse.shape[1]]}
    if mse.shape[1] > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # nanpercentile of an all-NaN step
            st = stability(mse)
        with np.errstate(invalid="ignore"):
            bad = (~np.isfinite(mse[:, 1:]) | (mse[:, 1:] > thr)).any(axis=1)
        out["estabilidad"] = {"tareas_no_finitas": st["tasks_non_finite"], "tareas_divergen": int(bad.sum()),
                              "tareas_subida_10pc": st["tasks_with_increase"], "tareas_rebote_2x": st["tasks_rebound_2x"]}
        out["mediana_por_paso"] = median_with_diverged(mse, axis=0).tolist()
        if protocol == "grilla":
            out["sobreajuste"] = overfit_stats(mse, *scfg["overfit_steps"])
    else:
        out["mediana_por_paso"] = median_with_diverged(mse, axis=0).tolist()
    return out


def print_sin_run(name, arrays, scfg, info):
    ctrl = info["control_spec01"]
    print(f"  control contra la spec 01: {'OK' if ctrl['ok'] else 'DISTINTO'} {ctrl}", flush=True)
    for protocol in PROTOCOLS:
        for k in scfg["ks"]:
            s = cell_summary(arrays[f"{protocol}_k{k}"], scfg, protocol)
            cells = " / ".join(f"{c['texto']} (med {fmt(c['mediana'], 3)})" for c in s["pasos"])
            print(f"  {name} [{protocol}] K = {k:<2} pasos {[c['paso'] for c in s['pasos']]}: {cells}", flush=True)


def evaluate_sinusoids(cfg, smoke, device, root, reevaluate):
    scfg = cfg["sinusoides"]
    seeds = cfg["smoke"]["seeds"] if smoke else scfg["seeds"]
    count, official_n = sin_counts(scfg, cfg, smoke)
    base = root / "sinusoides"
    base.mkdir(parents=True, exist_ok=True)
    (base / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    save_json(base / "env.json", environment(device))
    for spec in sin_specs(scfg):
        for seed in seeds:
            folder = base / "pytorch" / spec / f"seed{seed}"
            s1_root = s1_root_for(spec, seed, smoke)
            model_path = (run_folder(spec, seed, s1_root) / "model.pt").as_posix()
            oracle = load_config(spec)["model"].get("oracle", False)
            protocol = sin_protocol(scfg, spec, oracle, count, official_n, smoke, model_path)
            if not reevaluate and (folder / "errores.npz").exists() and (folder / "metrics.json").exists():
                stored = json.loads((folder / "metrics.json").read_text(encoding="utf-8")).get("protocolo")
                if stored == protocol:
                    print(f"{spec} s{seed}: ya evaluada (usar --reevaluar para repetir)", flush=True)
                    continue
                print(f"{spec} s{seed}: el protocolo cambió, se re-evalúa", flush=True)
            print(f"{spec} semilla {seed}: modelo {model_path} ({device}, grilla {count} tareas, oficial {official_n})",
                  flush=True)
            start = time.perf_counter()
            arrays, info = evaluate_sin_run(scfg, spec, seed, s1_root, device, count, official_n)
            print_sin_run(spec, arrays, scfg, info)
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / "errores.npz", **arrays)
            info.update(spec=spec, semilla=seed, protocolo=protocol, segundos_total=time.perf_counter() - start,
                        resumen={p: {str(k): cell_summary(arrays[f"{p}_k{k}"], scfg, p) for k in scfg["ks"]}
                                 for p in PROTOCOLS})
            save_json(folder / "metrics.json", info)
            save_json(folder / "env.json", environment(device))


# ------------------------------------------------------------------------------------ sinusoids: report


def load_sin_runs(base, scfg):
    """{code: {spec: [(run name, {protocol_k<K>: tasks x steps}, metrics or source)]}}."""
    runs = {}
    for spec in sin_specs(scfg):
        for folder in sorted((base / "pytorch" / spec).glob("seed*")):
            if not (folder / "errores.npz").is_file():
                continue
            with np.load(folder / "errores.npz") as data:
                arrays = {key: data[key] for key in data.files}
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            runs.setdefault("pytorch", {}).setdefault(spec, []).append((folder.name, arrays, metrics))
    tf1, controls = load_tf1_runs(base / "tf1", scfg)
    if tf1:
        runs["tf1"] = tf1
    return runs, controls


def _tf1_alpha(folder, k):
    path = folder / "metrics.json"
    if not path.is_file():
        return None
    entry = json.loads(path.read_text(encoding="utf-8")).get("mse", {}).get(str(k))
    return entry.get("alpha_test") if isinstance(entry, dict) else None


def load_tf1_runs(base, scfg):
    """Authors' code, official protocol: K = 1, 2, 40 of this experiment (run_oficial_tf1.py --salida) and
    K = 5, 10, 20 of S1. A K present in both is compared bit for bit (control)."""
    out, controls = {}, []
    for spec in scfg["tf1_specs"]:
        for folder in sorted((base / spec).glob("corrida*")):
            arrays, sources, alphas = {}, {}, {}
            for k in scfg["ks"]:
                own, s1 = folder / f"mse_k{k}.npy", TF1_S1 / spec / folder.name / f"mse_k{k}.npy"
                if own.exists():
                    arrays[f"oficial_k{k}"], sources[str(k)] = np.load(own), own.as_posix()
                    alphas[str(k)] = _tf1_alpha(folder, k)
                    if s1.exists():
                        controls.append({"spec": spec, "corrida": folder.name, "k": k,
                                         "identico": bool(np.array_equal(np.load(s1), arrays[f"oficial_k{k}"],
                                                                         equal_nan=True))})
                elif s1.exists():
                    arrays[f"oficial_k{k}"], sources[str(k)] = np.load(s1), s1.as_posix()
                    alphas[str(k)] = _tf1_alpha(s1.parent, k)
            if arrays:
                out.setdefault(spec, []).append((folder.name, arrays, {"fuentes": sources, "alphas": alphas}))
    return out, controls


def pooled(runs, key):
    """Concatenate one matrix over runs (the seeds share the tasks: 3 x N task-seed pairs)."""
    return np.concatenate([arrays[key] for _, arrays, _ in runs if key in arrays])


def has_key(runs, key):
    return all(key in arrays for _, arrays, _ in runs)


def sin_summary(runs, scfg):
    out = {}
    for code, specs in runs.items():
        for protocol in (PROTOCOLS if code == "pytorch" else ("oficial",)):
            for spec in [s for s in sin_specs(scfg) if s in specs]:
                spec_runs = specs[spec]
                for k in scfg["ks"]:
                    key = f"{protocol}_k{k}"
                    if not has_key(spec_runs, key):
                        continue
                    item = {"por_corrida": {name: cell_summary(arrays[key], scfg, protocol)
                                            for name, arrays, _ in spec_runs},
                            "todas": cell_summary(pooled(spec_runs, key), scfg, protocol),
                            "corridas": [name for name, _, _ in spec_runs]}
                    if spec != scfg["oracle_spec"]:
                        tf1_alpha = spec_runs[0][2].get("alphas", {}).get(str(k)) if code == "tf1" else None
                        item["alpha"] = tf1_alpha if tf1_alpha is not None else scfg["alpha_by_k"][spec][k]
                    out.setdefault(code, {}).setdefault(protocol, {}).setdefault(spec, {})[str(k)] = item
    return out


def sin_pairs(runs, scfg):
    """Grid, PyTorch: per-task MAML - PRE and MAML - FOMAML by K and step, per paired seed and pooled."""
    specs = runs.get("pytorch", {})
    out = {}
    for a, b in scfg["pairs"]:
        if a not in specs or b not in specs:
            continue
        b_by_seed = {name: arrays for name, arrays, _ in specs[b]}
        paired = [(name, arrays, b_by_seed[name]) for name, arrays, _ in specs[a] if name in b_by_seed]
        if not paired:
            continue
        for k in scfg["ks"]:
            key = f"grilla_k{k}"
            cell = {"por_semilla": {name: [paired_task_difference(x[key], y[key], s) for s in scfg["pair_steps"]]
                                    for name, x, y in paired}}
            xa = np.concatenate([x[key] for _, x, _ in paired])
            xb = np.concatenate([y[key] for _, _, y in paired])
            cell["todas"] = [paired_task_difference(xa, xb, s) for s in scfg["pair_steps"]]
            out.setdefault(f"{a} - {b}", {})[str(k)] = cell
    return out


def control_s1_summary(runs, scfg, smoke):
    """Per-seed means of K = 5, 10, 20 against figures/01_sinusoides/s1_resumen.json (if present)."""
    path = Path("figures/01_sinusoides/s1_resumen.json")
    if smoke:
        return {"estado": "omitido (smoke: 20 tareas, otro protocolo)"}
    if not path.exists():
        return {"estado": f"sin {path}"}
    ref = json.loads(path.read_text(encoding="utf-8"))["protocolos"]
    checks = []
    for spec, spec_runs in runs.get("pytorch", {}).items():
        for name, arrays, _ in spec_runs:
            seed = int(name.removeprefix("seed"))
            for protocol in PROTOCOLS:
                entry = ref.get(protocol, {}).get(spec)
                if entry is None or seed not in entry["seeds"]:
                    continue
                for k in scfg["ks"]:
                    if str(k) not in entry["mse"]:
                        continue
                    theirs = entry["mse"][str(k)]["per_seed"][entry["seeds"].index(seed)]["mean"]
                    with np.errstate(invalid="ignore", over="ignore"):
                        ours = np.asarray(arrays[f"{protocol}_k{k}"], dtype=np.float64).mean(axis=0)
                    theirs = np.array([np.nan if v is None else v for v in theirs[:len(ours)]], dtype=np.float64)
                    finite = np.isfinite(ours) & np.isfinite(theirs)
                    same_pattern = bool(np.array_equal(np.isfinite(ours), np.isfinite(theirs)))
                    checks.append({"spec": spec, "semilla": seed, "protocolo": protocol, "k": k,
                                   "identico": same_pattern and bool(np.array_equal(ours[finite], theirs[finite])),
                                   "coincide_rtol_1e-4": same_pattern and bool(np.allclose(ours[finite], theirs[finite],
                                                                                           rtol=1e-4, atol=0))})
    return {"estado": "hecho" if checks else "sin coincidencias", "fuente": path.as_posix(), "chequeos": checks}


SIN_CSV_FIELDS = ["tipo", "codigo", "protocolo", "metodo", "k", "alpha", "corrida", "paso", "n", "media", "diverge",
                  "celda", "mediana", "p10", "p90", "tareas_no_finitas", "tareas_divergen", "tareas_subida_10pc",
                  "tareas_rebote_2x", "sobreajuste_fraccion_empeora", "sobreajuste_razon_mediana",
                  "mediana_diferencia", "fraccion_a_mejor", "ambas_divergen"]


def sin_csv(out, summary, pairs):
    rows = []
    for code, protocols in summary.items():
        for protocol, specs in protocols.items():
            for spec, by_k in specs.items():
                for k, item in by_k.items():
                    sources = [*item["por_corrida"].items(), ("todas", item["todas"])]
                    for name, cell in sources:
                        last = cell["pasos"][-1]["paso"]
                        for c in cell["pasos"]:
                            row = {"tipo": "metricas", "codigo": code, "protocolo": protocol, "metodo": spec, "k": k,
                                   "alpha": item.get("alpha", ""), "corrida": name, "paso": c["paso"], "n": c["n"],
                                   "media": fmt(c["media"], 6), "diverge": c["diverge"], "celda": c["texto"],
                                   "mediana": fmt(c["mediana"], 6), "p10": fmt(c["p10"], 6), "p90": fmt(c["p90"], 6)}
                            if c["paso"] == last and "estabilidad" in cell:
                                row.update(cell["estabilidad"])
                                if "sobreajuste" in cell:
                                    row["sobreajuste_fraccion_empeora"] = fmt(cell["sobreajuste"]["fraccion_empeora"], 4)
                                    row["sobreajuste_razon_mediana"] = fmt(cell["sobreajuste"]["razon_mediana"], 4)
                            rows.append(row)
    for name, by_k in pairs.items():
        for k, cell in by_k.items():
            for run, diffs in [*cell["por_semilla"].items(), ("todas", cell["todas"])]:
                for d in diffs:
                    rows.append({"tipo": "diferencia_pareada", "codigo": "pytorch", "protocolo": "grilla",
                                 "metodo": name, "k": k, "corrida": run, "paso": d["paso"], "n": d["n"],
                                 "mediana_diferencia": fmt(d["mediana_diferencia"], 6),
                                 "fraccion_a_mejor": fmt(d["fraccion_a_mejor"], 4), "ambas_divergen": d["ambas_divergen"]})
    with open(out / "tab_e4_sinusoides.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SIN_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def tex_number(value, digits=3):
    text = fmt(value, digits)
    return r"$\infty$" if text == "inf" else "---" if text in ("", "nan") else f"${text}$"


def tex_cell(c):
    return c["texto"] if c["diverge"] else tex_number(c["media"])


def sin_tex(out, summary, scfg):
    """Compact: PyTorch, all runs pooled. Grid (every K) and official K = 5 next to Table 2 (reference only).
    Columns: step 0 median, then mean (or diverge (d/N)) and median at steps 1, 5, 10."""
    steps = [s for s in scfg["summary_steps"] if s > 0]
    runs_used = 0
    header = ["Protocolo", "Método", "$K$", "med. paso 0"] + [h for s in steps for h in (f"media paso {s}", f"med. paso {s}")]
    lines = [r"\begin{tabular}{llr" + "r" * (len(header) - 3) + "}", r"\toprule", " & ".join(header) + r" \\",
             r"\midrule"]
    blocks = [("grilla", scfg["ks"], "Grilla"), ("oficial", [5], "Oficial")]
    for b, (protocol, ks, label) in enumerate(blocks):
        if b:
            lines.append(r"\midrule")
        specs = summary.get("pytorch", {}).get(protocol, {})
        for spec in [s for s in sin_specs(scfg) if s in specs]:
            oracle_grid = spec == scfg["oracle_spec"] and protocol == "grilla"
            for k in ks[:1] if oracle_grid else ks:  # grid step 0 does not depend on K: one row
                item = specs[spec].get(str(k))
                if item is None:
                    continue
                runs_used = len(item["corridas"])
                cells = {c["paso"]: c for c in item["todas"]["pasos"]}
                row = [label, METHODS[spec][0], "todos" if oracle_grid else str(k), tex_number(cells[0]["mediana"])]
                for s in steps:
                    row += [tex_cell(cells[s]), tex_number(cells[s]["mediana"])] if s in cells else ["---", "---"]
                lines.append(" & ".join(row) + r" \\")
        if protocol == "oficial":
            for spec, values in TABLE2.items():
                paper = dict(zip(TABLE2_STEPS, values))
                row = ["Tabla 2 (paper)", METHODS[spec][0], "5", "---"]
                for s in steps:
                    row += [tex_number(paper.get(s)), "---"]
                lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              f"% PyTorch, {runs_used} semilla(s) juntas por celda. diverge (d/N): d tareas de N con MSE no finito o "
              f"mayor que {scfg['diverge_mse']:g} en ese paso (nunca en el paso 0). Oráculo: solo paso 0.",
              "% La Tabla 2 es solo referencia (protocolo oficial, K = 5); los K nuevos no tienen número del paper."]
    (out / "tab_e4_sinusoides.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _finite_or_nan(values):
    values = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(values), values, np.nan)


def _k_axis(ax, ks, train_k=None, extra=(), label_y=0.05):
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.minorticks_off()
    for value, label in ([(train_k, "entrenamiento")] if train_k else []) + list(extra):
        if ks[0] <= value <= ks[-1]:
            ax.axvline(value, color="#999999", lw=.8, ls=(0, (4, 3)))
            ax.text(value, label_y, f" {label}", transform=ax.get_xaxis_transform(), fontsize=7, color="#666666",
                    va="bottom", ha="left", rotation=90,
                    bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none", "pad": 1.0})


def oracle_floor(specs, scfg, protocol):
    """S1-ORACLE step 0, median of all runs pooled (does not depend on K in the grid)."""
    runs = specs.get(scfg["oracle_spec"])
    key = f"{protocol}_k{scfg['ks'][0]}"
    if not runs or not has_key(runs, key):
        return None
    return float(median_with_diverged(pooled(runs, key)[:, 0]))


def mse_vs_k_figure(out, runs, scfg, name, codes, protocol):
    """2 panels (steps 1 and 10): median MSE vs K, all runs pooled (thick) and each run (thin)."""
    panel_steps = scfg["overfit_steps"]
    fig, axes = plt.subplots(1, len(panel_steps), figsize=(10, 4), sharey=True, squeeze=False)
    for ax, step in zip(axes[0], panel_steps):
        for code in codes:
            specs = runs.get(code, {})
            for spec in [s for s in scfg["specs"] if s in specs]:
                label, color, marker, line = METHODS[spec]
                ks = [k for k in scfg["ks"] if has_key(specs[spec], f"{protocol}_k{k}")]
                if not ks:
                    continue
                style = {"color": color, "ls": line if code == "pytorch" else (0, (1, 1.5))}
                tag = label if len(codes) == 1 else f"{label}, {CODE_LABEL[code]}"
                for _, arrays, _ in specs[spec]:
                    ax.plot(ks, [_finite_or_nan(median_with_diverged(arrays[f"{protocol}_k{k}"][:, step]))
                                 for k in ks], lw=.6, alpha=.35, **style)
                median = [median_with_diverged(pooled(specs[spec], f"{protocol}_k{k}")[:, step]) for k in ks]
                ax.plot(ks, _finite_or_nan(median), marker=marker, ms=4,
                        mfc=color if code == "pytorch" else "white", label=tag, **style)
            # Only the grid: in the official protocol step 0 is measured on the K support points, so it depends
            # on K (the spec keeps it as a table reference only).
            floor = oracle_floor(specs, scfg, protocol) if code == "pytorch" and protocol == "grilla" else None
            if floor is not None:
                label, color, _, line = METHODS[scfg["oracle_spec"]]
                ax.axhline(floor, color=color, ls=line, lw=1.2, label=f"{label} (paso 0)")
        _k_axis(ax, scfg["ks"], train_k=10)
        ax.set_yscale("log")
        ax.set_xlabel("K (puntos para adaptar en test)")
        ax.set_title(f"paso {step}")
    axes[0, 0].set_ylabel("MSE (mediana por tarea, log)")
    handles, labels = axes[0, -1].get_legend_handles_labels()
    ncol = 3 if len(labels) == 6 else min(len(labels), 4)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, bbox_to_anchor=(.5, -.1))
    what = "grilla (100 puntos fijos)" if protocol == "grilla" else "protocolo oficial (main.py test())"
    fig.suptitle(f"E4: MSE contra K, {what}; gruesa: todas las corridas juntas, finas: cada corrida", fontsize=9)
    fig.tight_layout()
    save(fig, out, name)


def curves_figure(out, runs, scfg):
    """2 x 3 panels (K), grid: median MSE vs steps 0..10 (log y), all runs pooled + each run thin."""
    specs = runs.get("pytorch", {})
    ks = scfg["ks"]
    cols = int(np.ceil(len(ks) / 2))
    fig, axes = plt.subplots(2, cols, figsize=(3.6 * cols, 6), sharex=True, sharey=True, squeeze=False)
    floor = oracle_floor(specs, scfg, "grilla")
    for i, k in enumerate(ks):
        ax = axes[i // cols, i % cols]
        for spec in [s for s in scfg["specs"] if s in specs]:
            label, color, marker, line = METHODS[spec]
            key = f"grilla_k{k}"
            for _, arrays, _ in specs[spec]:
                ax.plot(_finite_or_nan(median_with_diverged(arrays[key], axis=0)), color=color, ls=line, lw=.6,
                        alpha=.35)
            ax.plot(_finite_or_nan(median_with_diverged(pooled(specs[spec], key), axis=0)), color=color, ls=line,
                    marker=marker, ms=3, label=label)
        if floor is not None:
            label, color, _, line = METHODS[scfg["oracle_spec"]]
            ax.axhline(floor, color=color, ls=line, lw=1.2, label=f"{label} (paso 0)")
        ax.set_yscale("log")
        ax.set_title(f"K = {k}" + (" (entrenamiento)" if k == 10 else ""))
        ax.set_xticks(range(0, scfg["steps"] + 1, 2))
        if i % cols == 0:
            ax.set_ylabel("MSE (mediana por tarea, log)")
        if i // cols == 1:
            ax.set_xlabel("pasos de gradiente")
    for j in range(len(ks), 2 * cols):
        axes[j // cols, j % cols].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(.5, -.04))
    fig.suptitle("E4: curvas de adaptación por K (grilla); gruesa: todas las corridas juntas, finas: cada corrida",
                 fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, 1))
    save(fig, out, "fig_e4_curvas_pytorch")


def print_sin_report(summary, pairs, controls, scfg):
    for code, protocols in summary.items():
        for protocol, specs in protocols.items():
            print(f"\n[{CODE_LABEL[code]}, {protocol}] media o diverge (d/N) | mediana, pasos {scfg['summary_steps']}"
                  " (todas las corridas juntas)", flush=True)
            for spec, by_k in specs.items():
                for k, item in by_k.items():
                    cells = " ; ".join(f"{c['texto']} | {fmt(c['mediana'], 3)}" for c in item["todas"]["pasos"])
                    over = item["todas"].get("sobreajuste")
                    tail = f" | empeora 1->10 {fmt(over['fraccion_empeora'], 3)}" if over else ""
                    print(f"  {METHODS[spec][0]:<13} K = {k:<3} {cells}{tail}", flush=True)
    print(f"\nDiferencias pareadas (grilla, todas las semillas; pasos {scfg['pair_steps']}): mediana (< 0: MAML mejor)"
          " | fracción MAML mejor", flush=True)
    for name, by_k in pairs.items():
        for k, cell in by_k.items():
            print(f"  {name:<22} K = {k:<3} " + " ; ".join(
                f"{fmt(d['mediana_diferencia'], 3)} | {fmt(d['fraccion_a_mejor'], 3)}" for d in cell["todas"]), flush=True)
    print(f"\nControles: {json.dumps(controls, ensure_ascii=False)[:2000]}", flush=True)


def report_sinusoids(cfg, root, out, smoke):
    scfg = cfg["sinusoides"]
    runs, tf1_controls = load_sin_runs(root / "sinusoides", scfg)
    if "pytorch" not in runs:
        print(f"No hay corridas de sinusoides en {root / 'sinusoides'}", flush=True)
        return None
    summary = sin_summary(runs, scfg)
    pairs = sin_pairs(runs, scfg)
    controls = {"spec01_en_evaluacion": {f"{spec}/{name}": m["control_spec01"]["ok"]
                                         for spec, sr in runs["pytorch"].items() for name, _, m in sr},
                "s1_resumen": control_s1_summary(runs, scfg, smoke), "tf1_contra_spec01": tf1_controls}
    sin_csv(out, summary, pairs)
    sin_tex(out, summary, scfg)
    mse_vs_k_figure(out, runs, scfg, "fig_e4_mse_vs_k_pytorch", ("pytorch",), "grilla")
    if "tf1" in runs:
        mse_vs_k_figure(out, runs, scfg, "fig_e4_mse_vs_k_comparativa", ("pytorch", "tf1"), "oficial")
    curves_figure(out, runs, scfg)
    resumen = {"smoke": smoke, "config": scfg, "controles": controls, "resumen": summary, "pares": pairs,
               "corridas": {code: {spec: [name for name, _, _ in sr] for spec, sr in specs.items()}
                            for code, specs in runs.items()}}
    if "tf1" in runs:
        resumen["fuentes_tf1"] = {spec: {name: m["fuentes"] for name, _, m in sr}
                                  for spec, sr in runs["tf1"].items()}
    save_json(out / "e4_sinusoides_resumen.json", resumen)
    merge_summary(out, "sinusoides", resumen)
    print_sin_report(summary, pairs, controls, scfg)
    return resumen


# ============================================================================================== Nav2D


def nav_specs(ncfg):
    return ncfg["principal"] + ncfg["secundario"]


def nav_ks(cfg, smoke):
    return cfg["smoke"]["nav2d_trajectories"] if smoke else cfg["nav2d"]["trajectories"]


def nav_protocol(cfg, config, smoke):
    ev = dict(config["evaluation"])
    if smoke:
        ev["goals"] = cfg["smoke"]["nav2d_goals"]
    ev.pop("trajectories")
    return as_json({"env": config["env"], "policy": config["policy"], "algorithm": config["algorithm"],
                    "evaluation": ev, "trajectories": nav_ks(cfg, smoke),
                    "evaluated_model": (config.get("training") or {}).get("evaluated_model"), "smoke": smoke})


def model_std(params):
    return None if params is None or "log_std" not in params else params["log_std"].exp().cpu().tolist()


def scales(reward):
    """(name, returns key, reward kind): the spec's reward, plus -dist on the same trajectories for N1."""
    out = [("principal", "returns", reward)]
    if reward == "dist2":
        out.append(("dist", "returns_other", "dist"))
    return out


def worsening(per_goal_returns):
    """Per transition s -> s+1, fraction of goals whose return goes down."""
    r = np.asarray(per_goal_returns, dtype=np.float64)
    return [float((r[s + 1] < r[s]).mean()) for s in range(len(r) - 1)]


def per_goal_se(result, key="returns"):
    """Within-goal Monte Carlo standard error across K trajectories: (steps, G). Scales as 1 / sqrt(K)."""
    arr = np.asarray(result[key], dtype=np.float64)
    k = arr.shape[-1]
    return arr.std(-1, ddof=1) / np.sqrt(k) if k > 1 else np.zeros(arr.shape[:-1])


def nav_stats(per_goal_r, goals, kind, horizon, final_distance, terminated, arrived, mc_se=None):
    """goal_stats + raw return p25/p75, std over goals, within-goal Monte Carlo SE (step 0 = pure
    evaluation noise, scales as 1 / sqrt(K)) and P3."""
    st = goal_stats(per_goal_r, goals, kind, horizon, final_distance, terminated, arrived)
    r = np.asarray(per_goal_r, dtype=np.float64)
    st.update(retorno_p25=np.percentile(r, 25, -1).tolist(), retorno_p75=np.percentile(r, 75, -1).tolist(),
              retorno_std_metas=r.std(-1, ddof=1).tolist() if r.shape[-1] > 1 else [0.0] * len(r),
              empeoran=worsening(r))
    if mc_se is not None:
        se = np.asarray(mc_se, dtype=np.float64)
        st.update(retorno_se_mc_mediana=np.median(se, -1).tolist(),
                  retorno_se_mc_rms=np.sqrt((se ** 2).mean(-1)).tolist())
    return st


def run_nav_stats(result, kind, key, horizon, radius):
    return nav_stats(per_goal(result, key), result["goals"], kind, horizon, per_goal(result, "final_distance"),
                     per_goal(result, "terminated"), per_goal(result, "arrived", radius),
                     mc_se=per_goal_se(result, key))


def evaluate_nav_run(cfg, spec, seed, device, smoke, folder):
    ncfg = cfg["nav2d"]
    params, config, label = load_nav2d_model(spec, seed, device, smoke)
    overrides = {"goals": cfg["smoke"]["nav2d_goals"]} if smoke else {}
    folder.mkdir(parents=True, exist_ok=True)
    seconds, summary = {}, {}
    horizon = config["env"]["horizon"]
    for k in nav_ks(cfg, smoke):
        start = time.perf_counter()
        result = evaluate_variant(params, config, device, seed, {**overrides, "trajectories": k})
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds[str(k)] = time.perf_counter() - start
        arrays = {key: result[key] for key in NPZ_KEYS}
        arrays["other_reward"] = np.array(result["other_reward"])
        np.savez_compressed(folder / f"returns_k{k}.npz", **arrays)
        summary[str(k)] = {name: run_nav_stats(arrays, kind, key, horizon, ncfg["arrive_radius"]) | {"recompensa": kind}
                           for name, key, kind in scales(config["env"]["reward"])}
        st = summary[str(k)]["principal"]
        print(f"{spec:<19} s{seed} K = {k:<3} ({label:<6}) ret {' / '.join(fmt(v, 4) for v in st['retorno_media'])}"
              f" | med {' / '.join(fmt(v, 4) for v in st['retorno_mediana'])} | {seconds[str(k)]:.2f} s", flush=True)
    metrics = {"spec": spec, "seed": seed, "modelo_evaluado": label, "std_politica": model_std(params),
               "recompensa": config["env"]["reward"], "terminacion": config["env"]["termination"],
               "alpha_test": [config["evaluation"]["alpha_first"], config["evaluation"]["alpha_rest"]],
               "horizonte": horizon, "trayectorias": nav_ks(cfg, smoke), "segundos": seconds,
               "protocolo": nav_protocol(cfg, config, smoke), "resumen": summary}
    save_json(folder / "metrics.json", metrics)
    save_json(folder / "env.json", environment(device))


def evaluate_nav2d(cfg, smoke, device, root, reevaluate):
    ncfg = cfg["nav2d"]
    seeds = cfg["smoke"]["seeds"] if smoke else ncfg["seeds"]
    base = root / "nav2d"
    base.mkdir(parents=True, exist_ok=True)
    (base / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    save_json(base / "env.json", environment(device))
    for spec in nav_specs(ncfg):
        for seed in seeds:
            folder = base / spec / f"seed{seed}"
            files = [folder / "metrics.json"] + [folder / f"returns_k{k}.npz" for k in nav_ks(cfg, smoke)]
            if not reevaluate and all(f.exists() for f in files):
                stored = json.loads(files[0].read_text(encoding="utf-8")).get("protocolo")
                if stored == nav_protocol(cfg, load_config(spec), smoke):
                    print(f"{spec} s{seed}: ya evaluada (usar --reevaluar para repetir)", flush=True)
                    continue
                print(f"{spec} s{seed}: el protocolo cambió, se re-evalúa", flush=True)
            evaluate_nav_run(cfg, spec, seed, device, smoke, folder)


# ---------------------------------------------------------------------------------------- Nav2D: report


def load_nav_runs(base, specs, ks):
    """{spec: [{"seed", "metrics", "k": {K: arrays}}]} from this experiment's own files."""
    runs = {}
    for spec in specs:
        for folder in sorted((base / spec).glob("seed*")):
            files = [folder / f"returns_k{k}.npz" for k in ks]
            if not (folder / "metrics.json").exists() or not all(f.exists() for f in files):
                continue
            run = {"metrics": json.loads((folder / "metrics.json").read_text(encoding="utf-8")), "k": {}}
            for k, f in zip(ks, files):
                with np.load(f) as data:
                    run["k"][k] = {key: data[key] for key in data.files}
            run["seed"] = run["metrics"]["seed"]
            runs.setdefault(spec, []).append(run)
    return runs


def averaged(runs, k, key, radius):
    """Per-goal arrays averaged over seeds: (steps, G)."""
    return np.mean([per_goal(r["k"][k], key, radius) for r in runs], 0)


def nav_summary(cfg, runs, ks):
    ncfg = cfg["nav2d"]
    radius = ncfg["arrive_radius"]
    summary = {"specs": {}, "pares": {}}
    for spec in nav_specs(ncfg):
        if spec not in runs:
            continue
        rs = runs[spec]
        m = rs[0]["metrics"]
        horizon = m["horizonte"]
        entry = summary["specs"][spec] = {"semillas": [r["seed"] for r in rs],
                                          "std_politica": {r["seed"]: r["metrics"]["std_politica"] for r in rs},
                                          "modelo_evaluado": m["modelo_evaluado"], "alpha_test": m["alpha_test"],
                                          "terminacion": m["terminacion"], "escalas": {}}
        for scale, key, kind in scales(m["recompensa"]):
            sc = entry["escalas"][scale] = {"recompensa": kind, "k": {}}
            for k in ks:
                goals = rs[0]["k"][k]["goals"]
                sc["k"][str(k)] = {
                    "por_semilla": {r["seed"]: run_nav_stats(r["k"][k], kind, key, horizon, radius) for r in rs},
                    "promedio_semillas": nav_stats(averaged(rs, k, key, radius), goals, kind, horizon,
                                                   averaged(rs, k, "final_distance", radius),
                                                   averaged(rs, k, "terminated", radius),
                                                   averaged(rs, k, "arrived", radius),
                                                   mc_se=np.mean([per_goal_se(r["k"][k], key) for r in rs], 0))}
    for group in ("principal", "secundario"):
        for maml_spec, pre_spec in ncfg["pairs"][group]:
            if maml_spec not in runs or pre_spec not in runs:
                continue
            pre_by_seed = {r["seed"]: r for r in runs[pre_spec]}
            pair = summary["pares"][f"{maml_spec} - {pre_spec}"] = {"grupo": group, "escalas": {}}
            horizon = runs[maml_spec][0]["metrics"]["horizonte"]
            for scale, key, kind in scales(runs[maml_spec][0]["metrics"]["recompensa"]):
                part = pair["escalas"][scale] = {"recompensa": kind, "k": {}}
                for k in ks:
                    goals = runs[maml_spec][0]["k"][k]["goals"]
                    by_seed = {r["seed"]: paired_difference(per_goal(r["k"][k], key),
                                                            per_goal(pre_by_seed[r["seed"]]["k"][k], key),
                                                            goals, kind, ncfg["pairs"]["steps"], horizon)
                               for r in runs[maml_spec] if r["seed"] in pre_by_seed}
                    mean = paired_difference(averaged(runs[maml_spec], k, key, radius),
                                             averaged(runs[pre_spec], k, key, radius), goals, kind,
                                             ncfg["pairs"]["steps"], horizon)
                    part["k"][str(k)] = {"por_semilla": by_seed, "promedio_semillas": mean}
    return summary


def control_k40(cfg, runs, smoke):
    """K = 40 against the summaries of Nav2D / E9 / E1 (same model, goals and noise), if present."""
    k = cfg["nav2d"]["control_k"]
    if smoke:
        return {"estado": "omitido (smoke: 8 metas y otras K)"}
    refs = {}
    for path in (Path("figures/02_nav2d/n1_resumen.json"), Path("figures/03_experimentos/E9/e9_resumen.json")):
        if path.exists():
            for spec, entries in json.loads(path.read_text(encoding="utf-8")).get("corridas", {}).items():
                for e in entries:
                    refs.setdefault((spec, e["semilla"]), (path.as_posix(), e["media_por_paso"]))
    e1 = Path("figures/03_experimentos/E1/e1_resumen.json")
    if e1.exists():
        for panel in (json.loads(e1.read_text(encoding="utf-8")).get("nav2d") or {}).values():
            for role in ("MAML", "FOMAML"):
                for e in panel.get(role, []):
                    refs.setdefault((e["spec"], e["semilla"]), (e1.as_posix(), e["media"]))
    checks = []
    for spec, rs in runs.items():
        for r in rs:
            ref = refs.get((spec, r["seed"]))
            if ref is None or k not in r["k"]:
                continue
            ours = per_goal(r["k"][k], "returns").mean(-1)
            theirs = np.asarray(ref[1][: len(ours)], dtype=np.float64)
            diff = np.abs(ours - theirs)
            checks.append({"spec": spec, "semilla": r["seed"], "fuente": ref[0], "max_dif_abs": float(diff.max()),
                           "identico": bool(np.array_equal(ours, theirs)),
                           "coincide_rtol_1e-4": bool(np.allclose(ours, theirs, rtol=1e-4, atol=0))})
    return {"estado": "hecho" if checks else "sin resúmenes de referencia en figures/", "k": k, "chequeos": checks}


def stat(st, key, step):
    values = st.get(key)
    return None if values is None or step >= len(values) else values[step]


def nav_csv(out, summary, ks):
    """tab_e4_nav2d.csv: seed-averaged per goal (every spec, scale, K, step); tab_e4_nav2d_semillas.csv: each
    seed + the average, and the paired differences."""
    avg_rows, seed_rows = [], []
    for spec, entry in summary["specs"].items():
        for scale, sc in entry["escalas"].items():
            for k in ks:
                cell = sc["k"][str(k)]
                sources = [(str(s), v) for s, v in cell["por_semilla"].items()] + [("media", cell["promedio_semillas"])]
                for seed, st in sources:
                    for step in range(len(st["retorno_media"])):
                        row = {"tipo": "metricas", "spec": spec, "semilla": seed, "recompensa": sc["recompensa"],
                               "trayectorias": k, "paso": step}
                        for key, values in st.items():
                            if isinstance(values, list) and key != "empeoran":
                                row[key] = values[step]
                        row["empeoran_desde_paso_anterior"] = st["empeoran"][step - 1] if step else None
                        seed_rows.append(row)
                        if seed == "media":
                            avg_rows.append({k2: v for k2, v in row.items() if k2 not in ("tipo", "semilla")})
    for name, pair in summary["pares"].items():
        for scale, part in pair["escalas"].items():
            for k in ks:
                cell = part["k"][str(k)]
                sources = [(str(s), v) for s, v in cell["por_semilla"].items()] + [("media", cell["promedio_semillas"])]
                for seed, d in sources:
                    for i, step in enumerate(d["pasos"]):
                        seed_rows.append({"tipo": "diferencia_pareada", "spec": name, "semilla": seed,
                                          "recompensa": part["recompensa"], "trayectorias": k, "paso": step,
                                          "rel_mediana_diferencia": d["rel_mediana_diferencia"][i],
                                          "ret_mediana_diferencia": d["ret_mediana_diferencia"][i],
                                          "fraccion_maml_mejor": d["fraccion_maml_mejor"][i]})
    for path, rows in ((out / "tab_e4_nav2d.csv", avg_rows), (out / "tab_e4_nav2d_semillas.csv", seed_rows)):
        fields = []
        for row in rows:
            fields += [k for k in row if k not in fields]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: (fmt(v, 6) if isinstance(v, float) else "" if v is None else v)
                                 for k, v in row.items()})


def nav_tex(out, summary, ncfg, ks):
    """Principal group (-dist), seed average per goal; per step: mean +- CI 95%, median and % arriving < 0.01."""
    steps = ncfg["table_steps"]
    header = ["Spec", "Trayect."] + [h for s in steps for h in (f"paso {s}: media $\\pm$ IC 95\\%", "mediana",
                                                                r"\% llega")]
    lines = [r"\begin{tabular}{lr" + "rrr" * len(steps) + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    first = True
    for spec in ncfg["principal"]:
        entry = summary["specs"].get(spec)
        if entry is None:
            continue
        if not first:
            lines.append(r"\midrule")
        first = False
        sc = entry["escalas"]["principal"]
        for k in ks:
            st = sc["k"][str(k)]["promedio_semillas"]
            cells = [tex_escape(spec), str(k)]
            for s in steps:
                mean, ci, med, arrive = (stat(st, "retorno_media", s), stat(st, "retorno_ic95", s),
                                         stat(st, "retorno_mediana", s), stat(st, "fraccion_llega_001", s))
                cells += ["---"] * 3 if mean is None else [f"${mean:.2f} \\pm {ci:.2f}$", f"${med:.2f}$",
                                                           f"${100 * arrive:.0f}$"]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              "% Recompensa -distancia (escala de la Tabla 4). Por meta: promedio de las semillas; media, IC 95% "
              "(1.96 sigma / raiz(n) sobre metas) y mediana sobre las metas; % llega: distancia final menor que 0.01."]
    (out / "tab_e4_nav2d.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def nav_figure(out, cfg, runs, ks):
    """2 panels (steps 1 and 3): median over goals of the seed-averaged return vs trajectories, 68% bootstrap
    band of the median over goals; x log with explicit ticks, symlog y (as Fig. 4)."""
    ncfg = cfg["nav2d"]
    radius = ncfg["arrive_radius"]
    fig, axes = plt.subplots(1, len(ncfg["figure_steps"]), figsize=(12, 4.8), sharey=True, squeeze=False)
    for ax, step in zip(axes[0], ncfg["figure_steps"]):
        for spec in ncfg["figure_specs"]:
            if spec not in runs:
                continue
            color, ls, marker = NAV_STYLE[spec]
            rows = np.stack([averaged(runs[spec], k, "returns", radius)[step] for k in ks], axis=1)  # (G, K)
            low, high = bootstrap_median_band(rows)
            ax.fill_between(ks, low, high, color=color, alpha=.12, lw=0)
            ax.plot(ks, np.median(rows, 0), color=color, ls=ls, marker=marker, ms=5, lw=1.8,
                    label=f"{spec} ({len(runs[spec])} sem.)")
        _k_axis(ax, ks, extra=[(ncfg["reference_k"][0], "entrenamiento"), (ncfg["reference_k"][1], "test del paper")],
                label_y=0.02)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_xlabel("trayectorias por paso (K)")
        ax.set_title(f"paso {step}")
    lo, hi = axes[0, 0].get_ylim()
    ticks = [v for v in (-500, -200, -100, -50, -20, -10, -5, -3, -2, -1, 0) if lo <= v <= hi]
    if len(ticks) >= 2:
        axes[0, 0].set_yticks(ticks)
        axes[0, 0].set_yticklabels([f"−{abs(v)}" if v < 0 else "0" for v in ticks])
        axes[0, 0].yaxis.set_minor_locator(plt.NullLocator())
    axes[0, 0].set_ylabel("retorno (−distancia), mediana por meta (symlog)")
    handles, labels = axes[0, -1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), bbox_to_anchor=(.5, -.12))
    fig.suptitle("E4 Nav2D: retorno contra la cantidad de trayectorias por paso; por meta: media de las semillas; "
                 "banda: bootstrap 68% de la mediana", fontsize=9)
    fig.tight_layout()
    save(fig, out, "fig_e4_retorno_vs_trayectorias_pytorch")


def print_nav_report(summary, ncfg, ks):
    print("\n=== E4 Nav2D: retorno medio por paso (promedio de semillas por meta) | P3 (fraccion de metas que empeoran) ===")
    for spec, entry in summary["specs"].items():
        for scale, sc in entry["escalas"].items():
            for k in ks:
                st = sc["k"][str(k)]["promedio_semillas"]
                print(f"{spec:<19} [{sc['recompensa']:<5}] K = {k:<3} ret {' / '.join(fmt(v, 4) for v in st['retorno_media'])}"
                      f" | SE_MC p0 {fmt(st['retorno_se_mc_mediana'][0], 3)} | std metas p0 "
                      f"{fmt(st['retorno_std_metas'][0], 3)} | P3 {' / '.join(fmt(v, 2) for v in st['empeoran'])}",
                      flush=True)
    print(f"\n=== Diferencia pareada MAML - PRE (promedio de semillas), pasos {ncfg['pairs']['steps']}: "
          "mediana del retorno (> 0 MAML mejor) | fraccion MAML mejor ===")
    for name, pair in summary["pares"].items():
        for scale, part in pair["escalas"].items():
            for k in ks:
                d = part["k"][str(k)]["promedio_semillas"]
                print(f"{name:<30} [{part['recompensa']:<5}] K = {k:<3} "
                      f"{' / '.join(fmt(v, 3) for v in d['ret_mediana_diferencia'])} | "
                      f"{' / '.join(fmt(v, 2) for v in d['fraccion_maml_mejor'])}", flush=True)


def report_nav2d(cfg, root, out, smoke):
    ncfg = cfg["nav2d"]
    ks = nav_ks(cfg, smoke)
    runs = load_nav_runs(root / "nav2d", nav_specs(ncfg), ks)
    if not runs:
        print(f"No hay corridas de Nav2D en {root / 'nav2d'}", flush=True)
        return None
    summary = nav_summary(cfg, runs, ks)
    summary.update(smoke=smoke, trayectorias=ks, control_k40=control_k40(cfg, runs, smoke))
    nav_csv(out, summary, ks)
    nav_tex(out, summary, ncfg, ks)
    nav_figure(out, cfg, runs, ks)
    save_json(out / "e4_nav2d_resumen.json", summary)
    merge_summary(out, "nav2d", summary)
    print_nav_report(summary, ncfg, ks)
    ctrl = summary["control_k40"]
    print(f"\nControl K = {ncfg['control_k']} contra spec 02 / E1 / E9: {ctrl['estado']}", flush=True)
    for c in ctrl.get("chequeos", []):
        print(f"  {c['spec']:<19} s{c['semilla']}: identico={c['identico']} coincide_rtol_1e-4={c['coincide_rtol_1e-4']}"
              f" max_dif_abs={c['max_dif_abs']:.2e}", flush=True)
    return summary


# =============================================================================================== main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dominio", choices=("sinusoides", "nav2d", "todos"), default="todos")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--smoke", action="store_true",
                        help="20 tareas (sinusoides); 8 metas y K en {2, 4, 8} (Nav2D); semilla 0")
    parser.add_argument("--solo-reporte", action="store_true", help="solo tablas y figuras desde los .npz guardados")
    parser.add_argument("--reevaluar", action="store_true", help="re-evaluar aunque la corrida ya esté evaluada")
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    prefix = Path("smoke") if args.smoke else Path("")
    root = Path("results") / prefix / "03_experimentos" / "E4"
    out = Path("figures") / prefix / "03_experimentos" / "E4"
    out.mkdir(parents=True, exist_ok=True)
    domains = ("sinusoides", "nav2d") if args.dominio == "todos" else (args.dominio,)
    device = None if args.solo_reporte else get_device(args.device)
    threads = torch.get_num_threads()
    for domain in domains:
        with log_to_file(out / f"eval_{domain}.log", append=True):
            if not args.solo_reporte:
                print(f"E4-K {domain} | device {device} | smoke={args.smoke}", flush=True)
                start = time.perf_counter()
                if domain == "sinusoides":
                    # one thread on CPU, as eval_e2_ood_sinusoides.py (small batches: threads only add overhead)
                    torch.set_num_threads(1 if device.type == "cpu" else threads)
                    evaluate_sinusoids(cfg, args.smoke, device, root, args.reevaluar)
                else:
                    torch.set_num_threads(threads)  # as eval_e3_ood_nav2d.py
                    evaluate_nav2d(cfg, args.smoke, device, root, args.reevaluar)
                print(f"Evaluación {domain}: {time.perf_counter() - start:.1f} s", flush=True)
            (report_sinusoids if domain == "sinusoides" else report_nav2d)(cfg, root, out, args.smoke)
    print(out)


if __name__ == "__main__":
    main()
