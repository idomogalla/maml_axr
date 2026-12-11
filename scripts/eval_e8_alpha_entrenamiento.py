"""Experiment E8: training alpha of the paper (0.01) against the one of the code's command (0.001).
Level 3 ([NUESTRO]); the replication (S1-*) is not changed.

    uv run python scripts/eval_e8_alpha_entrenamiento.py [--device cuda]       # evaluate (cache) + report
    uv run python scripts/eval_e8_alpha_entrenamiento.py --solo-reporte         # only tables and figures
    uv run python scripts/eval_e8_alpha_entrenamiento.py --smoke --reevaluar    # 20 tasks, seed 0

The 2 x 2 table (alpha_train x alpha_test, configs/E8-EVAL.yaml) for MAML and FOMAML:
- PyTorch: the model.pt["last"] of S1-* (alpha_train 0.01, results/01_sinusoides/) and E8-* (alpha_train
  0.001, results/03_experimentos/E8/), each evaluated with both test alphas, K = 5, 10, 20, steps 0..10, in the
  official protocol (main.py test(): 600 tasks, seed 1) and in the grid (1 000 tasks, seed 1234, 100 x).
  Cache: results/03_experimentos/E8/evaluacion/pytorch/<spec>/seed<N>/{errores.npz, metrics.json, env.json}; a run is
  reused only if metrics.json["protocolo"] is the same (compared as JSON).
- Authors' code (TF1, official protocol only), read if present (the cells that are missing are listed in
  e8_resumen.json): (0.01, 0.01) results/01_sinusoides/oficial_tf1/S1-*/corrida<N>/; (0.01, 0.001)
  results/03_experimentos/E8/oficial_tf1/test_alpha_0.001/S1-*/; (0.001, 0.001) results/03_experimentos/E8/oficial_tf1/
  E8-*/corrida<N>/; (0.001, 0.01) results/03_experimentos/E8/oficial_tf1/test_alpha_0.01/E8-*/ (scripts/run_oficial_tf1.py).
- Training curves: metrics.json["training_curve"] / ["validation_curve"] of the PyTorch runs, and the
  "Iteration N: pre, post" lines of the authors' train.log (main.py:125-131).

Controls (the run stops with an error, after writing everything, if any control gives ok = False):
1. (0.01, 0.01) in PyTorch equals the S1 evaluation: recomputed with _evaluate_grid / _evaluate_official
   (bit for bit), and against errors.npz of results/01_sinusoides/S1-*/seed<N>/ (bit for bit on the same device,
   rtol 1e-4 over non-diverging tasks in steps 1-10 between CPU and CUDA; plus figures/01_sinusoides/s1_resumen.json
   if present, atol 1e-6 enforced on the same device).
2. (0.001, 0.001) in PyTorch equals errors.npz of the E8-* run (same rules).
3. Step 0 is the same bit for bit with alpha_test = 0.01 and 0.001 (PyTorch and TF1).
4. config.yaml of each E8-* run equals that of S1-* but for spec, training.alpha and evaluation.alpha_by_k; in a
   real run, smoke is False and the device is that of S1-*.
Output: figures/03_experimentos/E8/ (smoke: results/smoke/... and figures/smoke/...): tab_e8_2x2.{csv,tex},
tab_e8_estabilidad.{csv,tex}, fig_e8_curvas_*, fig_e8_divergencias_*, fig_e8_entrenamiento_* (PDF + PNG),
e8_resumen.json and eval.log.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from maml.experiment_sinusoid import (evaluate_official_tasks, evaluate_tasks, load_s1_model,  # noqa: E402
                                    paired_task_difference, percentile_with_diverged, step_cell)
from maml.common import environment, get_device, load_config, log_to_file, save_json  # noqa: E402
from maml.sinusoid import sample_tasks  # noqa: E402
from maml.sinusoid_eval import PROTOCOLS, _evaluate_grid, _evaluate_official, median_with_diverged, stability  # noqa: E402
from maml.sinusoid_report import TABLE2, TABLE2_STEPS, plt  # noqa: E402  (also sets the Agg backend and the style)
from run_oficial_tf1 import run_folder as tf1_run_folder  # noqa: E402
from run_sinusoid import run_folder as train_run_folder  # noqa: E402

CONFIG = Path("configs") / "E8-EVAL.yaml"
S1_SUMMARY = Path("figures") / "01_sinusoides" / "s1_resumen.json"
SUMMARY_STEPS = (0, 1, 5, 10)  # MSE at steps 0, 1, 5 and 10
PAIR_STEPS = (1, 5, 10)  # paired differences
TEX_K, TEX_STEPS = 5, (1, 5, 10)  # compact .tex: K = 5, official protocol, as Table 2
FIGURE_K = 5  # fig_e8_divergencias
CODE_LABEL = {"pytorch": "PyTorch", "tf1": "autores (TF1)"}
TRAIN_COLOR = {0.01: "#257de0", 0.001: "#f47230"}  # color = alpha_train
TEST_STYLE = {0.01: ("-", "o"), 0.001: ("--", "s")}  # line style and marker = alpha_test
TF1_LINE = re.compile(r"^Iteration (\d+): (\S+), (\S+)\s*$")
UPDATELR = re.compile(r"updatelr([0-9.]+(?:e-?\d+)?)")


def check_config(cfg):
    """configs/E8-EVAL.yaml must mirror the experiment design."""
    assert cfg["methods"] == ["MAML", "FOMAML"], "methods distinto de la spec"
    assert cfg["train_specs"] == {"MAML": {0.01: "S1-MAML", 0.001: "E8-MAML"},
                                  "FOMAML": {0.01: "S1-FOMAML", 0.001: "E8-FOMAML"}}, "train_specs distinto de la spec"
    assert cfg["test_alphas"] == [0.01, 0.001] and cfg["ks"] == [5, 10, 20] and cfg["steps"] == 10
    assert (cfg["grid_tasks"], cfg["grid_points"], cfg["grid_seed"], cfg["official_tasks"]) == (1000, 100, 1234, 600)
    assert cfg["diverge_mse"] == 100.0 and cfg["seeds"] == [0, 1, 2] and cfg["corridas"] == [0, 1, 2]
    assert cfg["smoke"] == {"tasks": 20, "seeds": [0], "corridas": [0]}


def alpha_text(alpha):
    return f"{float(alpha):g}"


def key(protocol, alpha, k):
    return f"{protocol}_a{alpha_text(alpha)}_k{k}"


def cells(cfg):
    """[(method, alpha_train, spec)] in the order of the config."""
    return [(m, float(a), spec) for m in cfg["methods"] for a, spec in cfg["train_specs"][m].items()]


def as_json(data):
    return json.loads(json.dumps(data))


def fmt(value, digits=4):
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    value = float(value)
    if np.isinf(value):
        return "-inf" if value < 0 else "inf"
    return "nan" if np.isnan(value) else f"{value:.{digits}g}"


def settings(cfg, smoke):
    """(grid tasks, official tasks, seeds, corridas)."""
    if smoke:
        sm = cfg["smoke"]
        return sm["tasks"], sm["tasks"], sm["seeds"], sm["corridas"]
    return cfg["grid_tasks"], cfg["official_tasks"], cfg["seeds"], cfg["corridas"]


def output_paths(smoke):
    base = Path("results") / ("smoke" if smoke else "") / "03_experimentos" / "E8"
    return base / "evaluacion", base / "oficial_tf1", Path("figures") / ("smoke" if smoke else "") / "03_experimentos" / "E8"


def model_root(spec, seed, smoke):
    """Folder holding <spec>/seed<N>/ (the `root` of load_s1_model): the real run; in smoke, the smoke run of
    run_sinusoid.py --smoke if the real one is not there."""
    real = train_run_folder(spec, seed, False)
    if smoke and not (real / "model.pt").is_file():
        return train_run_folder(spec, seed, True).parent.parent
    return real.parent.parent


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ===================================================================================================== PyTorch


def protocol_of(cfg, spec, seed, count, official_n, smoke, model_path):
    """What decides the numbers of one evaluation (compared as JSON to reuse it)."""
    return as_json({"spec": spec, "semilla": seed, "ks": cfg["ks"], "test_alphas": cfg["test_alphas"],
                    "steps": cfg["steps"], "grid_tasks": count, "grid_points": cfg["grid_points"],
                    "grid_seed": cfg["grid_seed"], "official_tasks": official_n, "smoke": smoke,
                    "modelo": Path(model_path).as_posix(), "modelo_sha256": sha256(model_path)})


def evaluate_run(cfg, spec, seed, root, device, count, official_n):
    """Both test alphas, the 3 K and both protocols for one model. Returns (arrays for errores.npz, controls)."""
    model, _ = load_s1_model(spec, seed, device, root)
    base = load_config(spec)  # task distribution and the spec's own test alpha (controls 1 and 2)
    tasks = sample_tasks(base["task"], count, max(cfg["ks"]), torch.Generator().manual_seed(cfg["grid_seed"]))
    lo, hi = base["task"]["x"]
    grid = torch.linspace(lo, hi, cfg["grid_points"], device=device).reshape(1, -1, 1)
    arrays = {"grilla_amplitud": tasks.amplitude.flatten().numpy(), "grilla_fase": tasks.phase.flatten().numpy(),
              "grilla_x": tasks.x[..., 0].numpy()}
    for alpha in cfg["test_alphas"]:
        for k in cfg["ks"]:
            alphas = [float(alpha)] * cfg["steps"]
            arrays[key("grilla", alpha, k)] = evaluate_tasks(model, tasks, grid, k, alphas, {"todo": None},
                                                             device=device)["mse"]["todo"]
            arrays[key("oficial", alpha, k)], otasks = evaluate_official_tasks(model, base["task"], k, alphas,
                                                                               n=official_n, device=device)
            arrays[f"oficial_k{k}_amplitud"] = otasks.amplitude.flatten().numpy()
            arrays[f"oficial_k{k}_fase"] = otasks.phase.flatten().numpy()
    controls = {"recalculo": control_recompute(model, base, device, count, cfg, arrays),
                "paso0": control_step0(arrays, cfg, ("grilla", "oficial"))}
    return arrays, controls


def own_alpha(spec, k):
    """The test alpha of configs/<spec>.yaml (S1-*: 0.01; E8-*: 0.001, main.py:4, 52, 304-305)."""
    return float(load_config(spec)["evaluation"]["alpha_by_k"][k])


def control_recompute(model, base, device, count, cfg, arrays):
    """The cell with the spec's own test alpha equals _evaluate_grid and _evaluate_official (the S1 code,
    recomputed here from the model: no file of results/ is read), bit for bit."""
    config = {**base, "evaluation": {**base["evaluation"], "tasks": count}}
    grid_ref, tasks, _ = _evaluate_grid(model, config, device, torch.Generator().manual_seed(cfg["grid_seed"]))
    official_ref, _ = _evaluate_official(model, base, device)
    same_tasks = (np.array_equal(tasks.amplitude.flatten().numpy(), arrays["grilla_amplitud"])
                  and np.array_equal(tasks.x[..., 0].numpy(), arrays["grilla_x"]))
    checks = {}
    for k in cfg["ks"]:
        alpha = own_alpha(base["spec"], k)
        for protocol, ref in (("grilla", grid_ref), ("oficial", official_ref)):
            ours = arrays[key(protocol, alpha, k)]
            checks[f"{protocol}_k{k}"] = bool(np.array_equal(ref[k][:len(ours)], ours, equal_nan=True))
    return {"alpha_test": {str(k): own_alpha(base["spec"], k) for k in cfg["ks"]}, "tareas_iguales": bool(same_tasks),
            "matrices": checks, "ok": bool(same_tasks and all(checks.values()))}


def control_step0(arrays, cfg, protocols):
    """Control 3: column 0 (before adapting) does not depend on alpha_test, bit for bit."""
    a, b = cfg["test_alphas"]
    checks = {f"{p}_k{k}": bool(np.array_equal(arrays[key(p, a, k)][:, 0], arrays[key(p, b, k)][:, 0], equal_nan=True))
              for p in protocols for k in cfg["ks"] if key(p, a, k) in arrays and key(p, b, k) in arrays}
    return {"matrices": checks, "ok": bool(all(checks.values()))}


def control_errors_npz(spec, run_dir, arrays, cfg, device, smoke):
    """Controls 1 (S1-*) and 2 (E8-*): the cell with the spec's own test alpha against errors.npz of the training
    run. Bit for bit on the same device; between CPU and CUDA, rtol 1e-4 over the tasks that do not diverge in
    either (steps 1-10, excluding step 0). Official: the first N tasks (official_tasks is a prefix stream); grid:
    only with the same N (in smoke the grid of run_sinusoid.py has another N)."""
    path = run_dir / "errors.npz"
    if not path.is_file():
        return {"estado": f"sin {path.as_posix()}", "ok": True}
    env_path = run_dir / "env.json"
    run_device = json.loads(env_path.read_text(encoding="utf-8")).get("device") if env_path.is_file() else None
    same_device = run_device == str(device)
    checks = {}
    with np.load(path) as ref:
        for protocol in PROTOCOLS:
            for k in cfg["ks"]:
                name = f"{protocol}_k{k}"
                if name not in ref.files:
                    continue
                ours, theirs = arrays[key(protocol, own_alpha(spec, k), k)], ref[name]
                if protocol == "oficial" and len(theirs) >= len(ours):
                    theirs = theirs[:len(ours)]
                elif theirs.shape != ours.shape:
                    checks[name] = {"estado": f"omitido (N {len(theirs)} contra {len(ours)})"}
                    continue
                item = {"bit_a_bit": bool(np.array_equal(ours, theirs, equal_nan=True))}
                if not same_device:
                    thr = cfg["diverge_mse"]
                    with np.errstate(invalid="ignore"):
                        ours_ok = np.isfinite(ours[:, 0]) & (np.isfinite(ours[:, 1:]) & (ours[:, 1:] <= thr)).all(axis=1)
                        theirs_ok = np.isfinite(theirs[:, 0]) & (np.isfinite(theirs[:, 1:]) & (theirs[:, 1:] <= thr)).all(axis=1)
                    normal = ours_ok & theirs_ok
                    item.update(tareas_normales=int(normal.sum()),
                                rtol_1e_4=bool(np.allclose(ours[normal], theirs[normal], rtol=1e-4, atol=0)),
                                divergen_iguales=bool(np.array_equal(ours_ok, theirs_ok)))
                checks[name] = item
    if same_device:
        ok = all(c["bit_a_bit"] for c in checks.values() if "bit_a_bit" in c)
    else:
        ok = all(c["rtol_1e_4"] for c in checks.values() if "rtol_1e_4" in c)
    return {"archivo": path.as_posix(), "dispositivo_corrida": run_device, "dispositivo_eval": str(device),
            "modo": "bit a bit" if same_device else "rtol 1e-4 (otro dispositivo)", "matrices": checks,
            "ok": bool(ok)}


def control_s1_summary(spec, seed, arrays, cfg, device, smoke):
    """Control 1, second part: per-step means of the (0.01, 0.01) cell against figures/01_sinusoides/s1_resumen.json
    (atol 1e-6 on the same device, rtol 1e-4 between CPU and CUDA; finite steps only, same pattern of finite).
    On the same device a mismatch sets ok=False; across devices chaotic diverged finite steps may exceed rtol 1e-4,
    so coincide is reported while control_errors_npz validates the non-diverging tasks."""
    if smoke or not spec.startswith("S1-"):
        return {"estado": "omitido" + (" (smoke: otra N)" if smoke else ""), "ok": True}
    if not S1_SUMMARY.is_file():
        return {"estado": f"sin {S1_SUMMARY.as_posix()}", "ok": True}
    ref = json.loads(S1_SUMMARY.read_text(encoding="utf-8"))["protocolos"]
    run_env = train_run_folder(spec, seed, False) / "env.json"
    same_device = run_env.is_file() and json.loads(run_env.read_text(encoding="utf-8")).get("device") == str(device)
    checks = {}
    for protocol in PROTOCOLS:
        entry = ref.get(protocol, {}).get(spec)
        if not entry or seed not in entry["seeds"]:
            continue
        for k in cfg["ks"]:
            item = entry["mse"].get(str(k))
            if not item:
                continue
            theirs = np.array([np.nan if v is None else v for v in item["per_seed"][entry["seeds"].index(seed)]["mean"]],
                              dtype=np.float64)
            with np.errstate(invalid="ignore", over="ignore"):
                ours = np.asarray(arrays[key(protocol, own_alpha(spec, k), k)], dtype=np.float64).mean(axis=0)
            theirs = theirs[:len(ours)]
            finite = np.isfinite(ours) & np.isfinite(theirs)
            pattern = bool(np.array_equal(np.isfinite(ours), np.isfinite(theirs)))
            close = (np.allclose(ours[finite], theirs[finite], atol=1e-6, rtol=0) if same_device
                     else np.allclose(ours[finite], theirs[finite], rtol=1e-4, atol=0))
            checks[f"{protocol}_k{k}"] = bool(pattern and close)
    coincide = bool(all(checks.values()))
    return {"archivo": S1_SUMMARY.as_posix(), "tolerancia": "atol 1e-6" if same_device else "rtol 1e-4",
            "medias": checks, "coincide": coincide, "ok": coincide if same_device else True}


def evaluate_pytorch(cfg, smoke, device, eval_root, reevaluate):
    """Evaluate (or reuse) every S1-* / E8-* model with both test alphas. Returns the list of missing models."""
    count, official_n, seeds, _ = settings(cfg, smoke)
    eval_root.mkdir(parents=True, exist_ok=True)
    (eval_root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    save_json(eval_root / "env.json", environment(device))
    missing = []
    for _, _, spec in cells(cfg):
        for seed in seeds:
            root = model_root(spec, seed, smoke)
            run_dir = root / spec / f"seed{seed}"
            if not (run_dir / "model.pt").is_file():
                print(f"{spec} s{seed}: falta {run_dir / 'model.pt'} (no se evalúa)", flush=True)
                missing.append(f"{spec}/seed{seed}")
                continue
            folder = eval_root / "pytorch" / spec / f"seed{seed}"
            protocol = protocol_of(cfg, spec, seed, count, official_n, smoke, run_dir / "model.pt")
            if not reevaluate and (folder / "errores.npz").is_file() and (folder / "metrics.json").is_file():
                stored = json.loads((folder / "metrics.json").read_text(encoding="utf-8")).get("protocolo")
                if stored == protocol:
                    print(f"{spec} s{seed}: ya evaluada (usar --reevaluar para repetir)", flush=True)
                    continue
                print(f"{spec} s{seed}: el protocolo o el modelo cambió, se re-evalúa", flush=True)
            print(f"{spec} semilla {seed}: modelo {run_dir / 'model.pt'} ({device}, grilla {count} tareas, oficial "
                  f"{official_n})", flush=True)
            start = time.perf_counter()
            arrays, controls = evaluate_run(cfg, spec, seed, root, device, count, official_n)
            controls["errors_npz"] = control_errors_npz(spec, run_dir, arrays, cfg, device, smoke)
            controls["s1_resumen"] = control_s1_summary(spec, seed, arrays, cfg, device, smoke)
            for name, control in controls.items():
                print(f"  control {name}: {'OK' if control['ok'] else 'DISTINTO'} "
                      f"{json.dumps(control, ensure_ascii=False)[:400]}", flush=True)
            summary = {p: {alpha_text(a): {str(k): cell_stats(arrays[key(p, a, k)], cfg) for k in cfg["ks"]}
                           for a in cfg["test_alphas"]} for p in PROTOCOLS}
            for p in PROTOCOLS:
                for a in cfg["test_alphas"]:
                    texts = " / ".join(c["texto"] for c in summary[p][alpha_text(a)][str(TEX_K)]["pasos"])
                    print(f"  [{p}] K = {TEX_K} alpha_test {alpha_text(a):<6} pasos {list(SUMMARY_STEPS)}: {texts}",
                          flush=True)
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / "errores.npz", **arrays)
            save_json(folder / "metrics.json", {"spec": spec, "semilla": seed, "protocolo": protocol,
                                                "dispositivo": str(device), "controles": controls, "resumen": summary,
                                                "segundos": time.perf_counter() - start})
            save_json(folder / "env.json", environment(device))
    return missing


# ===================================================================================================== TF1


def tf1_train_alpha(folder, meta):
    """Training alpha of the authors' model, from its folder name (exp_string, main.py:307: '.updatelr<alpha>'),
    falling back to meta["alpha_train"] if neither checkpoint nor logs/ is present."""
    text = meta.get("checkpoint") or ""
    if not text and (folder / "logs").is_dir():
        text = " ".join(d.name for d in (folder / "logs").iterdir() if d.is_dir())
    match = UPDATELR.search(text)
    if match:
        return float(match.group(1))
    return float(meta["alpha_train"]) if meta.get("alpha_train") is not None else None


def parse_tf1_log(text):
    """'Iteration N: pre, post' lines of the authors' train.log (main.py:125-131)."""
    out = []
    for line in text.splitlines():
        match = TF1_LINE.match(line.strip())
        if match:
            out.append({"iteration": int(match.group(1)), "pre": float(match.group(2)), "post": float(match.group(3))})
    return out


def load_tf1(cfg, smoke, tf1_root, corridas):
    """{spec: {corridaN: {oficial_a<alpha>_k<K>: 600 x 11}}}, controls, missing cells and training logs.

    For each (spec, corrida) it reads the native run (run_oficial_tf1.run_folder) and the --salida folders
    tf1_root/test_alpha_<alpha>/<spec>/corrida<N>/; the test alpha of each mse_k<K>.npy comes from its metrics.json.
    A cell found twice is compared bit for bit."""
    runs, controls, missing, logs = {}, {}, [], {}
    for _, alpha_train, spec in cells(cfg):
        for c in corridas:
            native = tf1_run_folder(spec, c, smoke)
            folders = [native] + [tf1_root / f"test_alpha_{alpha_text(a)}" / spec / f"corrida{c}" for a in cfg["test_alphas"]]
            arrays = {}
            for folder in folders:
                if not (folder / "metrics.json").is_file():
                    continue
                meta = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
                trained = tf1_train_alpha(folder, meta)
                controls[f"tf1/{spec}/corrida{c}/alpha_train/{folder.as_posix()}"] = {
                    "esperado": alpha_train, "modelo": trained, "ok": trained is None or trained == alpha_train}
                for k in cfg["ks"]:
                    entry, npy = meta.get("mse", {}).get(str(k)), folder / f"mse_k{k}.npy"
                    if not isinstance(entry, dict) or not npy.is_file():
                        continue
                    alpha = float(entry["alpha_test"])
                    if not any(np.isclose(alpha, a, rtol=0, atol=1e-12) for a in cfg["test_alphas"]):
                        continue
                    name, values = key("oficial", alpha, k), np.load(npy)
                    if name in arrays:
                        controls[f"tf1/{spec}/corrida{c}/duplicada/{name}"] = {
                            "ok": bool(np.array_equal(arrays[name], values, equal_nan=True))}
                    else:
                        arrays[name] = values
            for a in cfg["test_alphas"]:
                for k in cfg["ks"]:
                    if key("oficial", a, k) not in arrays:
                        missing.append(f"{spec}/corrida{c}/alpha_test={alpha_text(a)}/K={k}")
            if arrays:
                runs.setdefault(spec, {})[f"corrida{c}"] = arrays
                controls[f"tf1/{spec}/corrida{c}/paso0"] = control_step0(arrays, cfg, ("oficial",))
            if (native / "train.log").is_file():
                points = parse_tf1_log((native / "train.log").read_text(encoding="utf-8", errors="replace"))
                if points:
                    logs.setdefault(spec, {})[f"corrida{c}"] = points
    return runs, controls, missing, logs


# ===================================================================================================== statistics


def cell_stats(mse, cfg):
    """Section 4 statistics of one tasks x steps matrix: per summary step the mean or "diverge (d/N)" (real N, step
    0 never counts), median, p10 and p90 (NaN = diverged); stability over steps 1-10; median, p10 and p90 per step."""
    thr = cfg["diverge_mse"]
    mse = np.asarray(mse, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # nanpercentile of an all-NaN step inside stability()
        st = stability(mse)
    with np.errstate(invalid="ignore"):
        bad = (~np.isfinite(mse[:, 1:]) | (mse[:, 1:] > thr)).any(axis=1)
    return {"n": int(len(mse)), "pasos": [step_cell(mse, s, thr) for s in SUMMARY_STEPS if s < mse.shape[1]],
            "mediana_por_paso": median_with_diverged(mse, axis=0).tolist(),
            "p10_por_paso": percentile_with_diverged(mse, 10, axis=0).tolist(),
            "p90_por_paso": percentile_with_diverged(mse, 90, axis=0).tolist(),
            "estabilidad": {"tareas_divergen": int(bad.sum()),
                            "tareas_no_finitas": int((~np.isfinite(mse[:, 1:])).any(axis=1).sum()),
                            "tareas_subida_10pc": st["tasks_with_increase"], "tareas_rebote_2x": st["tasks_rebound_2x"]}}


def pooled(spec_runs, names, name):
    """One matrix over the runs `names`, in that order (3 x N (task, run) pairs)."""
    return np.concatenate([spec_runs[n][name] for n in names])


def task_mean(spec_runs, name):
    """TF1: per-task mean over the corridas that have `name` (no paired seed); a task that diverges in one corrida
    counts as +inf."""
    present = [n for n in sorted(spec_runs) if name in spec_runs[n]]
    stack = np.stack([np.where(np.isnan(spec_runs[n][name]), np.inf, spec_runs[n][name]) for n in present])
    with np.errstate(invalid="ignore", over="ignore"):
        return stack.mean(axis=0)


def differences(code, runs, cfg, protocols):
    """Paired per-task differences (< 0: the first condition is better), steps 1, 5 and 10:
    - "alpha_train": E8 - S1 at a fixed alpha_test (PyTorch: seed i with seed i, pooled; TF1: per-task means);
    - "alpha_test": (test 0.001) - (test 0.01) for the same model (pooled runs and each run).
    Pairs missing either side are skipped (safe with partial TF1 runs)."""
    out = []
    by_method = {m: {a: spec for mm, a, spec in cells(cfg) if mm == m} for m in cfg["methods"]}
    low, high = sorted(cfg["test_alphas"])  # 0.001, 0.01
    for protocol in protocols:
        for k in cfg["ks"]:
            for method, specs in by_method.items():
                s1, e8 = specs[max(specs)], specs[min(specs)]  # 0.01 -> S1-*, 0.001 -> E8-*
                for alpha in cfg["test_alphas"]:
                    name = key(protocol, alpha, k)
                    if s1 not in runs or e8 not in runs:
                        continue
                    if code == "pytorch":
                        common = sorted(n for n in set(runs[s1]) & set(runs[e8])
                                        if name in runs[s1][n] and name in runs[e8][n])
                        groups = [("todas", common)] + [(n, [n]) for n in common] if common else []
                        pairs = [(g, pooled(runs[e8], names, name), pooled(runs[s1], names, name)) for g, names in groups]
                    else:
                        has_e8 = any(name in r for r in runs[e8].values())
                        has_s1 = any(name in r for r in runs[s1].values())
                        pairs = ([("media_por_tarea", task_mean(runs[e8], name), task_mean(runs[s1], name))]
                                 if has_e8 and has_s1 else [])
                    for group, a, b in pairs:
                        for step in PAIR_STEPS:
                            out.append({"tipo": "alpha_train", "codigo": code, "protocolo": protocol, "metodo": method,
                                        "k": k, "corrida": group, "a": f"{e8} (train 0.001)", "b": f"{s1} (train 0.01)",
                                        "alpha_test": alpha, **paired_task_difference(a, b, step)})
                for spec in (s1, e8):
                    if spec not in runs:
                        continue
                    low_name, high_name = key(protocol, low, k), key(protocol, high, k)
                    names = [n for n in sorted(runs[spec]) if low_name in runs[spec][n] and high_name in runs[spec][n]]
                    if not names:
                        continue
                    for group, group_names in [("todas", names)] + [(n, [n]) for n in names]:
                        a = pooled(runs[spec], group_names, low_name)
                        b = pooled(runs[spec], group_names, high_name)
                        for step in PAIR_STEPS:
                            out.append({"tipo": "alpha_test", "codigo": code, "protocolo": protocol, "metodo": method,
                                        "k": k, "corrida": group, "a": f"{spec} test {alpha_text(low)}",
                                        "b": f"{spec} test {alpha_text(high)}",
                                        "alpha_train": float(load_config(spec)["training"]["alpha"]),
                                        **paired_task_difference(a, b, step)})
    return out


def summaries(code, runs, cfg, protocols):
    """{protocol: {method: {K: {"<a_train>/<a_test>": {"todas": stats, run: stats}}}}} for the runs present."""
    out = {}
    for protocol in protocols:
        for method, alpha_train, spec in cells(cfg):
            if spec not in runs:
                continue
            names = sorted(runs[spec])
            for k in cfg["ks"]:
                for alpha in cfg["test_alphas"]:
                    name = key(protocol, alpha, k)
                    present = [n for n in names if name in runs[spec][n]]
                    if not present:
                        continue
                    item = {"spec": spec, "corridas": present,
                            "todas": cell_stats(pooled(runs[spec], present, name), cfg)}
                    item.update({n: cell_stats(runs[spec][n][name], cfg) for n in present})
                    (out.setdefault(protocol, {}).setdefault(method, {}).setdefault(str(k), {})
                     [f"{alpha_text(alpha_train)}/{alpha_text(alpha)}"]) = item
    return out


# ===================================================================================================== controls


def config_differences(a, b, prefix=""):
    """Flat sorted list of the keys whose values differ; evaluation.alpha_by_k counts as one value."""
    out = []
    for name in sorted(set(a) | set(b)):
        if f"{prefix}{name}" == "evaluation.alpha_by_k":
            if a.get(name) != b.get(name):
                out.append("evaluation.alpha_by_k")
        elif isinstance(a.get(name), dict) and isinstance(b.get(name), dict):
            out += config_differences(a[name], b[name], f"{prefix}{name}.")
        elif a.get(name) != b.get(name):
            out.append(f"{prefix}{name}")
    return out


def control_training_configs(cfg, smoke, seeds):
    """Control 4: config.yaml of each E8-* run = that of S1-* (same seed) but for spec, training.alpha (0.001) and
    evaluation.alpha_by_k (0.001); in a real run smoke is False and env.json["device"] is that of S1-*."""
    out = {}
    expected = ["evaluation.alpha_by_k", "spec", "training.alpha"]
    smoke_keys = {"training.iterations", "evaluation.tasks", "smoke"}
    for method, alpha_train, spec in cells(cfg):
        if not spec.startswith("E8-"):
            continue
        s1 = cfg["train_specs"][method][0.01]
        for seed in seeds:
            root = model_root(spec, seed, smoke)
            run = root / spec / f"seed{seed}"
            if not (run / "config.yaml").is_file():
                out[f"{spec}/seed{seed}"] = {"estado": "sin corrida", "ok": True}
                continue
            ours = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
            s1_run = model_root(s1, seed, smoke) / s1 / f"seed{seed}"
            theirs = (yaml.safe_load((s1_run / "config.yaml").read_text(encoding="utf-8"))
                      if (s1_run / "config.yaml").is_file() else {**load_config(s1), "seed": seed})
            diff = config_differences(as_json(ours), as_json(theirs))
            if smoke:
                diff = [d for d in diff if d not in smoke_keys]
            expected_alphas = {str(k): 0.001 for k in cfg["ks"]}
            got_alphas = {str(k): float(v) for k, v in ours["evaluation"]["alpha_by_k"].items()}
            values = ours["training"]["alpha"] == 0.001 and got_alphas == expected_alphas
            item = {"diferencias": diff, "valores_e8": values, "comparado_con": (s1_run / "config.yaml").as_posix()}
            ok = diff == expected and values
            if not smoke:
                dev = lambda p: json.loads((p / "env.json").read_text(encoding="utf-8")).get("device") \
                    if (p / "env.json").is_file() else None
                run_dev, s1_dev = dev(run), dev(s1_run)
                item.update(smoke=ours.get("smoke"), dispositivo=run_dev, dispositivo_s1=s1_dev)
                ok = ok and ours.get("smoke") is False and run_dev is not None and run_dev == s1_dev
            item["ok"] = bool(ok)
            out[f"{spec}/seed{seed}"] = item
    return out


# ===================================================================================================== tables


CSV_HEADER = ["tipo", "codigo", "protocolo", "metodo", "spec", "alpha_train", "alpha_test", "k", "corrida", "paso",
              "n", "texto", "media", "mediana", "p10", "p90", "divergen_paso", "tareas_divergen_1_10",
              "tareas_no_finitas_1_10", "tareas_subida_10pc", "tareas_rebote_2x", "comparacion", "mediana_diferencia",
              "fraccion_a_mejor", "ambas_divergen"]


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow({h: row.get(h, "") for h in header})


def table_rows(code, summary, diffs):
    rows, stab = [], []
    for protocol, methods in summary.items():
        for method, by_k in methods.items():
            for k, by_cell in by_k.items():
                for cell, item in by_cell.items():
                    alpha_train, alpha_test = cell.split("/")
                    for run in ["todas"] + item["corridas"]:
                        stats = item[run]
                        st = stats["estabilidad"]
                        base = {"codigo": code, "protocolo": protocol, "metodo": method, "spec": item["spec"],
                                "alpha_train": alpha_train, "alpha_test": alpha_test, "k": k, "corrida": run,
                                "n": stats["n"], "tareas_divergen_1_10": st["tareas_divergen"],
                                "tareas_no_finitas_1_10": st["tareas_no_finitas"],
                                "tareas_subida_10pc": st["tareas_subida_10pc"], "tareas_rebote_2x": st["tareas_rebote_2x"]}
                        stab.append(base)
                        for c in stats["pasos"]:
                            rows.append({**base, "tipo": "metricas", "paso": c["paso"], "texto": c["texto"],
                                         "media": fmt(c["media"]), "mediana": fmt(c["mediana"]), "p10": fmt(c["p10"]),
                                         "p90": fmt(c["p90"]), "divergen_paso": c["diverge"]})
    for d in diffs:
        rows.append({"tipo": f"diferencia_{d['tipo']}", "codigo": d["codigo"], "protocolo": d["protocolo"],
                     "metodo": d["metodo"], "k": d["k"], "corrida": d["corrida"], "paso": d["paso"], "n": d["n"],
                     "alpha_train": alpha_text(d["alpha_train"]) if "alpha_train" in d else "",
                     "alpha_test": alpha_text(d["alpha_test"]) if "alpha_test" in d else "",
                     "comparacion": f"{d['a']} - {d['b']}", "mediana_diferencia": fmt(d["mediana_diferencia"]),
                     "fraccion_a_mejor": fmt(d["fraccion_a_mejor"]), "ambas_divergen": d["ambas_divergen"]})
    return rows, stab


def _tex(text):
    """A number in math mode (minus signs, infinity and exponents stay pdflatex-safe); words stay as text."""
    if not text or text.startswith("diverge"):
        return text or "--"
    return "$" + text.replace("inf", r"\infty") + "$"


def write_tex_2x2(path, all_summaries, cfg):
    """Compact table: K = 5, official protocol, steps 1, 5 and 10, mean (or "diverge (d/N)") and median per cell, all
    runs pooled, both codes; Table 2 of the paper below, only as a reference."""
    ncols = 4 + 2 * len(TEX_STEPS)
    head = ["Código", "Método", r"$\alpha$ entren.", r"$\alpha$ test"]
    for s in TEX_STEPS:
        head += [f"media paso {s}", f"mediana paso {s}"]
    lines = [r"% Experimento E8: K = 5, protocolo oficial (main.py test()), todas las",
             r"% corridas juntas. La Tabla 2 del paper va solo como referencia (no dice con qué alpha se hizo).",
             r"\begin{tabular}{llll" + "r" * (ncols - 4) + "}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    for code, summary in all_summaries.items():
        for method in cfg["methods"]:
            by_cell = summary.get("oficial", {}).get(method, {}).get(str(TEX_K), {})
            for alpha_train in sorted({a for m, a, _ in cells(cfg) if m == method}, reverse=True):
                for alpha_test in sorted(cfg["test_alphas"], reverse=True):
                    item = by_cell.get(f"{alpha_text(alpha_train)}/{alpha_text(alpha_test)}")
                    row = [CODE_LABEL[code], method, f"${alpha_text(alpha_train)}$", f"${alpha_text(alpha_test)}$"]
                    for s in TEX_STEPS:
                        c = next((c for c in item["todas"]["pasos"] if c["paso"] == s), None) if item else None
                        row += [_tex(c["texto"]), _tex(fmt(c["mediana"], 3))] if c else ["--", "--"]
                    lines.append(" & ".join(row) + r" \\")
        lines.append(r"\midrule")
    paper = TABLE2["S1-MAML"]
    row = ["Paper (Tabla 2)", "MAML", "--", "--"]
    for s in TEX_STEPS:
        row += [_tex(fmt(paper[TABLE2_STEPS.index(s)], 3)) if s in TABLE2_STEPS else "--", "--"]
    lines += [" & ".join(row) + r" \\", r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tex_stability(path, all_summaries, cfg):
    """Per-task stability, steps 1-10, official protocol, every K, all runs pooled."""
    head = ["Código", "Método", "$K$", r"$\alpha$ entren.", r"$\alpha$ test", "tareas", "divergen", "no finitas",
            r"suben $>10\%$", r"rebote $>2\times$"]
    lines = [r"% E8: estabilidad por tarea (pasos 1--10, sin el paso 0), protocolo oficial, todas las corridas juntas.",
             r"\begin{tabular}{lllll" + "r" * (len(head) - 5) + "}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    for code, summary in all_summaries.items():
        for method in cfg["methods"]:
            for k in cfg["ks"]:
                by_cell = summary.get("oficial", {}).get(method, {}).get(str(k), {})
                for cell, item in by_cell.items():
                    alpha_train, alpha_test = cell.split("/")
                    st, n = item["todas"]["estabilidad"], item["todas"]["n"]
                    lines.append(" & ".join([CODE_LABEL[code], method, str(k), f"${alpha_train}$", f"${alpha_test}$",
                                             str(n), str(st["tareas_divergen"]), str(st["tareas_no_finitas"]),
                                             str(st["tareas_subida_10pc"]), str(st["tareas_rebote_2x"])]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ===================================================================================================== figures


def save(fig, figures, name):
    for ext in ("pdf", "png"):
        fig.savefig(figures / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _draw_median(ax, values, top_marks, **style):
    """Median curve on a log axis; a diverged step (+inf) is drawn later as a triangle at the top of the axis."""
    values = np.asarray(values, dtype=np.float64)
    finite = np.where(np.isfinite(values), values, np.nan)
    ax.plot(np.arange(len(values)), finite, **style)
    top_marks += [(s, style.get("color")) for s in np.flatnonzero(~np.isfinite(values))]
    return [v for v in finite if np.isfinite(v) and v > 0]


def _finish_log_axis(ax, finite, top_marks):
    if not finite:
        return
    lo, hi = min(finite), max(finite)
    top = hi * 4 if top_marks else hi * 2
    ax.set_yscale("log")
    ax.set_ylim(lo / 2, top)
    for step, color in top_marks:
        ax.plot(step, top / 1.4, marker="^", color=color, ms=6, ls="none")


def curves_figure(figures, runs_by_code, cfg, protocol, name, n_tasks=None):
    """Median MSE per task (log axis) vs steps 0..10: rows = method, columns = K, one curve per 2 x 2 cell
    (color = alpha_train, line and marker = alpha_test). One code: thick = runs pooled, thin = each run; comparativa:
    PyTorch filled markers, TF1 hollow markers and thinner line, runs pooled."""
    codes = list(runs_by_code)
    fig, axes = plt.subplots(len(cfg["methods"]), len(cfg["ks"]), figsize=(4.2 * len(cfg["ks"]), 3.3 * len(cfg["methods"])),
                             sharex=True, squeeze=False)
    for r, method in enumerate(cfg["methods"]):
        for c, k in enumerate(cfg["ks"]):
            ax, finite, marks = axes[r, c], [], []
            for code in codes:
                runs = runs_by_code[code]
                for m, alpha_train, spec in cells(cfg):
                    if m != method or spec not in runs:
                        continue
                    for alpha in cfg["test_alphas"]:
                        name_ = key(protocol, alpha, k)
                        names = [n for n in sorted(runs[spec]) if name_ in runs[spec][n]]
                        if not names:
                            continue
                        ls, marker = TEST_STYLE[alpha]
                        color = TRAIN_COLOR[alpha_train]
                        if len(codes) == 1 and len(names) > 1:
                            for n in names:
                                finite += _draw_median(ax, median_with_diverged(runs[spec][n][name_], axis=0), [],
                                                       color=color, ls=ls, lw=.6, alpha=.35)
                        hollow = code == "tf1" and len(codes) > 1
                        label = (f"train {alpha_text(alpha_train)}, test {alpha_text(alpha)}"
                                 + (f" ({CODE_LABEL[code]})" if len(codes) > 1 else ""))
                        finite += _draw_median(ax, median_with_diverged(pooled(runs[spec], names, name_), axis=0), marks,
                                               color=color, ls=ls, lw=1.1 if hollow else 1.7, marker=marker, ms=4,
                                               mfc="white" if hollow else color, label=label)
            _finish_log_axis(ax, finite, marks)
            ax.set_title(f"{method}, K = {k}")
            ax.set_xticks(range(0, cfg["steps"] + 1, 2))
            if c == 0:
                ax.set_ylabel("MSE (mediana por tarea)")
            if r == len(cfg["methods"]) - 1:
                ax.set_xlabel("pasos de gradiente")
    handles, labels = [], []
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    handles.append(plt.Line2D([], [], marker="^", color="#444444", ls="none"))
    labels.append("mediana divergente (+inf)")
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), bbox_to_anchor=(.5, -.06), fontsize=8)
    grid_n = f"{(n_tasks or cfg['grid_tasks']):,}".replace(",", " ")
    proto = "oficial (main.py test())" if protocol == "oficial" else f"grilla ({grid_n} tareas, {cfg['grid_points']} x)"
    fig.suptitle(f"E8: alpha de entrenamiento x alpha de test, {' contra '.join(CODE_LABEL[c] for c in codes)}, "
                 f"protocolo {proto}", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    save(fig, figures, f"fig_e8_curvas_{name}")


def divergence_figure(figures, runs_by_code, cfg, protocols, name):
    """K = 5: % of tasks that diverge (MSE > diverge_mse or not finite at some step 1-10; hatched: not finite), per
    method and 2 x 2 cell, runs pooled. One panel per protocol; with two codes, side by side (official protocol)."""
    codes = list(runs_by_code)
    fig, axes = plt.subplots(1, len(protocols), figsize=(6.5 * len(protocols), 3.8), squeeze=False)
    groups = [(m, a, spec, t) for m, a, spec in cells(cfg) for t in cfg["test_alphas"]]
    width = .8 / len(codes)
    thr = cfg["diverge_mse"]
    for p, protocol in enumerate(protocols):
        ax = axes[0, p]
        for ci, code in enumerate(codes):
            runs = runs_by_code[code]
            for gi, (method, alpha_train, spec, alpha) in enumerate(groups):
                name_ = key(protocol, alpha, FIGURE_K)
                names = [n for n in sorted(runs.get(spec, {})) if name_ in runs[spec][n]]
                if not names:
                    continue
                mse = pooled(runs[spec], names, name_)
                with np.errstate(invalid="ignore"):
                    bad = (~np.isfinite(mse[:, 1:]) | (mse[:, 1:] > thr)).any(axis=1)
                nonfinite = (~np.isfinite(mse[:, 1:])).any(axis=1)
                x = gi - .4 + width * (ci + .5)
                color = TRAIN_COLOR[alpha_train]
                ax.bar(x, 100 * bad.mean(), width * .9, color=color, alpha=1 if alpha == 0.01 else .55,
                       edgecolor="#333333" if code == "tf1" else color, lw=1.2 if code == "tf1" else 0)
                ax.bar(x, 100 * nonfinite.mean(), width * .9, color="none", hatch="///", edgecolor="#333333", lw=0)
                ax.text(x, 100 * bad.mean(), f"{int(bad.sum())}/{len(bad)}", ha="center", va="bottom", fontsize=6,
                        rotation=90)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{m}\ntr {alpha_text(a)}\nte {alpha_text(t)}" for m, a, _, t in groups], fontsize=7)
        ax.set_ylabel("% de tareas que divergen (pasos 1-10)")
        ax.set_title(f"K = {FIGURE_K}, protocolo {protocol}" + (f", {CODE_LABEL[codes[0]]}" if len(codes) == 1 else ""))
        ax.margins(y=.25)
        ax.set_ylim(0, max(ax.get_ylim()[1], 1.0))
    handles = [plt.Rectangle((0, 0), 1, 1, color=TRAIN_COLOR[0.01], label="train 0.01"),
               plt.Rectangle((0, 0), 1, 1, color=TRAIN_COLOR[0.001], label="train 0.001"),
               plt.Rectangle((0, 0), 1, 1, color="#999999", alpha=.55, label="test 0.001 (claro)"),
               plt.Rectangle((0, 0), 1, 1, facecolor="none", hatch="///", edgecolor="#333333", label="no finitas")]
    if len(codes) > 1:
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="#dddddd", edgecolor="#333333", lw=1.2,
                                     label="borde: autores (TF1); a la izquierda, PyTorch"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(.5, -.06), fontsize=8)
    fig.suptitle(f"Tareas divergentes (MSE > {thr:g} o no finito en algún paso 1-10), todas las corridas juntas; "
                 f"texto: d/N", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    save(fig, figures, f"fig_e8_divergencias_{name}")


def pytorch_training_curves(cfg, smoke, seeds):
    """{spec: {seedN: [{"iteration", "pre", "post", "val_post"}]}} from metrics.json of the training runs."""
    out = {}
    for _, _, spec in cells(cfg):
        for seed in seeds:
            path = model_root(spec, seed, smoke) / spec / f"seed{seed}" / "metrics.json"
            if not path.is_file():
                continue
            metrics = json.loads(path.read_text(encoding="utf-8"))
            val = {v["iteration"]: v["validation_loss"] for v in metrics.get("validation_curve", [])}
            points = [{"iteration": h["iteration"], "pre": h["pre_update_loss"], "post": h["loss"],
                       "val_post": val.get(h["iteration"])} for h in metrics.get("training_curve", [])]
            if points:
                out.setdefault(spec, {})[f"seed{seed}"] = points
    return out


def training_figure(figures, curves_by_code, cfg, name):
    """Training loss before and after adapting (rows = method, columns = before / after), E8-* (alpha_train 0.001)
    against S1-* (0.01). One code: thin = each run, thick = mean over runs; comparativa: PyTorch solid, TF1 dashed."""
    codes = list(curves_by_code)
    columns = [("pre", "antes de adaptar"), ("post", "después de adaptar")]
    fig, axes = plt.subplots(len(cfg["methods"]), len(columns), figsize=(11, 3.3 * len(cfg["methods"])), squeeze=False)
    for r, method in enumerate(cfg["methods"]):
        for c, (field, title) in enumerate(columns):
            ax = axes[r, c]
            for code in codes:
                for m, alpha_train, spec in cells(cfg):
                    runs = curves_by_code[code].get(spec, {})
                    if m != method or not runs:
                        continue
                    color = TRAIN_COLOR[alpha_train]
                    ls = "--" if code == "tf1" and len(codes) > 1 else "-"
                    if len(codes) == 1:
                        for points in runs.values():
                            ax.plot([p["iteration"] for p in points], [p[field] for p in points], color=color, lw=.5,
                                    alpha=.35)
                    iters = sorted(set.intersection(*[{p["iteration"] for p in pts} for pts in runs.values()]))
                    if iters:
                        mean = [np.mean([next(p[field] for p in pts if p["iteration"] == i) for pts in runs.values()])
                                for i in iters]
                        ax.plot(iters, mean, color=color, ls=ls, lw=1.6, marker="o" if len(iters) < 3 else None,
                                label=f"{spec} (train {alpha_text(alpha_train)})"
                                      + (f", {CODE_LABEL[code]}" if len(codes) > 1 else "") + f", {len(runs)} corrida{'s' if len(runs) > 1 else ''}")
                    if code == "pytorch" and field == "post" and len(codes) == 1:
                        val = [(p["iteration"], p["val_post"]) for pts in [next(iter(runs.values()))] for p in pts
                               if p["val_post"] is not None]
                        if val:
                            ax.plot(*zip(*val), color=color, ls=":", lw=1, label=f"{spec}: validación (1.ª corrida)")
            ax.set_yscale("log")
            ax.set_title(f"{method}: pérdida {title}")
            ax.set_xlabel("iteración")
            if c == 0:
                ax.set_ylabel("MSE de entrenamiento")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)
    where = " contra ".join(CODE_LABEL[c] for c in codes)
    fig.suptitle(f"E8: curvas de entrenamiento, {where} (PyTorch: media cada 100 iteraciones; autores: cada 1 000)",
                 fontsize=9)
    fig.tight_layout()
    save(fig, figures, f"fig_e8_entrenamiento_{name}")


# ===================================================================================================== report


def load_pytorch(eval_root, cfg, seeds):
    """{spec: {seedN: arrays}} and {spec/seedN: controls} from the evaluation cache (only the configured seeds)."""
    runs, controls = {}, {}
    for _, _, spec in cells(cfg):
        for seed in seeds:
            folder = eval_root / "pytorch" / spec / f"seed{seed}"
            if not (folder / "errores.npz").is_file():
                continue
            with np.load(folder / "errores.npz") as data:
                runs.setdefault(spec, {})[folder.name] = {k: data[k] for k in data.files}
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            for name, control in metrics.get("controles", {}).items():
                controls[f"pytorch/{spec}/{folder.name}/{name}"] = control
    return runs, controls


def report(cfg, smoke, eval_root, tf1_root, figures, missing_pytorch):
    count, official_n, seeds, corridas = settings(cfg, smoke)
    figures.mkdir(parents=True, exist_ok=True)
    pt_runs, controls = load_pytorch(eval_root, cfg, seeds)
    tf1_runs, tf1_controls, tf1_missing, tf1_logs = load_tf1(cfg, smoke, tf1_root, corridas)
    controls.update(tf1_controls)
    controls.update({f"config/{name}": c for name, c in control_training_configs(cfg, smoke, seeds).items()})
    missing_pt = sorted(set(missing_pytorch) | {f"{spec}/seed{s}" for _, _, spec in cells(cfg) for s in seeds
                                                if f"seed{s}" not in pt_runs.get(spec, {})})
    runs = {"pytorch": pt_runs, "tf1": tf1_runs}
    runs = {code: r for code, r in runs.items() if r}
    protocols = {"pytorch": list(PROTOCOLS), "tf1": ["oficial"]}
    all_summaries, diffs = {}, []
    for code, code_runs in runs.items():
        all_summaries[code] = summaries(code, code_runs, cfg, protocols[code])
        diffs += differences(code, code_runs, cfg, protocols[code])
    rows, stab = [], []
    for code, summary in all_summaries.items():
        r, s = table_rows(code, summary, [d for d in diffs if d["codigo"] == code])
        rows += r
        stab += s
    write_csv(figures / "tab_e8_2x2.csv", CSV_HEADER, rows)
    write_csv(figures / "tab_e8_estabilidad.csv", ["codigo", "protocolo", "metodo", "spec", "alpha_train",
                                                   "alpha_test", "k", "corrida", "n", "tareas_divergen_1_10",
                                                   "tareas_no_finitas_1_10", "tareas_subida_10pc", "tareas_rebote_2x"],
              stab)
    write_tex_2x2(figures / "tab_e8_2x2.tex", all_summaries, cfg)
    write_tex_stability(figures / "tab_e8_estabilidad.tex", all_summaries, cfg)
    if "pytorch" in runs:
        curves_figure(figures, {"pytorch": runs["pytorch"]}, cfg, "grilla", "pytorch", n_tasks=count)
        divergence_figure(figures, {"pytorch": runs["pytorch"]}, cfg, ["oficial", "grilla"], "pytorch")
    if "tf1" in runs:
        curves_figure(figures, {"tf1": runs["tf1"]}, cfg, "oficial", "tf1", n_tasks=official_n)
    if {"pytorch", "tf1"} <= set(runs):
        curves_figure(figures, runs, cfg, "oficial", "comparativa", n_tasks=official_n)
        divergence_figure(figures, runs, cfg, ["oficial"], "comparativa")
    training = {"pytorch": pytorch_training_curves(cfg, smoke, seeds), "tf1": tf1_logs}
    training = {code: c for code, c in training.items() if c}
    for code, curves in training.items():
        training_figure(figures, {code: curves}, cfg, code)
    if {"pytorch", "tf1"} <= set(training):
        training_figure(figures, training, cfg, "comparativa")
    failed = sorted(name for name, c in controls.items() if not c.get("ok", True))
    resumen = {"smoke": smoke, "config": as_json(cfg), "tareas": {"grilla": count, "oficial": official_n},
               "codigos": sorted(runs), "faltan": {"pytorch": missing_pt, "tf1": tf1_missing},
               "controles": {"ok": not failed, "distintos": failed, "detalle": controls},
               "celdas": all_summaries, "diferencias": diffs,
               "tabla2_referencia": {"metodo": "MAML", "k": 5, "pasos": list(TABLE2_STEPS), "mse": list(TABLE2["S1-MAML"]),
                                     "nota": "solo referencia: el paper no dice con qué alpha (D2, D5)"},
               "curvas_entrenamiento": {code: {spec: sorted(r) for spec, r in c.items()} for code, c in training.items()}}
    save_json(figures / "e8_resumen.json", resumen)
    print_report(resumen, cfg)
    return failed


def print_report(resumen, cfg):
    detail = resumen["controles"]["detalle"]
    print(f"\nControles: {len(detail) - len(resumen['controles']['distintos'])}/{len(detail)} OK"
          + (f"; DISTINTOS: {resumen['controles']['distintos']}" if resumen["controles"]["distintos"] else ""), flush=True)
    for code, missing in resumen["faltan"].items():
        if missing:
            print(f"Faltan ({CODE_LABEL[code]}): {len(missing)}: {missing[:8]}{' ...' if len(missing) > 8 else ''}",
                  flush=True)
    for code, summary in resumen["celdas"].items():
        print(f"\n[{CODE_LABEL[code]}] protocolo oficial, K = {TEX_K}, todas las corridas juntas: pasos "
              f"{list(SUMMARY_STEPS)} media o diverge (mediana) | tareas que divergen 1-10", flush=True)
        for method, by_k in summary.get("oficial", {}).items():
            for cell, item in by_k.get(str(TEX_K), {}).items():
                s = item["todas"]
                cells_text = " / ".join(f"{c['texto']} ({fmt(c['mediana'], 3)})" for c in s["pasos"])
                print(f"  {method:<7} train/test {cell:<12} {cells_text} | divergen "
                      f"{s['estabilidad']['tareas_divergen']}/{s['n']}", flush=True)
    print(f"  (Tabla 2 del paper, MAML K = 5, pasos 1/5/10, solo referencia: "
          f"{' / '.join(str(v) for v in TABLE2['S1-MAML'])})", flush=True)


# ===================================================================================================== main


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--smoke", action="store_true", help="20 tareas, semilla y corrida 0")
    parser.add_argument("--solo-reporte", action="store_true",
                        help="solo tablas y figuras desde los .npz / .npy guardados, sin evaluar modelos")
    parser.add_argument("--reevaluar", action="store_true", help="re-evaluar aunque la corrida ya esté evaluada")
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    check_config(cfg)
    eval_root, tf1_root, figures = output_paths(args.smoke)
    figures.mkdir(parents=True, exist_ok=True)
    missing = []
    with log_to_file(figures / "eval.log", append=True):
        if not args.solo_reporte:
            device = get_device(args.device)
            if device.type == "cpu":
                torch.set_num_threads(1)
            missing = evaluate_pytorch(cfg, args.smoke, device, eval_root, args.reevaluar)
        failed = report(cfg, args.smoke, eval_root, tf1_root, figures, missing)
    print(figures)
    if failed:
        raise SystemExit(f"Controles distintos: {failed}")


if __name__ == "__main__":
    main()
