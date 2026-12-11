"""Experiment E5: sensitivity to the test step size alpha. Evaluation only.

    uv run python scripts/eval_e5_alpha.py --dominio todos --smoke               # smoke (CPU), both domains
    uv run python scripts/eval_e5_alpha.py --dominio sinusoides --device cuda    # PC with the 4060
    uv run python scripts/eval_e5_alpha.py --dominio nav2d --device cuda
    uv run python scripts/eval_e5_alpha.py --dominio todos --solo-reporte        # tables and figures from the .npz
    uv run python scripts/eval_e5_alpha.py --dominio nav2d --reevaluar           # evaluate again finished runs

Sinusoids (configs/E5-ALPHA.yaml, block `sinusoides`): S1-MAML, S1-FOMAML, S1-PRE and S1-ORACLE (seeds 0-2,
model "last") adapted with K in {5, 10, 20}, steps 0..10, with one list of alphas per variant: "Fijo" (the same
alpha in the 10 steps, grid {0.0001, 0.001, 0.005, 0.01, 0.02, 0.05}), "Mitad" (alpha of S1 in step 1 and half
of it in steps 2-10) and, for S1-ORACLE only, "Sin adaptar" (alpha = 0). Both protocols of S1: the grid (1 000
tasks, 100 fixed points, nested supports) and the official one (copy of main.py test(), 600 tasks, 2K points).
Nav2D (block `nav2d`): 12 specs x 3 seeds, protocol of test_maml_point.py (40 official goals, 40 trajectories,
steps 0..4, termination and reward of each spec) with alpha_first in {0.025, 0.05, 0.1, 0.2, 0.5, 1.0} and the
modes "mitad" (alpha_rest = alpha_first / 2) and "fijo" (alpha_rest = alpha_first).

Reads only the models it evaluates (results/01_sinusoides/<spec>/seed<N>/model.pt; results/02_nav2d/ and
results/03_experimentos/{E1,E9}/, model.pt). The report reads this experiment's own files and, for the optional
authors' column, the mse_k*.npy of results/03_experimentos/E5/sinusoides/tf1/alpha_<alpha>/ (run_oficial_tf1.py
--salida) and of results/01_sinusoides/oficial_tf1/ (the "Base" alpha of each spec and K).
The controls against S1 / Nav2D / E1 / E9 read their summaries in figures/ only if present.
Output: results/03_experimentos/E5/{sinusoides,nav2d}/...; tables, figures, summaries and logs in
figures/03_experimentos/E5/ (smoke: results/smoke/... and figures/smoke/...).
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
                                 load_nav2d_model, paired_difference, per_goal)
from maml.experiment_sinusoid import (S1_ROOT, evaluate_official_tasks, evaluate_tasks, load_s1_model,  # noqa: E402
                                    paired_task_difference, run_folder, step_cell)
from maml.common import environment, get_device, load_config, log_to_file, save_json  # noqa: E402
from maml.sinusoid import sample_tasks  # noqa: E402
from maml.sinusoid_eval import _evaluate_grid, _evaluate_official, median_with_diverged, stability  # noqa: E402
from maml.sinusoid_report import METHODS, TABLE2, TABLE2_STEPS, plt  # noqa: E402  (Agg backend and style)

CONFIG = Path("configs") / "E5-ALPHA.yaml"
TF1_S1 = S1_ROOT / "oficial_tf1"
PROTOCOLS = ("grilla", "oficial")
CODE_LABEL = {"pytorch": "PyTorch", "tf1": "autores (TF1)"}
NPZ_KEYS = ("goals", "returns", "returns_other", "lengths", "final_distance", "terminated", "other_reward")
# Nav2D colors: those of fig_e3 / fig_e4 (make_point_plots.py for MAML / PRE / RANDOM)
NAV_STYLE = {"E9-N2-100IT": ("g", "-", "o"), "E9-N2-COD": ("#0284c7", "-", "D"), "N2-MAML": ("#15803d", ":", "o"),
             "E1-N2-FOMAML-100IT": ("#d97706", "-", "s"), "E1-N2-FOMAML": ("#d97706", ":", "s"),
             "N2-PRE": ("b", "--", "s"), "N2-RANDOM": ("k", ":", "^"),
             "N1-MAML": ("#be123c", ":", "v"), "N1-MAML-ADAM": ("#be123c", "-", "P")}


def fmt(value, digits=4):
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    value = float(value)
    return "inf" if np.isinf(value) else "nan" if np.isnan(value) else f"{value:.{digits}g}"


def alpha_text(alpha):
    return f"{float(alpha):g}"


def as_json(data):
    """Normalize as JSON (keys become text) before comparing with something read from a JSON."""
    return json.loads(json.dumps(data))


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)


def tex_escape(text):
    return str(text).replace("_", r"\_").replace("%", r"\%")


def tex_number(value, digits=3):
    text = fmt(value, digits)
    return r"$\infty$" if text == "inf" else "---" if text in ("", "nan") else f"${text}$"


def merge_summary(out, domain, summary):
    """e5_resumen.json: one block per domain, so evaluating one domain never erases the other."""
    path = out / "e5_resumen.json"
    merged = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    merged[domain] = summary
    save_json(path, merged)


# =========================================================================================== sinusoids


def s1_root_for(spec, seed, smoke):
    """In smoke, the real models if they are there, else the smoke models of run_sinusoid.py --smoke."""
    if smoke and not (run_folder(spec, seed) / "model.pt").is_file():
        return S1_ROOT / "smoke"
    return S1_ROOT


def sin_settings(cfg, smoke):
    """(fixed alphas, K, grid tasks, official tasks, seeds) of a normal or smoke run."""
    scfg, sm = cfg["sinusoides"], cfg["smoke"]
    if smoke:
        return sm["sinusoides_alphas"], sm["sinusoides_ks"], sm["sinusoides_tasks"], sm["sinusoides_tasks"], sm["seeds"]
    return scfg["fixed_alphas"], scfg["ks"], scfg["grid_tasks"], scfg["official_tasks"], scfg["seeds"]


def base_alpha(spec, k):
    """The test alpha of the replication (configs/S1-*.yaml; S1-PRE from the legends)."""
    return float(load_config(spec)["evaluation"]["alpha_by_k"][k])


def fixed_name(alpha):
    return f"fijo_{alpha_text(alpha)}"


def sin_variants(scfg, spec, k, fixed_alphas):
    """{variant: list of 10 alphas} of one (spec, K): Fijo grid, Mitad (Base, then Base / 2) and, for the
    oracle, Sin adaptar (alpha = 0)."""
    steps = scfg["steps"]
    out = {fixed_name(a): [float(a)] * steps for a in fixed_alphas}
    if scfg["include_half"]:
        base = base_alpha(spec, k)
        out["mitad"] = [base] + [base / 2] * (steps - 1)
    if scfg["oracle_unadapted"] and load_config(spec)["model"].get("oracle", False):
        out["sin_adaptar"] = [0.0] * steps
    return out


def variant_label(name, alphas=None):
    if name == "mitad":
        return f"Mitad {alpha_text(alphas[0])}/{alpha_text(alphas[1])}" if alphas else "Mitad"
    if name == "sin_adaptar":
        return "Sin adaptar"
    return f"Fijo {name.removeprefix('fijo_')}"


def sin_protocol(scfg, spec, fixed_alphas, ks, count, official_n, smoke, model_path):
    """What decides the numbers of one run (compared as JSON to reuse it)."""
    return as_json({"spec": spec, "ks": ks, "variantes": {str(k): sin_variants(scfg, spec, k, fixed_alphas) for k in ks},
                    "steps": scfg["steps"], "grid_tasks": count, "grid_points": scfg["grid_points"],
                    "grid_seed": scfg["grid_seed"], "official_tasks": official_n, "smoke": smoke, "modelo": model_path})


def evaluate_sin_run(scfg, spec, seed, s1_root, device, fixed_alphas, ks, count, official_n):
    """Every variant, K and protocol for one S1 model. Returns (arrays for errores.npz, info)."""
    model, run_cfg = load_s1_model(spec, seed, device, s1_root)
    s1 = load_config(spec)  # the task distribution and the S1 protocol (for the control)
    oracle = run_cfg["model"].get("oracle", False)
    tasks = sample_tasks(s1["task"], count, max(s1["evaluation"]["alpha_by_k"]),
                         torch.Generator().manual_seed(scfg["grid_seed"]))  # the S1 grid tasks (_evaluate_grid)
    lo, hi = s1["task"]["x"]
    grid = torch.linspace(lo, hi, scfg["grid_points"], device=device).reshape(1, -1, 1)
    arrays = {"grilla_amplitud": tasks.amplitude.flatten().numpy(), "grilla_fase": tasks.phase.flatten().numpy(),
              "grilla_x": tasks.x[..., 0].numpy()}
    seconds, variants = {}, {}
    for k in ks:
        variants[str(k)] = sin_variants(scfg, spec, k, fixed_alphas)
        start = time.perf_counter()
        for name, alphas in variants[str(k)].items():
            arrays[f"grilla_{name}_k{k}"] = evaluate_tasks(model, tasks, grid, k, alphas, {"todo": None},
                                                           oracle=oracle, device=device)["mse"]["todo"]
            mse, otasks = evaluate_official_tasks(model, s1["task"], k, alphas, n=official_n, oracle=oracle,
                                                  device=device)
            arrays[f"oficial_{name}_k{k}"] = mse
        arrays[f"oficial_k{k}_amplitud"] = otasks.amplitude.flatten().numpy()
        arrays[f"oficial_k{k}_fase"] = otasks.phase.flatten().numpy()
        seconds[f"k{k}"] = time.perf_counter() - start
    control = control_spec01(model, s1, device, count, official_n, scfg, arrays, ks, variants)
    return arrays, {"oracle": oracle, "variantes": variants, "segundos": seconds, "control_spec01": control}


def control_spec01(model, s1, device, count, official_n, scfg, arrays, ks, variants):
    """Controls of the experiment, computed from the model (no file of results/ is read):
    - Base (the Fijo of the S1 alpha) equals _evaluate_grid and _evaluate_official bit for bit;
    - step 0 does not depend on alpha (same in every variant of a (K, protocol); in the grid also across K);
    - Mitad and Base coincide bit for bit at steps 0 and 1 (they differ from step 2 on: reported, not required);
    - oracle, Sin adaptar: the 11 grid steps are equal, and the official steps 1..10 are equal."""
    config = {**s1, "evaluation": {**s1["evaluation"], "tasks": count}}
    grid_ref, tasks, _ = _evaluate_grid(model, config, device, torch.Generator().manual_seed(s1["evaluation"]["seed"]))
    official_ref, _ = _evaluate_official(model, s1, device)
    same_tasks = (np.array_equal(tasks.amplitude.flatten().numpy(), arrays["grilla_amplitud"])
                  and np.array_equal(tasks.phase.flatten().numpy(), arrays["grilla_fase"])
                  and np.array_equal(tasks.x[..., 0].numpy(), arrays["grilla_x"]))
    base, step0, half01, half_from2, unadapted = {}, {}, {}, {}, {}
    grid_step0 = arrays[f"grilla_{next(iter(variants[str(ks[0])]))}_k{ks[0]}"][:, 0]
    for k in ks:
        names = list(variants[str(k)])
        b = fixed_name(base_alpha(s1["spec"], k))
        for protocol, ref in (("grilla", grid_ref), ("oficial", official_ref)):
            tag = f"{protocol}_k{k}"
            if b in names and k in ref:
                n = len(arrays[f"{protocol}_{b}_k{k}"])
                base[tag] = bool(np.array_equal(ref[k][:n], arrays[f"{protocol}_{b}_k{k}"], equal_nan=True))
            first = arrays[f"{protocol}_{names[0]}_k{k}"][:, 0]
            step0[tag] = all(np.array_equal(arrays[f"{protocol}_{v}_k{k}"][:, 0], first) for v in names)
            if protocol == "grilla":
                step0[tag] = step0[tag] and bool(np.array_equal(first, grid_step0))
            if "mitad" in names and b in names:
                half, fixed = arrays[f"{protocol}_mitad_k{k}"], arrays[f"{protocol}_{b}_k{k}"]
                half01[tag] = bool(np.array_equal(half[:, :2], fixed[:, :2], equal_nan=True))
                half_from2[tag] = not bool(np.array_equal(half[:, 2:], fixed[:, 2:], equal_nan=True))
            if "sin_adaptar" in names:
                m = arrays[f"{protocol}_sin_adaptar_k{k}"]
                cols = m if protocol == "grilla" else m[:, 1:]
                unadapted[tag] = bool(np.array_equal(cols, np.repeat(cols[:, :1], cols.shape[1], axis=1)))
    ok = same_tasks and all(base.values()) and all(step0.values()) and all(half01.values()) and all(unadapted.values())
    return {"tareas_iguales": bool(same_tasks), "base_igual_spec01": base, "paso0_igual_variantes": step0,
            "mitad_igual_base_pasos_0_1": half01, "mitad_difiere_desde_paso_2": half_from2,
            "sin_adaptar_constante": unadapted, "ok": bool(ok)}


def cell_summary(mse, scfg):
    """Section 5 statistics of one tasks x steps matrix: per summary step mean / "diverge (d/N)", median,
    p10 and p90; stability over steps 1-10 and the median per step."""
    thr = scfg["diverge_mse"]
    mse = np.asarray(mse, dtype=np.float64)
    out = {"n": int(len(mse)), "pasos": [step_cell(mse, s, thr) for s in scfg["summary_steps"] if s < mse.shape[1]],
           "mediana_por_paso": median_with_diverged(mse, axis=0).tolist()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # nanpercentile of an all-NaN step
        st = stability(mse)
    with np.errstate(invalid="ignore"):
        bad = (~np.isfinite(mse[:, 1:]) | (mse[:, 1:] > thr)).any(axis=1)
    out["estabilidad"] = {"tareas_no_finitas": st["tasks_non_finite"], "tareas_divergen": int(bad.sum()),
                          "tareas_subida_10pc": st["tasks_with_increase"], "tareas_rebote_2x": st["tasks_rebound_2x"]}
    return out


def print_sin_run(name, arrays, scfg, info, ks):
    ctrl = info["control_spec01"]
    print(f"  control (spec 01, paso 0, Mitad = Base en 0-1): {'OK' if ctrl['ok'] else 'DISTINTO'} {ctrl}", flush=True)
    for protocol in PROTOCOLS:
        for k in ks:
            for variant, alphas in info["variantes"][str(k)].items():
                s = cell_summary(arrays[f"{protocol}_{variant}_k{k}"], scfg)
                cells = " / ".join(f"{c['texto']} (med {fmt(c['mediana'], 3)})" for c in s["pasos"])
                print(f"  {name} [{protocol}] K = {k:<2} {variant_label(variant, alphas):<20} "
                      f"pasos {[c['paso'] for c in s['pasos']]}: {cells} | divergen {s['estabilidad']['tareas_divergen']}",
                      flush=True)


def evaluate_sinusoids(cfg, smoke, device, root, reevaluate):
    scfg = cfg["sinusoides"]
    fixed_alphas, ks, count, official_n, seeds = sin_settings(cfg, smoke)
    base = root / "sinusoides"
    base.mkdir(parents=True, exist_ok=True)
    (base / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    save_json(base / "env.json", environment(device))
    for spec in scfg["specs"]:
        for seed in seeds:
            folder = base / "pytorch" / spec / f"seed{seed}"
            s1_root = s1_root_for(spec, seed, smoke)
            model_path = (run_folder(spec, seed, s1_root) / "model.pt").as_posix()
            protocol = sin_protocol(scfg, spec, fixed_alphas, ks, count, official_n, smoke, model_path)
            if not reevaluate and (folder / "errores.npz").exists() and (folder / "metrics.json").exists():
                stored = json.loads((folder / "metrics.json").read_text(encoding="utf-8")).get("protocolo")
                if stored == protocol:
                    print(f"{spec} s{seed}: ya evaluada (usar --reevaluar para repetir)", flush=True)
                    continue
                print(f"{spec} s{seed}: el protocolo cambió, se re-evalúa", flush=True)
            print(f"{spec} semilla {seed}: modelo {model_path} ({device}, grilla {count} tareas, oficial {official_n})",
                  flush=True)
            start = time.perf_counter()
            arrays, info = evaluate_sin_run(scfg, spec, seed, s1_root, device, fixed_alphas, ks, count, official_n)
            print_sin_run(spec, arrays, scfg, info, ks)
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / "errores.npz", **arrays)
            info.update(spec=spec, semilla=seed, protocolo=protocol, segundos_total=time.perf_counter() - start,
                        resumen={p: {str(k): {v: cell_summary(arrays[f"{p}_{v}_k{k}"], scfg)
                                              for v in info["variantes"][str(k)]} for k in ks} for p in PROTOCOLS})
            save_json(folder / "metrics.json", info)
            save_json(folder / "env.json", environment(device))


# ------------------------------------------------------------------------------------ sinusoids: report


def load_sin_runs(base, scfg, ks):
    """{code: {spec: [(run name, {<protocol>_<variant>_k<K>: tasks x steps}, metrics or sources)]}}."""
    runs = {}
    for spec in scfg["specs"]:
        for folder in sorted((base / "pytorch" / spec).glob("seed*")):
            if not (folder / "errores.npz").is_file():
                continue
            with np.load(folder / "errores.npz") as data:
                arrays = {key: data[key] for key in data.files}
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            runs.setdefault("pytorch", {}).setdefault(spec, []).append((folder.name, arrays, metrics))
    tf1, controls = load_tf1_runs(base / "tf1", scfg, ks)
    if tf1:
        runs["tf1"] = tf1
    return runs, controls


def _tf1_alpha(folder, k):
    path = folder / "metrics.json"
    if not path.is_file():
        return None
    entry = json.loads(path.read_text(encoding="utf-8")).get("mse", {}).get(str(k))
    return entry.get("alpha_test") if isinstance(entry, dict) else None


def _tf1_variant(spec, alpha):
    if alpha == 0 and load_config(spec)["model"].get("oracle", False):
        return "sin_adaptar"
    return fixed_name(alpha)


def load_tf1_runs(base, scfg, ks):
    """Authors' code, official protocol only (Fijo and, for the oracle, Sin adaptar; Mitad needs editing
    maml.py). The alphas of this experiment come from tf1/alpha_<alpha>/<spec>/corrida<N>/ (run_oficial_tf1.py
    --salida); the Base alpha of each (spec, K) from results/01_sinusoides/oficial_tf1/. A cell present in both is
    compared bit for bit (control). The variant is taken from the alpha_test stored by run_oficial_tf1.py."""
    out, controls = {}, []
    for spec in scfg["tf1_specs"]:
        corridas = sorted({f.name for f in base.glob(f"alpha_*/{spec}/corrida*")})
        for name in corridas:
            arrays, sources = {}, {}
            for folder in sorted(base.glob(f"alpha_*/{spec}/{name}")):
                for k in ks:
                    own = folder / f"mse_k{k}.npy"
                    alpha = _tf1_alpha(folder, k)
                    if own.exists() and alpha is not None:
                        key = f"oficial_{_tf1_variant(spec, float(alpha))}_k{k}"
                        arrays[key], sources[key] = np.load(own), own.as_posix()
            s1_folder = TF1_S1 / spec / name
            for k in ks:
                s1, alpha = s1_folder / f"mse_k{k}.npy", _tf1_alpha(s1_folder, k)
                if not s1.exists() or alpha is None:
                    continue
                key = f"oficial_{_tf1_variant(spec, float(alpha))}_k{k}"
                if key in arrays:
                    controls.append({"spec": spec, "corrida": name, "k": k, "variante": key,
                                     "identico": bool(np.array_equal(np.load(s1), arrays[key], equal_nan=True))})
                else:
                    arrays[key], sources[key] = np.load(s1), s1.as_posix()
            if arrays:
                out.setdefault(spec, []).append((name, arrays, {"fuentes": sources}))
    return out, controls


def pooled(runs, key):
    """Concatenate one matrix over runs (the seeds share the tasks: 3 x N task-seed pairs)."""
    return np.concatenate([arrays[key] for _, arrays, _ in runs if key in arrays])


def has_key(runs, key):
    return bool(runs) and all(key in arrays for _, arrays, _ in runs)


def sin_summary(runs, scfg, fixed_alphas, ks):
    out = {}
    for code, specs in runs.items():
        for protocol in (PROTOCOLS if code == "pytorch" else ("oficial",)):
            for spec in [s for s in scfg["specs"] if s in specs]:
                for k in ks:
                    for variant, alphas in sin_variants(scfg, spec, k, fixed_alphas).items():
                        key = f"{protocol}_{variant}_k{k}"
                        spec_runs = [r for r in specs[spec] if key in r[1]]
                        if not spec_runs:
                            continue
                        item = {"alpha_primero": alphas[0], "alpha_resto": alphas[1],
                                "base": variant == fixed_name(base_alpha(spec, k)),
                                "por_corrida": {name: cell_summary(arrays[key], scfg) for name, arrays, _ in spec_runs},
                                "todas": cell_summary(pooled(spec_runs, key), scfg),
                                "corridas": [name for name, _, _ in spec_runs]}
                        out.setdefault(code, {}).setdefault(protocol, {}).setdefault(spec, {}) \
                           .setdefault(variant, {})[str(k)] = item
    return out


def _diverged_mask(m, step, thr):
    v = np.asarray(m, dtype=np.float64)[:, step]
    with np.errstate(invalid="ignore"):
        return ~np.isfinite(v) | (v > thr)


def half_vs_base(runs, scfg, ks):
    """Grid, PyTorch: per-task Mitad - Base at steps 5 and 10 (< 0: Mitad better), per seed and pooled, plus the
    tasks where Base diverges and Mitad does not ("evita divergir")."""
    thr = scfg["diverge_mse"]
    out = {}
    for spec, spec_runs in runs.get("pytorch", {}).items():
        for k in ks:
            hk, bk = f"grilla_mitad_k{k}", f"grilla_{fixed_name(base_alpha(spec, k))}_k{k}"
            paired = [(name, a[hk], a[bk]) for name, a, _ in spec_runs if hk in a and bk in a]
            if not paired:
                continue

            def cell(h, b):
                rows = []
                for s in scfg["half_pair_steps"]:
                    d = paired_task_difference(h, b, s)
                    d["evita_divergir"] = int((_diverged_mask(b, s, thr) & ~_diverged_mask(h, s, thr)).sum())
                    d["nueva_divergencia"] = int((_diverged_mask(h, s, thr) & ~_diverged_mask(b, s, thr)).sum())
                    rows.append(d)
                return rows

            out.setdefault(spec, {})[str(k)] = {
                "por_semilla": {name: cell(h, b) for name, h, b in paired},
                "todas": cell(np.concatenate([h for _, h, _ in paired]), np.concatenate([b for _, _, b in paired]))}
    return out


def same_alpha_pairs(runs, scfg, fixed_alphas, ks):
    """Grid, PyTorch: per-task MAML - PRE and MAML - FOMAML with the same fixed alpha (each of the grid),
    steps 1 and 10, per paired seed and pooled. Never Mitad against Mitad (different alphas when K >= 10)."""
    specs = runs.get("pytorch", {})
    out = {}
    for a, b in scfg["pairs"]:
        if a not in specs or b not in specs:
            continue
        b_by_seed = {name: arrays for name, arrays, _ in specs[b]}
        paired = [(name, arrays, b_by_seed[name]) for name, arrays, _ in specs[a] if name in b_by_seed]
        for k in ks:
            for alpha in fixed_alphas:
                key = f"grilla_{fixed_name(alpha)}_k{k}"
                use = [(n, x, y) for n, x, y in paired if key in x and key in y]
                if not use:
                    continue
                cell = {"por_semilla": {n: [paired_task_difference(x[key], y[key], s) for s in scfg["pair_steps"]]
                                        for n, x, y in use}}
                xa, xb = np.concatenate([x[key] for _, x, _ in use]), np.concatenate([y[key] for _, _, y in use])
                cell["todas"] = [paired_task_difference(xa, xb, s) for s in scfg["pair_steps"]]
                out.setdefault(f"{a} - {b}", {}).setdefault(str(k), {})[alpha_text(alpha)] = cell
    return out


def control_s1_summary(runs, smoke):
    """Base cell (S1 alpha) per-seed means against figures/01_sinusoides/s1_resumen.json (if present)."""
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
                for k_text in entry["mse"]:
                    key = f"{protocol}_{fixed_name(base_alpha(spec, int(k_text)))}_k{k_text}"
                    if key not in arrays:
                        continue
                    theirs = entry["mse"][k_text]["per_seed"][entry["seeds"].index(seed)]["mean"]
                    with np.errstate(invalid="ignore", over="ignore"):
                        ours = np.asarray(arrays[key], dtype=np.float64).mean(axis=0)
                    theirs = np.array([np.nan if v is None else v for v in theirs[:len(ours)]], dtype=np.float64)
                    finite = np.isfinite(ours) & np.isfinite(theirs)
                    same_pattern = bool(np.array_equal(np.isfinite(ours), np.isfinite(theirs)))
                    checks.append({"spec": spec, "semilla": seed, "protocolo": protocol, "k": int(k_text),
                                   "identico": same_pattern and bool(np.array_equal(ours[finite], theirs[finite])),
                                   "coincide_rtol_1e-4": same_pattern and bool(np.allclose(ours[finite], theirs[finite],
                                                                                           rtol=1e-4, atol=0))})
    return {"estado": "hecho" if checks else "sin coincidencias", "fuente": path.as_posix(), "chequeos": checks}


SIN_CSV_FIELDS = ["tipo", "codigo", "protocolo", "metodo", "variante", "base", "alpha_primero", "alpha_resto", "k",
                  "corrida", "paso", "n", "media", "diverge", "celda", "mediana", "p10", "p90", "tareas_no_finitas",
                  "tareas_divergen", "tareas_subida_10pc", "tareas_rebote_2x", "mediana_diferencia", "fraccion_a_mejor",
                  "ambas_divergen", "evita_divergir", "nueva_divergencia"]


def sin_csv(out, summary, halves, pairs):
    rows = []
    for code, protocols in summary.items():
        for protocol, specs in protocols.items():
            for spec, variants in specs.items():
                for variant, by_k in variants.items():
                    for k, item in by_k.items():
                        for name, cell in [*item["por_corrida"].items(), ("todas", item["todas"])]:
                            last = cell["pasos"][-1]["paso"]
                            for c in cell["pasos"]:
                                row = {"tipo": "metricas", "codigo": code, "protocolo": protocol, "metodo": spec,
                                       "variante": variant, "base": item["base"], "alpha_primero": item["alpha_primero"],
                                       "alpha_resto": item["alpha_resto"], "k": k, "corrida": name, "paso": c["paso"],
                                       "n": c["n"], "media": fmt(c["media"], 6), "diverge": c["diverge"],
                                       "celda": c["texto"], "mediana": fmt(c["mediana"], 6), "p10": fmt(c["p10"], 6),
                                       "p90": fmt(c["p90"], 6)}
                                if c["paso"] == last:
                                    row.update(cell["estabilidad"])
                                rows.append(row)
    for spec, by_k in halves.items():
        for k, cell in by_k.items():
            for run, diffs in [*cell["por_semilla"].items(), ("todas", cell["todas"])]:
                for d in diffs:
                    rows.append({"tipo": "mitad_menos_base", "codigo": "pytorch", "protocolo": "grilla", "metodo": spec,
                                 "variante": "mitad - base", "k": k, "corrida": run, "paso": d["paso"], "n": d["n"],
                                 "mediana_diferencia": fmt(d["mediana_diferencia"], 6),
                                 "fraccion_a_mejor": fmt(d["fraccion_a_mejor"], 4), "ambas_divergen": d["ambas_divergen"],
                                 "evita_divergir": d["evita_divergir"], "nueva_divergencia": d["nueva_divergencia"]})
    for name, by_k in pairs.items():
        for k, by_alpha in by_k.items():
            for alpha, cell in by_alpha.items():
                for run, diffs in [*cell["por_semilla"].items(), ("todas", cell["todas"])]:
                    for d in diffs:
                        rows.append({"tipo": "diferencia_pareada_mismo_alpha", "codigo": "pytorch", "protocolo": "grilla",
                                     "metodo": name, "variante": fixed_name(float(alpha)), "alpha_primero": alpha,
                                     "alpha_resto": alpha, "k": k, "corrida": run, "paso": d["paso"], "n": d["n"],
                                     "mediana_diferencia": fmt(d["mediana_diferencia"], 6),
                                     "fraccion_a_mejor": fmt(d["fraccion_a_mejor"], 4),
                                     "ambas_divergen": d["ambas_divergen"]})
    with open(out / "tab_e5_sinusoides.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SIN_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def tex_variant(variant, item):
    if variant == "mitad":
        text = f"Mitad ${alpha_text(item['alpha_primero'])} \\to {alpha_text(item['alpha_resto'])}$"
    elif variant == "sin_adaptar":
        text = r"Sin adaptar ($\alpha = 0$)"
    else:
        text = f"Fijo ${alpha_text(item['alpha_primero'])}$"
    return text + (r" (Base)" if item["base"] else "")


def sin_tex(out, summary, scfg, fixed_alphas, k):
    """Compact: PyTorch, all runs pooled, K = 5, both protocols; steps 1, 5, 10: mean (or diverge (d/N)) and
    median; tasks that diverge in some step 1-10 / of them not finite. Table 2 next to the official block."""
    steps = [s for s in TABLE2_STEPS]
    header = ["Protocolo", "Método", "Variante"] + [h for s in steps for h in (f"media p.{s}", f"med. p.{s}")] + \
             ["div. / no fin."]
    lines = [r"\begin{tabular}{lll" + "r" * (len(header) - 3) + "}", r"\toprule", " & ".join(header) + r" \\",
             r"\midrule"]
    runs_used, n_tasks = 0, {}
    for b, (protocol, label) in enumerate((("grilla", "Grilla"), ("oficial", "Oficial"))):
        if b:
            lines.append(r"\midrule")
        specs = summary.get("pytorch", {}).get(protocol, {})
        for spec in [s for s in scfg["specs"] if s in specs]:
            for variant, alphas in sin_variants(scfg, spec, k, fixed_alphas).items():
                item = specs[spec].get(variant, {}).get(str(k))
                if item is None:
                    continue
                runs_used = len(item["corridas"])
                n_tasks[protocol] = item["todas"]["n"]
                cells = {c["paso"]: c for c in item["todas"]["pasos"]}
                row = [label, METHODS[spec][0], tex_variant(variant, item)]
                for s in steps:
                    c = cells.get(s)
                    row += ["---", "---"] if c is None else [c["texto"] if c["diverge"] else tex_number(c["media"]),
                                                             tex_number(c["mediana"])]
                st = item["todas"]["estabilidad"]
                row.append(f"{st['tareas_divergen']} / {st['tareas_no_finitas']}")
                lines.append(" & ".join(row) + r" \\")
        if protocol == "oficial":
            for spec, values in TABLE2.items():
                paper = dict(zip(TABLE2_STEPS, values))
                row = ["Tabla 2 (paper)", METHODS[spec][0], "---"]
                for s in steps:
                    row += [tex_number(paper.get(s)), "---"]
                lines.append(" & ".join(row + ["---"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              f"% PyTorch, K = {k}, {runs_used} semilla(s) juntas por celda (N: "
              f"{', '.join(f'{p} {n}' for p, n in n_tasks.items())}). diverge (d/N): d tareas de N "
              f"con MSE no finito o mayor que {scfg['diverge_mse']:g} en ese paso. div. / no fin.: tareas que divergen "
              "(o son no finitas) en algun paso 1-10.",
              "% Base: el alpha de la replica. La Tabla 2 es solo referencia: un alpha que la alcance no es el "
              "del paper."]
    (out / "tab_e5_sinusoides.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _finite_or_nan(values):
    values = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(values), values, np.nan)


def _alpha_axis(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([alpha_text(t) for t in ticks], rotation=30)
    ax.minorticks_off()


def alpha_colors(fixed_alphas):
    cmap = plt.get_cmap("viridis")
    n = max(len(fixed_alphas) - 1, 1)
    return {fixed_name(a): cmap(0.92 * i / n) for i, a in enumerate(fixed_alphas)}


def divergence_figure(out, runs, scfg, fixed_alphas, ks):
    """One panel per K, grid: tasks that diverge (MSE > threshold or not finite in some step 1-10; filled) and
    the non-finite ones (hollow, dotted) against alpha, all seeds pooled; star: Mitad at its first-step alpha."""
    specs = runs.get("pytorch", {})
    thr = scfg["diverge_mse"]
    fig, axes = plt.subplots(1, len(ks), figsize=(3.8 * len(ks), 3.8), sharey=True, squeeze=False)
    n_total = None
    for ax, k in zip(axes[0], ks):
        for spec in [s for s in scfg["specs"] if s in specs]:
            label, color, marker, line = METHODS[spec]
            xs, div, nonfin = [], [], []
            for a in fixed_alphas:
                key = f"grilla_{fixed_name(a)}_k{k}"
                if not has_key(specs[spec], key):
                    continue
                m = pooled(specs[spec], key)
                n_total = len(m)
                with np.errstate(invalid="ignore"):
                    div.append(int((~np.isfinite(m[:, 1:]) | (m[:, 1:] > thr)).any(axis=1).sum()))
                nonfin.append(int((~np.isfinite(m[:, 1:])).any(axis=1).sum()))
                xs.append(a)
            if not xs:
                continue
            ax.plot(xs, div, color=color, ls=line, marker=marker, ms=4, label=label)
            ax.plot(xs, nonfin, color=color, ls=(0, (1, 1.5)), marker=marker, ms=4, mfc="white", lw=.9)
            key = f"grilla_mitad_k{k}"
            if has_key(specs[spec], key):
                m = pooled(specs[spec], key)
                with np.errstate(invalid="ignore"):
                    d = int((~np.isfinite(m[:, 1:]) | (m[:, 1:] > thr)).any(axis=1).sum())
                ax.plot([base_alpha(spec, k)], [d], marker="*", ms=11, color=color, mec="black", mew=.6, ls="none")
        _alpha_axis(ax, fixed_alphas)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_xlabel(r"$\alpha$ de test (fijo en los 10 pasos)")
        ax.set_title(f"K = {k}")
    axes[0, 0].set_ylabel(f"tareas que divergen (de {n_total}, todas las semillas)")
    handles, labels = axes[0, -1].get_legend_handles_labels()
    extra = [plt.Line2D([], [], color="#666666", ls=(0, (1, 1.5)), marker="o", mfc="white", label="no finitas"),
             plt.Line2D([], [], color="#666666", marker="*", ms=10, mec="black", ls="none",
                        label="Mitad (en su alpha del paso 1)")]
    fig.legend(handles + extra, labels + [h.get_label() for h in extra], loc="lower center", ncol=6,
               bbox_to_anchor=(.5, -.1))
    fig.suptitle(f"E5: tareas con MSE > {thr:g} o no finito en algún paso 1-10 (grilla)", fontsize=9)
    fig.tight_layout()
    save(fig, out, "fig_e5_divergencias_pytorch")


def _median_curve(spec_runs, key):
    return _finite_or_nan(median_with_diverged(pooled(spec_runs, key), axis=0))


def _cap_log_ylim(axes, values, thr):
    """Bound a log y-axis at 2 * diverge_mse so a finite median that explodes (e.g. 1e32 at alpha = 0.05) never
    flattens the rest of the curves. Draws a reference line at `thr` when exceeded; returns whether it capped."""
    pos = np.asarray([v for v in values if np.isfinite(v) and v > 0], dtype=np.float64)
    if not pos.size:
        return False
    cap = 2.0 * thr
    capped = bool(pos.max() > cap)
    lo, hi = float(pos.min()) * 0.6, cap if capped else float(pos.max()) * 1.6
    for ax in axes:
        if pos.max() > thr:
            ax.axhline(thr, color="#999999", ls=":", lw=.8)
        ax.set_ylim(lo, hi)
    return capped


def curves_figure(out, runs, scfg, fixed_alphas, k):
    """One panel per method, K = figure_k, grid: median MSE (log y) vs steps 0..10, one curve per variant; thin lines:
    each seed. A median that is +inf (more than half of the tasks diverged) is not drawn; y is capped at 2 * thr."""
    specs = runs.get("pytorch", {})
    present = [s for s in scfg["specs"] if s in specs]
    colors = alpha_colors(fixed_alphas)
    thr = scfg["diverge_mse"]
    fig, axes = plt.subplots(1, len(present), figsize=(3.6 * len(present), 3.9), sharey=True, squeeze=False)
    plotted = []
    for ax, spec in zip(axes[0], present):
        for variant, alphas in sin_variants(scfg, spec, k, fixed_alphas).items():
            key = f"grilla_{variant}_k{k}"
            if not has_key(specs[spec], key):
                continue
            style = {"mitad": {"color": "black", "ls": "--"}, "sin_adaptar": {"color": "#999999", "ls": ":"}}.get(
                variant, {"color": colors.get(variant, "black"), "ls": "-"})
            for _, arrays, _ in specs[spec]:
                curve = _finite_or_nan(median_with_diverged(arrays[key], axis=0))
                plotted.extend(curve)
                ax.plot(curve, lw=.5, alpha=.35, **style)
            base = " (Base)" if variant == fixed_name(base_alpha(spec, k)) else ""
            curve = _median_curve(specs[spec], key)
            plotted.extend(curve)
            ax.plot(curve, lw=1.6, marker="o", ms=2.5, label=variant_label(variant, alphas) + base, **style)
        ax.set_yscale("log")
        ax.set_title(METHODS[spec][0], color=METHODS[spec][1])
        ax.set_xticks(range(0, scfg["steps"] + 1, 2))
        ax.set_xlabel("pasos de gradiente")
        ax.legend(fontsize=6.5, loc="best")
    capped = _cap_log_ylim(axes[0], plotted, thr)
    axes[0, 0].set_ylabel("MSE (mediana por tarea, log)")
    note = f"; eje y acotado en {2 * thr:g} (línea: MSE = {thr:g})" if capped else ""
    fig.suptitle(f"E5: curvas de adaptación por variante de alpha, K = {k} (grilla); gruesa: todas las semillas "
                 f"juntas, finas: cada semilla{note}", fontsize=9)
    fig.tight_layout()
    save(fig, out, "fig_e5_curvas_pytorch")


def oracle_figure(out, runs, scfg, fixed_alphas, k):
    """S1-ORACLE with alpha in {0, 0.0001, 0.001, 0.005, 0.01, Mitad} against S1-MAML Base, K = figure_k, grid."""
    specs = runs.get("pytorch", {})
    oracle = next((s for s in scfg["specs"] if load_config(s)["model"].get("oracle", False)), None)
    if oracle not in specs:
        return
    colors = alpha_colors(fixed_alphas)
    fig, ax = plt.subplots(figsize=(6.2, 4))
    names = ["sin_adaptar" if a == 0 else fixed_name(a) for a in scfg["oracle_figure_alphas"]] + ["mitad"]
    variants = sin_variants(scfg, oracle, k, fixed_alphas)
    for variant in names:
        key = f"grilla_{variant}_k{k}"
        if variant not in variants or not has_key(specs[oracle], key):
            continue
        style = {"mitad": {"color": "black", "ls": "--"}, "sin_adaptar": {"color": "#999999", "ls": ":"}}.get(
            variant, {"color": colors.get(variant, "black"), "ls": "-"})
        ax.plot(_median_curve(specs[oracle], key), marker=METHODS[oracle][2], ms=3,
                label=f"Oráculo, {variant_label(variant, variants[variant])}", **style)
    maml = "S1-MAML"
    key = f"grilla_{fixed_name(base_alpha(maml, k))}_k{k}"
    if maml in specs and has_key(specs[maml], key):
        label, color, marker, line = METHODS[maml]
        ax.plot(_median_curve(specs[maml], key), color=color, ls=line, marker=marker, ms=3, lw=2,
                label=f"{label}, Base {alpha_text(base_alpha(maml, k))}")
    ax.set_yscale("log")
    ax.set_xticks(range(0, scfg["steps"] + 1))
    ax.set_xlabel("pasos de gradiente")
    ax.set_ylabel("MSE (mediana por tarea, log)")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, .5))
    ax.set_title(f"E5: oráculo con distintos alpha contra MAML (K = {k}, grilla, todas las semillas)\n"
                 "0.02 y 0.05 solo en las tablas", fontsize=9)
    fig.tight_layout()
    save(fig, out, "fig_e5_oraculo_pytorch")


def comparison_figure(out, runs, scfg, fixed_alphas, k):
    """PyTorch official vs authors TF1 official at the fixed alphas: median MSE (top) and % of diverging tasks
    (bottom, so partial TF1 runs remain comparable to 3 PyTorch seeds) at steps 1 and 10, K = figure_k."""
    thr = scfg["diverge_mse"]
    steps = [1, scfg["steps"]]
    fig, axes = plt.subplots(2, len(steps), figsize=(10, 6.5), sharex=True, squeeze=False)
    capped = False
    for j, step in enumerate(steps):
        plotted = []
        for code in ("pytorch", "tf1"):
            specs = runs.get(code, {})
            for spec in [s for s in scfg["specs"] if s in specs]:
                label, color, marker, line = METHODS[spec]
                xs, med, div_pct = [], [], []
                for a in fixed_alphas:
                    key = f"oficial_{fixed_name(a)}_k{k}"
                    use = [r for r in specs[spec] if key in r[1]]
                    if not use:
                        continue
                    m = pooled(use, key)
                    xs.append(a)
                    med.append(median_with_diverged(m[:, step]))
                    div_pct.append(100.0 * float(_diverged_mask(m, step, thr).mean()))
                if not xs:
                    continue
                style = {"color": color, "ls": line if code == "pytorch" else (0, (1, 1.5)), "marker": marker, "ms": 4,
                         "mfc": color if code == "pytorch" else "white"}
                med_fin = _finite_or_nan(med)
                plotted.extend(med_fin)
                axes[0, j].plot(xs, med_fin, label=f"{label}, {CODE_LABEL[code]}", **style)
                axes[1, j].plot(xs, div_pct, **style)
        axes[0, j].set_yscale("log")
        capped = _cap_log_ylim([axes[0, j]], plotted, thr) or capped
        axes[1, j].set_yscale("symlog", linthresh=1)
        axes[0, j].set_title(f"paso {step}")
        _alpha_axis(axes[1, j], fixed_alphas)
        axes[1, j].set_xlabel(r"$\alpha$ de test (fijo)")
    axes[0, 0].set_ylabel("MSE (mediana por tarea, log)")
    axes[1, 0].set_ylabel(f"% de tareas con MSE > {thr:g} o no finito")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.08))
    note = f"; eje y superior acotado en {2 * thr:g}" if capped else ""
    fig.suptitle(f"E5: protocolo oficial (main.py test()), K = {k}: nuestra traducción contra el código de los "
                 f"autores{note}", fontsize=9)
    fig.tight_layout()
    save(fig, out, "fig_e5_curvas_comparativa")


def print_sin_report(summary, halves, pairs, controls, scfg):
    for code, protocols in summary.items():
        for protocol, specs in protocols.items():
            print(f"\n[{CODE_LABEL[code]}, {protocol}] media o diverge (d/N) | mediana, pasos {scfg['summary_steps']}"
                  " | tareas que divergen (pasos 1-10), todas las corridas juntas", flush=True)
            for spec, variants in specs.items():
                for variant, by_k in variants.items():
                    for k, item in by_k.items():
                        cells = " ; ".join(f"{c['texto']} | {fmt(c['mediana'], 3)}" for c in item["todas"]["pasos"])
                        print(f"  {METHODS[spec][0]:<13} {variant:<12} K = {k:<3} {cells} | div "
                              f"{item['todas']['estabilidad']['tareas_divergen']}", flush=True)
    print(f"\nMitad - Base (grilla, todas las semillas; pasos {scfg['half_pair_steps']}): mediana (< 0: Mitad mejor) | "
          "fraccion Mitad mejor | evita divergir | nueva divergencia", flush=True)
    for spec, by_k in halves.items():
        for k, cell in by_k.items():
            print(f"  {METHODS[spec][0]:<13} K = {k:<3} " + " ; ".join(
                f"{fmt(d['mediana_diferencia'], 3)} | {fmt(d['fraccion_a_mejor'], 3)} | {d['evita_divergir']} | "
                f"{d['nueva_divergencia']}" for d in cell["todas"]), flush=True)
    print(f"\nMismo alpha (grilla, todas las semillas; pasos {scfg['pair_steps']}): mediana (< 0: MAML mejor) | "
          "fraccion MAML mejor", flush=True)
    for name, by_k in pairs.items():
        for k, by_alpha in by_k.items():
            for alpha, cell in by_alpha.items():
                print(f"  {name:<22} K = {k:<3} alpha {alpha:<7} " + " ; ".join(
                    f"{fmt(d['mediana_diferencia'], 3)} | {fmt(d['fraccion_a_mejor'], 3)}" for d in cell["todas"]),
                      flush=True)
    print(f"\nControles: {json.dumps(controls, ensure_ascii=False)[:3000]}", flush=True)


def report_sinusoids(cfg, root, out, smoke):
    scfg = cfg["sinusoides"]
    fixed_alphas, ks, _, _, _ = sin_settings(cfg, smoke)
    runs, tf1_controls = load_sin_runs(root / "sinusoides", scfg, ks)
    if "pytorch" not in runs:
        print(f"No hay corridas de sinusoides en {root / 'sinusoides'}", flush=True)
        return None
    summary = sin_summary(runs, scfg, fixed_alphas, ks)
    halves = half_vs_base(runs, scfg, ks)
    pairs = same_alpha_pairs(runs, scfg, fixed_alphas, ks)
    controls = {"en_evaluacion": {f"{spec}/{name}": m["control_spec01"]["ok"]
                                  for spec, sr in runs["pytorch"].items() for name, _, m in sr},
                "s1_resumen": control_s1_summary(runs, smoke), "tf1_contra_spec01": tf1_controls}
    k_fig = scfg["figure_k"] if scfg["figure_k"] in ks else ks[0]
    sin_csv(out, summary, halves, pairs)
    sin_tex(out, summary, scfg, fixed_alphas, k_fig)
    divergence_figure(out, runs, scfg, fixed_alphas, ks)
    curves_figure(out, runs, scfg, fixed_alphas, k_fig)
    oracle_figure(out, runs, scfg, fixed_alphas, k_fig)
    if "tf1" in runs:
        comparison_figure(out, runs, scfg, fixed_alphas, k_fig)
    resumen = {"smoke": smoke, "config": scfg, "alphas_fijos": fixed_alphas, "ks": ks, "controles": controls,
               "resumen": summary, "mitad_menos_base": halves, "pares_mismo_alpha": pairs,
               "corridas": {code: {spec: [name for name, _, _ in sr] for spec, sr in specs.items()}
                            for code, specs in runs.items()}}
    if "tf1" in runs:
        resumen["fuentes_tf1"] = {spec: {name: m["fuentes"] for name, _, m in sr} for spec, sr in runs["tf1"].items()}
    save_json(out / "e5_sinusoides_resumen.json", resumen)
    merge_summary(out, "sinusoides", resumen)
    print_sin_report(summary, halves, pairs, controls, scfg)
    return resumen


# ============================================================================================== Nav2D


def nav_specs(ncfg):
    return ncfg["principal"] + ncfg["secundario"]


def nav_alpha_firsts(cfg, smoke):
    return cfg["smoke"]["nav2d_alpha_firsts"] if smoke else cfg["nav2d"]["alpha_firsts"]


def combo_name(mode, alpha_first):
    return f"{mode}_a{alpha_text(alpha_first)}"


def combo_alphas(mode, alpha_first):
    return float(alpha_first), float(alpha_first) / 2 if mode == "mitad" else float(alpha_first)


def nav_combos(cfg, smoke):
    """[(name, mode, alpha_first, alpha_rest)]: every alpha_first in both modes."""
    return [(combo_name(m, a), m, *combo_alphas(m, a)) for a in nav_alpha_firsts(cfg, smoke) for m in cfg["nav2d"]["modes"]]


def base_combo(config):
    """The combination of the replication for a spec: (alpha_first, alpha_rest) of configs/<SPEC>.yaml."""
    first, rest = float(config["evaluation"]["alpha_first"]), float(config["evaluation"]["alpha_rest"])
    mode = "mitad" if rest == first / 2 else "fijo" if rest == first else None
    return combo_name(mode, first) if mode else None


def nav_protocol(cfg, config, smoke):
    ev = dict(config["evaluation"])
    for key in ("alpha_first", "alpha_rest"):
        ev.pop(key)
    if smoke:
        ev.update(goals=cfg["smoke"]["nav2d_goals"], trajectories=cfg["smoke"]["nav2d_trajectories"])
    return as_json({"env": config["env"], "policy": config["policy"], "algorithm": config["algorithm"],
                    "evaluation": ev, "combinaciones": [c[0] for c in nav_combos(cfg, smoke)],
                    "evaluated_model": (config.get("training") or {}).get("evaluated_model"), "smoke": smoke})


def model_std(params):
    return None if params is None or "log_std" not in params else params["log_std"].exp().cpu().tolist()


def scales(reward):
    """(name, returns key, reward kind): the spec's reward, plus -dist on the same trajectories for N1."""
    out = [("principal", "returns", reward)]
    if reward == "dist2":
        out.append(("dist", "returns_other", "dist"))
    return out


def nav_stats(result, kind, key, horizon, radius):
    """goal_stats (mean +- CI 95%, median, relative return, final distance, termination, arrival) + raw return
    p25 / p75 over goals."""
    r = per_goal(result, key)
    st = goal_stats(r, result["goals"], kind, horizon, per_goal(result, "final_distance"),
                    per_goal(result, "terminated"), per_goal(result, "arrived", radius))
    st.update(retorno_p25=np.percentile(r, 25, -1).tolist(), retorno_p75=np.percentile(r, 75, -1).tolist())
    return st


def nav_internal_controls(results, combos):
    """Section 4 (no file read): step 0 equal in every combination; mitad and fijo with the same alpha_first equal
    bit for bit at steps 0 and 1 (and different from step 2 on: reported, not required)."""
    names = [c[0] for c in combos]
    first = results[names[0]]["returns"][0]
    step0 = all(np.array_equal(results[n]["returns"][0], first) for n in names)
    pairs, differ = {}, {}
    for name, mode, a_first, _ in combos:
        other = combo_name("fijo", a_first)
        if mode == "mitad" and other in results:
            h, f = results[name], results[other]
            pairs[alpha_text(a_first)] = all(np.array_equal(h[key][:2], f[key][:2]) for key in
                                             ("returns", "returns_other", "lengths", "final_distance"))
            differ[alpha_text(a_first)] = not np.array_equal(h["returns"][2:], f["returns"][2:])
    return {"paso0_igual_combinaciones": bool(step0), "mitad_igual_fijo_pasos_0_1": pairs,
            "mitad_difiere_desde_paso_2": differ, "ok": bool(step0 and all(pairs.values()))}


def evaluate_nav_run(cfg, spec, seed, device, smoke, folder):
    ncfg = cfg["nav2d"]
    params, config, label = load_nav2d_model(spec, seed, device, smoke)
    overrides = ({"goals": cfg["smoke"]["nav2d_goals"], "trajectories": cfg["smoke"]["nav2d_trajectories"]}
                 if smoke else {})
    folder.mkdir(parents=True, exist_ok=True)
    seconds, summary, results = {}, {}, {}
    horizon = config["env"]["horizon"]
    combos = nav_combos(cfg, smoke)
    for name, mode, a_first, a_rest in combos:
        start = time.perf_counter()
        result = evaluate_variant(params, config, device, seed, {**overrides, "alpha_first": a_first, "alpha_rest": a_rest})
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds[name] = time.perf_counter() - start
        arrays = {key: result[key] for key in NPZ_KEYS}
        arrays["other_reward"] = np.array(result["other_reward"])
        results[name] = arrays
        np.savez_compressed(folder / f"returns_{name}.npz", **arrays)
        summary[name] = {sc: nav_stats(arrays, kind, key, horizon, ncfg["arrive_radius"]) | {"recompensa": kind}
                         for sc, key, kind in scales(config["env"]["reward"])}
        st = summary[name]["principal"]
        print(f"{spec:<19} s{seed} {name:<12} ({label:<6}) ret {' / '.join(fmt(v, 4) for v in st['retorno_media'])}"
              f" | llega {' / '.join(fmt(v, 2) for v in st['fraccion_llega_001'])} | {seconds[name]:.2f} s", flush=True)
    control = nav_internal_controls(results, combos)
    print(f"  control (paso 0 igual, mitad = fijo en 0-1): {'OK' if control['ok'] else 'DISTINTO'} {control}", flush=True)
    metrics = {"spec": spec, "seed": seed, "modelo_evaluado": label, "std_politica": model_std(params),
               "recompensa": config["env"]["reward"], "terminacion": config["env"]["termination"],
               "alpha_base": [config["evaluation"]["alpha_first"], config["evaluation"]["alpha_rest"]],
               "combinacion_base": base_combo(config), "horizonte": horizon,
               "combinaciones": {c[0]: {"modo": c[1], "alpha_first": c[2], "alpha_rest": c[3]} for c in combos},
               "segundos": seconds, "control_interno": control, "protocolo": nav_protocol(cfg, config, smoke),
               "resumen": summary}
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
            files = [folder / "metrics.json"] + [folder / f"returns_{c[0]}.npz" for c in nav_combos(cfg, smoke)]
            if not reevaluate and all(f.exists() for f in files):
                stored = json.loads(files[0].read_text(encoding="utf-8")).get("protocolo")
                if stored == nav_protocol(cfg, load_config(spec), smoke):
                    print(f"{spec} s{seed}: ya evaluada (usar --reevaluar para repetir)", flush=True)
                    continue
                print(f"{spec} s{seed}: el protocolo cambió, se re-evalúa", flush=True)
            evaluate_nav_run(cfg, spec, seed, device, smoke, folder)


# ---------------------------------------------------------------------------------------- Nav2D: report


def load_nav_runs(base, specs, combos):
    """{spec: [{"seed", "metrics", "c": {combination: arrays}}]} from this experiment's own files."""
    runs = {}
    for spec in specs:
        for folder in sorted((base / spec).glob("seed*")):
            files = [folder / f"returns_{c[0]}.npz" for c in combos]
            if not (folder / "metrics.json").exists() or not all(f.exists() for f in files):
                continue
            run = {"metrics": json.loads((folder / "metrics.json").read_text(encoding="utf-8")), "c": {}}
            for c, f in zip(combos, files):
                with np.load(f) as data:
                    run["c"][c[0]] = {key: data[key] for key in data.files}
            run["seed"] = run["metrics"]["seed"]
            runs.setdefault(spec, []).append(run)
    return runs


def averaged(runs, combo, key, radius):
    """Per-goal arrays averaged over seeds: (steps, G)."""
    return np.mean([per_goal(r["c"][combo], key, radius) for r in runs], 0)


def avg_stats(runs, combo, kind, key, horizon, radius):
    """promedio_semillas: average per goal over the seeds, then statistics over the goals."""
    r = averaged(runs, combo, key, radius)
    st = goal_stats(r, runs[0]["c"][combo]["goals"], kind, horizon, averaged(runs, combo, "final_distance", radius),
                    averaged(runs, combo, "terminated", radius), averaged(runs, combo, "arrived", radius))
    st.update(retorno_p25=np.percentile(r, 25, -1).tolist(), retorno_p75=np.percentile(r, 75, -1).tolist())
    return st


def half_minus_fixed(half, fixed, steps):
    """Per goal mitad - fijo (> 0: mitad better), inputs (steps, G): mean, median and fraction of goals."""
    d = np.asarray(half, dtype=np.float64) - np.asarray(fixed, dtype=np.float64)
    return {"pasos": list(steps), "media_diferencia": [float(d[s].mean()) for s in steps],
            "mediana_diferencia": [float(np.median(d[s])) for s in steps],
            "fraccion_mitad_mejor": [float((d[s] > 0).mean()) for s in steps]}


def nav_summary(cfg, runs, combos):
    ncfg = cfg["nav2d"]
    radius = ncfg["arrive_radius"]
    firsts = sorted({c[2] for c in combos})
    summary = {"specs": {}, "pares": {}}
    for spec in nav_specs(ncfg):
        if spec not in runs:
            continue
        rs = runs[spec]
        m = rs[0]["metrics"]
        horizon = m["horizonte"]
        entry = summary["specs"][spec] = {"semillas": [r["seed"] for r in rs],
                                          "std_politica": {r["seed"]: r["metrics"]["std_politica"] for r in rs},
                                          "modelo_evaluado": m["modelo_evaluado"], "alpha_base": m["alpha_base"],
                                          "combinacion_base": m["combinacion_base"], "terminacion": m["terminacion"],
                                          "control_interno": {r["seed"]: r["metrics"]["control_interno"]["ok"] for r in rs},
                                          "escalas": {}}
        for scale, key, kind in scales(m["recompensa"]):
            sc = entry["escalas"][scale] = {"recompensa": kind, "combinaciones": {}, "mitad_menos_fijo": {}}
            for name, mode, a_first, a_rest in combos:
                sc["combinaciones"][name] = {
                    "modo": mode, "alpha_first": a_first, "alpha_rest": a_rest,
                    "por_semilla": {r["seed"]: nav_stats(r["c"][name], kind, key, horizon, radius) for r in rs},
                    "promedio_semillas": avg_stats(rs, name, kind, key, horizon, radius)}
            for a in firsts:
                h, f = combo_name("mitad", a), combo_name("fijo", a)
                if h not in rs[0]["c"] or f not in rs[0]["c"]:
                    continue
                sc["mitad_menos_fijo"][alpha_text(a)] = {
                    "por_semilla": {r["seed"]: half_minus_fixed(per_goal(r["c"][h], key), per_goal(r["c"][f], key),
                                                                ncfg["half_steps"]) for r in rs},
                    "promedio_semillas": half_minus_fixed(averaged(rs, h, key, radius), averaged(rs, f, key, radius),
                                                          ncfg["half_steps"])}
    for group in ("principal", "secundario"):
        for maml_spec, pre_spec in ncfg["pairs"][group]:
            if maml_spec not in runs or pre_spec not in runs:
                continue
            pre_by_seed = {r["seed"]: r for r in runs[pre_spec]}
            common_maml = [r for r in runs[maml_spec] if r["seed"] in pre_by_seed]
            common_pre = [pre_by_seed[r["seed"]] for r in common_maml]
            if not common_maml:
                continue
            pair = summary["pares"][f"{maml_spec} - {pre_spec}"] = {"grupo": group, "escalas": {}}
            horizon = common_maml[0]["metrics"]["horizonte"]
            for scale, key, kind in scales(common_maml[0]["metrics"]["recompensa"]):
                part = pair["escalas"][scale] = {"recompensa": kind, "combinaciones": {}}
                for name, *_ in combos:
                    goals = common_maml[0]["c"][name]["goals"]
                    by_seed = {r["seed"]: paired_difference(per_goal(r["c"][name], key),
                                                            per_goal(pre_by_seed[r["seed"]]["c"][name], key),
                                                            goals, kind, ncfg["pairs"]["steps"], horizon)
                               for r in common_maml}
                    mean = paired_difference(averaged(common_maml, name, key, radius),
                                             averaged(common_pre, name, key, radius), goals, kind,
                                             ncfg["pairs"]["steps"], horizon)
                    part["combinaciones"][name] = {"por_semilla": by_seed, "promedio_semillas": mean}
    return summary


def control_base(runs, smoke):
    """Base combination of each spec against the summaries of Nav2D / E9 / E1 (same model, goals and noise),
    if present: bit for bit on CUDA, rtol = 1e-4 between CPU and GPU."""
    if smoke:
        return {"estado": "omitido (smoke: 8 metas y 4 trayectorias)"}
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
            ref, combo = refs.get((spec, r["seed"])), r["metrics"]["combinacion_base"]
            if ref is None or combo not in r["c"]:
                continue
            ours = per_goal(r["c"][combo], "returns").mean(-1)
            theirs = np.asarray(ref[1][: len(ours)], dtype=np.float64)
            diff = np.abs(ours - theirs)
            checks.append({"spec": spec, "semilla": r["seed"], "combinacion": combo, "fuente": ref[0],
                           "max_dif_abs": float(diff.max()), "identico": bool(np.array_equal(ours, theirs)),
                           "coincide_rtol_1e-4": bool(np.allclose(ours, theirs, rtol=1e-4, atol=0))})
    return {"estado": "hecho" if checks else "sin resúmenes de referencia en figures/", "chequeos": checks}


def nav_csv(out, summary):
    """tab_e5_nav2d.csv: seed average per goal (every spec, scale, combination, step); tab_e5_nav2d_semillas.csv:
    each seed + the average, and the paired differences mitad - fijo and MAML - PRE."""
    avg_rows, seed_rows = [], []
    for spec, entry in summary["specs"].items():
        for scale, sc in entry["escalas"].items():
            for name, cell in sc["combinaciones"].items():
                sources = [(str(s), v) for s, v in cell["por_semilla"].items()] + [("media", cell["promedio_semillas"])]
                for seed, st in sources:
                    for step in range(len(st["retorno_media"])):
                        row = {"tipo": "metricas", "spec": spec, "semilla": seed, "recompensa": sc["recompensa"],
                               "combinacion": name, "modo": cell["modo"], "alpha_first": cell["alpha_first"],
                               "alpha_rest": cell["alpha_rest"], "base": name == entry["combinacion_base"],
                               "paso": step}
                        for key, values in st.items():
                            if isinstance(values, list):
                                row[key] = values[step]
                        seed_rows.append(row)
                        if seed == "media":
                            avg_rows.append({k: v for k, v in row.items() if k not in ("tipo", "semilla")})
            for a, cell in sc["mitad_menos_fijo"].items():
                sources = [(str(s), v) for s, v in cell["por_semilla"].items()] + [("media", cell["promedio_semillas"])]
                for seed, d in sources:
                    for i, step in enumerate(d["pasos"]):
                        seed_rows.append({"tipo": "mitad_menos_fijo", "spec": spec, "semilla": seed,
                                          "recompensa": sc["recompensa"], "alpha_first": float(a), "paso": step,
                                          "media_diferencia": d["media_diferencia"][i],
                                          "mediana_diferencia": d["mediana_diferencia"][i],
                                          "fraccion_mitad_mejor": d["fraccion_mitad_mejor"][i]})
    for name, pair in summary["pares"].items():
        for scale, part in pair["escalas"].items():
            for combo, cell in part["combinaciones"].items():
                sources = [(str(s), v) for s, v in cell["por_semilla"].items()] + [("media", cell["promedio_semillas"])]
                for seed, d in sources:
                    for i, step in enumerate(d["pasos"]):
                        seed_rows.append({"tipo": "maml_menos_pre", "spec": name, "semilla": seed,
                                          "recompensa": part["recompensa"], "combinacion": combo, "paso": step,
                                          "rel_mediana_diferencia": d["rel_mediana_diferencia"][i],
                                          "ret_mediana_diferencia": d["ret_mediana_diferencia"][i],
                                          "fraccion_maml_mejor": d["fraccion_maml_mejor"][i]})
    for path, rows in ((out / "tab_e5_nav2d.csv", avg_rows), (out / "tab_e5_nav2d_semillas.csv", seed_rows)):
        fields = []
        for row in rows:
            fields += [k for k in row if k not in fields]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: (fmt(v, 6) if isinstance(v, float) else "" if v is None else v)
                                 for k, v in row.items()})


def stat(st, key, step):
    values = st.get(key)
    return None if values is None or step >= len(values) else values[step]


def _mean_ci(st, step):
    mean, ci = stat(st, "retorno_media", step), stat(st, "retorno_ic95", step)
    return "---" if mean is None else f"${mean:.2f} \\pm {ci:.2f}$"


def _arrive(st, step):
    v = stat(st, "fraccion_llega_001", step)
    return "---" if v is None else f"${100 * v:.0f}$"


def nav_tex(out, summary, ncfg, firsts):
    """Principal group (-dist), seed average per goal. Per alpha_first: step 1 (mitad == fijo) mean +- CI 95% and %
    arriving < 0.01; step 3 mitad and fijo (mean +- CI, % arriving); mitad - fijo at step 3 (mean over goals) and %
    goals where mitad wins. *: the replication's combination of the spec."""
    s1, s3 = ncfg["table_steps"]
    header = ["Spec", r"$\alpha_1$", f"p.{s1}: media $\\pm$ IC", r"\% llega", f"p.{s3} mitad", r"\% llega",
              f"p.{s3} fijo", r"\% llega", "mitad $-$ fijo", r"\% mitad gana"]
    lines = [r"\begin{tabular}{lr" + "r" * (len(header) - 2) + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    first = True
    for spec in ncfg["principal"]:
        entry = summary["specs"].get(spec)
        if entry is None:
            continue
        if not first:
            lines.append(r"\midrule")
        first = False
        sc = entry["escalas"]["principal"]
        for a in firsts:
            h, f = combo_name("mitad", a), combo_name("fijo", a)
            if h not in sc["combinaciones"] or f not in sc["combinaciones"]:
                continue
            sh, sf = sc["combinaciones"][h]["promedio_semillas"], sc["combinaciones"][f]["promedio_semillas"]
            d = sc["mitad_menos_fijo"].get(alpha_text(a), {}).get("promedio_semillas")
            i = d["pasos"].index(s3) if d and s3 in d["pasos"] else None
            alpha_cell = f"${alpha_text(a)}^*$" if entry["combinacion_base"] in (h, f) else f"${alpha_text(a)}$"
            row = [tex_escape(spec), alpha_cell, _mean_ci(sh, s1), _arrive(sh, s1),
                   _mean_ci(sh, s3), _arrive(sh, s3), _mean_ci(sf, s3), _arrive(sf, s3),
                   "---" if i is None else f"${d['media_diferencia'][i]:.2f}$",
                   "---" if i is None else f"${100 * d['fraccion_mitad_mejor'][i]:.0f}$"]
            lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              "% Recompensa -distancia (escala de la Tabla 4). Por meta: promedio de las semillas; media, IC 95% (1.96 "
              "sigma / raiz(n) sobre metas). mitad: alpha_rest = alpha_1 / 2; fijo: alpha_rest = alpha_1 (pasos 2-4).",
              "% % llega: distancia final menor que 0.01. mitad - fijo: media sobre metas (mayor que 0: mitad mejor). "
              "*: la combinacion de la replica de esa spec (0.1 / 0.05 paper; 0.5 / 0.25 codigo)."]
    (out / "tab_e5_nav2d.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _symlog_returns(ax):
    ax.set_yscale("symlog", linthresh=1)
    lo, hi = ax.get_ylim()
    hi = min(hi, 0.0)  # returns are -distance (< 0): no empty band above 0
    ax.set_ylim(lo, hi)
    ticks = [v for v in (-1000, -500, -200, -100, -50, -20, -10, -5, -3, -2, -1, 0) if lo <= v <= hi]
    if len(ticks) >= 2:
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"−{abs(v)}" if v < 0 else "0" for v in ticks])
        ax.yaxis.set_minor_locator(plt.NullLocator())


def _reference_alphas(ax):
    for value, label in ((0.1, "paper (MAML)"), (0.5, "código (todos)")):
        ax.axvline(value, color="#999999", lw=.8, ls=(0, (4, 3)))
        ax.text(value, .02, f" {label}", transform=ax.get_xaxis_transform(), fontsize=7, color="#666666",
                va="bottom", ha="left", rotation=90, bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none",
                                                           "pad": 1.0})


def same_alpha_figure(out, cfg, runs, firsts):
    """2 panels: step 1 (mitad == fijo, only alpha_first) and step 3 (mode mitad); median over goals of the
    seed-averaged return (-dist) vs alpha_first, 68% bootstrap band of the median (H5)."""
    ncfg = cfg["nav2d"]
    radius = ncfg["arrive_radius"]
    s1, s3 = ncfg["table_steps"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, squeeze=False)
    for ax, step in zip(axes[0], (s1, s3)):
        for spec in ncfg["figure_specs"]:
            if spec not in runs:
                continue
            color, ls, marker = NAV_STYLE[spec]
            rows = np.stack([averaged(runs[spec], combo_name("mitad", a), "returns", radius)[step] for a in firsts], 1)
            low, high = bootstrap_median_band(rows)
            ax.fill_between(firsts, low, high, color=color, alpha=.12, lw=0)
            ax.plot(firsts, np.median(rows, 0), color=color, ls=ls, marker=marker, ms=5, lw=1.8,
                    label=f"{spec} ({len(runs[spec])} sem.)")
        _alpha_axis(ax, firsts)
        _reference_alphas(ax)
        ax.set_xlabel(r"$\alpha$ del primer paso ($\alpha_1$)")
        ax.set_title(f"paso {step}" + (" (mitad = fijo)" if step == s1 else r" (mitad: $\alpha_1 / 2$ en pasos 2-4)"))
    _symlog_returns(axes[0, 0])
    axes[0, 0].set_ylabel("retorno (−distancia), mediana por meta (symlog)")
    handles, labels = axes[0, -1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 3), bbox_to_anchor=(.5, -.14))
    fig.suptitle("E5 Nav2D: todos los métodos con el mismo alpha; por meta: media de las semillas; banda: bootstrap 68% "
                 "de la mediana", fontsize=9)
    fig.tight_layout()
    save(fig, out, "fig_e5_nav2d_mismo_alpha_pytorch")


def half_fixed_figure(out, cfg, runs, firsts):
    """Step 3: (a) median return with mitad (solid) and fijo (dashed); (b) median over goals of mitad - fijo
    (> 0: mitad better); (c) fraction of goals where mitad wins; vs alpha_first. Principal group in -dist plus the H6
    contrast N1-MAML (std collapsed) / N1-MAML-ADAM (std kept), in -dist (returns_other). Seed average per goal."""
    ncfg = cfg["nav2d"]
    radius = ncfg["arrive_radius"]
    step = ncfg["table_steps"][1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), squeeze=False)
    ax_r, ax_d, ax_f = axes[0]
    for spec in ncfg["figure_specs"] + ncfg["h6"]:
        if spec not in runs:
            continue
        key = "returns_other" if runs[spec][0]["metrics"]["recompensa"] == "dist2" else "returns"
        color, ls, marker = NAV_STYLE[spec]
        half = np.stack([averaged(runs[spec], combo_name("mitad", a), key, radius)[step] for a in firsts], 1)
        fixed = np.stack([averaged(runs[spec], combo_name("fijo", a), key, radius)[step] for a in firsts], 1)
        tag = f"{spec}" + (" (−dist)" if key == "returns_other" else "")
        ax_r.plot(firsts, np.median(half, 0), color=color, ls="-", marker=marker, ms=4, lw=1.5)
        ax_r.plot(firsts, np.median(fixed, 0), color=color, ls="--", marker=marker, ms=4, lw=1, mfc="white")
        diff = half - fixed
        ax_d.plot(firsts, np.median(diff, 0), color=color, ls=ls, marker=marker, ms=4, lw=1.5, label=tag)
        ax_f.plot(firsts, (diff > 0).mean(0), color=color, ls=ls, marker=marker, ms=4, lw=1.5)
    for ax in axes[0]:
        _alpha_axis(ax, firsts)
        _reference_alphas(ax)
        ax.set_xlabel(r"$\alpha$ del primer paso ($\alpha_1$)")
    _symlog_returns(ax_r)
    ax_r.set_ylabel("retorno (−distancia), mediana por meta (symlog)")
    ax_r.set_title(f"paso {step}: mitad (llena) y fijo (hueca, rayada)")
    ax_d.axhline(0, color="#666666", lw=.8)
    ax_d.set_yscale("symlog", linthresh=1)
    ax_d.set_ylabel("mediana por meta de mitad − fijo (> 0: mitad mejor)")
    ax_d.set_title(f"paso {step}: diferencia pareada por meta")
    ax_f.axhline(.5, color="#666666", lw=.8)
    ax_f.set_ylim(-.02, 1.02)
    ax_f.set_ylabel("fracción de metas donde mitad gana")
    ax_f.set_title(f"paso {step}: metas donde mitad gana")
    handles, labels = ax_d.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), bbox_to_anchor=(.5, -.16))
    fig.suptitle("E5 Nav2D: alpha a la mitad después del primer paso contra alpha fijo (App. A.2); por meta: media de "
                 "las semillas", fontsize=9)
    fig.tight_layout()
    save(fig, out, "fig_e5_nav2d_mitad_vs_fijo_pytorch")


def print_nav_report(summary, ncfg):
    print("\n=== E5 Nav2D: retorno medio por paso (promedio de semillas por meta) | % llega < 0.01 ===")
    for spec, entry in summary["specs"].items():
        for scale, sc in entry["escalas"].items():
            for name, cell in sc["combinaciones"].items():
                st = cell["promedio_semillas"]
                base = " *" if name == entry["combinacion_base"] else ""
                print(f"{spec:<19} [{sc['recompensa']:<5}] {name:<12} ret {' / '.join(fmt(v, 4) for v in st['retorno_media'])}"
                      f" | llega {' / '.join(fmt(v, 2) for v in st['fraccion_llega_001'])}{base}", flush=True)
    print(f"\n=== mitad - fijo por meta (promedio de semillas), pasos {ncfg['half_steps']}: media (> 0 mitad mejor) | "
          "fraccion mitad mejor ===")
    for spec, entry in summary["specs"].items():
        for scale, sc in entry["escalas"].items():
            for a, cell in sc["mitad_menos_fijo"].items():
                d = cell["promedio_semillas"]
                print(f"{spec:<19} [{sc['recompensa']:<5}] a1 = {a:<6} {' / '.join(fmt(v, 3) for v in d['media_diferencia'])}"
                      f" | {' / '.join(fmt(v, 2) for v in d['fraccion_mitad_mejor'])}", flush=True)
    print(f"\n=== MAML - PRE al mismo alpha (promedio de semillas), pasos {ncfg['pairs']['steps']}: mediana del retorno "
          "(> 0 MAML mejor) | fraccion MAML mejor ===")
    for name, pair in summary["pares"].items():
        for scale, part in pair["escalas"].items():
            for combo, cell in part["combinaciones"].items():
                d = cell["promedio_semillas"]
                print(f"{name:<30} [{part['recompensa']:<5}] {combo:<12} "
                      f"{' / '.join(fmt(v, 3) for v in d['ret_mediana_diferencia'])} | "
                      f"{' / '.join(fmt(v, 2) for v in d['fraccion_maml_mejor'])}", flush=True)


def report_nav2d(cfg, root, out, smoke):
    ncfg = cfg["nav2d"]
    combos = nav_combos(cfg, smoke)
    firsts = nav_alpha_firsts(cfg, smoke)
    runs = load_nav_runs(root / "nav2d", nav_specs(ncfg), combos)
    if not runs:
        print(f"No hay corridas de Nav2D en {root / 'nav2d'}", flush=True)
        return None
    summary = nav_summary(cfg, runs, combos)
    summary.update(smoke=smoke, alpha_firsts=firsts, combinaciones=[c[0] for c in combos],
                   control_base=control_base(runs, smoke))
    nav_csv(out, summary)
    nav_tex(out, summary, ncfg, firsts)
    same_alpha_figure(out, cfg, runs, firsts)
    half_fixed_figure(out, cfg, runs, firsts)
    save_json(out / "e5_nav2d_resumen.json", summary)
    merge_summary(out, "nav2d", summary)
    print_nav_report(summary, ncfg)
    print("\nControl interno (paso 0 igual; mitad = fijo en pasos 0-1): "
          f"{ {s: e['control_interno'] for s, e in summary['specs'].items()} }", flush=True)
    ctrl = summary["control_base"]
    print(f"Control de la combinación base contra spec 02 / E1 / E9: {ctrl['estado']}", flush=True)
    for c in ctrl.get("chequeos", []):
        print(f"  {c['spec']:<19} s{c['semilla']} {c['combinacion']:<12}: identico={c['identico']} "
              f"coincide_rtol_1e-4={c['coincide_rtol_1e-4']} max_dif_abs={c['max_dif_abs']:.2e}", flush=True)
    return summary


# =============================================================================================== main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dominio", choices=("sinusoides", "nav2d", "todos"), default="todos")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--smoke", action="store_true",
                        help="20 tareas, alpha en {0.001, 0.01, 0.02} + Mitad, K en {5, 10} (sinusoides); 8 metas x 4 "
                             "trayectorias, alpha_1 en {0.1, 0.5} x {mitad, fijo} (Nav2D); semilla 0")
    parser.add_argument("--solo-reporte", action="store_true", help="solo tablas y figuras desde los .npz guardados")
    parser.add_argument("--reevaluar", action="store_true", help="re-evaluar aunque la corrida ya esté evaluada")
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    prefix = Path("smoke") if args.smoke else Path("")
    root = Path("results") / prefix / "03_experimentos" / "E5"
    out = Path("figures") / prefix / "03_experimentos" / "E5"
    out.mkdir(parents=True, exist_ok=True)
    domains = ("sinusoides", "nav2d") if args.dominio == "todos" else (args.dominio,)
    device = None if args.solo_reporte else get_device(args.device)
    threads = torch.get_num_threads()
    for domain in domains:
        with log_to_file(out / f"eval_{domain}.log", append=True):
            if not args.solo_reporte:
                print(f"E5-ALPHA {domain} | device {device} | smoke={args.smoke}", flush=True)
                start = time.perf_counter()
                if domain == "sinusoides":
                    # one thread on CPU, as eval_e4_k.py (small batches: threads only add overhead)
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
