"""Experiment E3: Nav2D with goals outside the training square. Evaluation only.

    uv run python scripts/eval_e3_ood_nav2d.py [--device cuda] [--smoke]   # evaluate (reuses finished runs) + report
    uv run python scripts/eval_e3_ood_nav2d.py --reevaluar                  # evaluate again even if returns_*.npz exist
    uv run python scripts/eval_e3_ood_nav2d.py --solo-reporte [--smoke]    # only tables and figures

Every model of configs/E3-OOD.yaml (14 specs x 3 seeds, the model of its own config) is evaluated with the
protocol of test_maml_point.py (its own alpha, termination and reward) on two goal sets: ID = the 40 official
goals (np.random.seed(1), U[-0.5, 0.5]^2) and OOD = 40 goals in [-1, 1]^2 minus [-0.5, 0.5]^2 (rejection
sampling with RandomState(1)).
Reads only the models it evaluates (results/02_nav2d/ and results/03_experimentos/{E1,E9}/, model.pt).
Output: results/03_experimentos/E3/{config.yaml, env.json, <spec>/seed<N>/{returns_id.npz, returns_ood.npz,
metrics.json, env.json}}; tables, figures, e3_resumen.json and eval.log in figures/03_experimentos/E3/
(smoke: results/smoke/... and figures/smoke/...). The ID control against Nav2D / E1 / E9 reads their
summaries in figures/ only if present.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maml.experiment_nav2d import (bootstrap_median_band, evaluate_variant, goal_stats,  # noqa: E402
                                 load_nav2d_model, ood_goals, optimal_return_floor, paired_difference, per_goal,
                                 relative_returns, result_stats, stand_still)
from maml.common import environment, get_device, load_config, log_to_file, save_json  # noqa: E402
from maml.nav2d_report import plt  # noqa: E402  (sets the Agg backend)

CONFIG = Path("configs") / "E3-OOD.yaml"
SETS = ("id", "ood")
SET_LABEL = {"id": "ID", "ood": "OOD"}
NPZ_KEYS = ("goals", "returns", "returns_other", "lengths", "final_distance", "terminated", "figure_path",
            "figure_path_length", "other_reward")
# fig_e3_retorno_pasos: color, linestyle, marker
STYLE = {"E9-N2-100IT": ("g", "-", "o"), "E9-N2-COD": ("#0284c7", "-", "D"), "N2-MAML": ("#15803d", ":", "o"),
         "N2-PRE": ("b", "--", "s"), "N2-RANDOM": ("k", ":", "^"), "N2-ORACLE": ("r", "-.", "v")}
H4_COLORS = {"E9-N2-100IT": "g", "N2-MAML": "g", "E1-N2-FOMAML-100IT": "#d97706", "E1-N2-FOMAML": "#d97706",
             "N1-MAML-ADAM": "#7c3aed", "N1-MAML": "#7c3aed"}


# ------------------------------------------------------------------------------------------ evaluation


def protocol(cfg, config, smoke):
    """What decides the numbers of one run (compared as JSON to reuse a finished run)."""
    ev = dict(config["evaluation"])
    if smoke:
        ev.update(goals=cfg["smoke"]["goals"], trajectories=cfg["smoke"]["trajectories"])
    return json.loads(json.dumps({"env": config["env"], "policy": config["policy"],
                                  "algorithm": config["algorithm"], "evaluation": ev,
                                  "evaluated_model": (config.get("training") or {}).get("evaluated_model"),
                                  "goals": cfg["goals"], "figure_goal_id": cfg["figure_goal_id"],
                                  "figure_goal_ood": cfg["figure_goal_ood"], "smoke": smoke}))


def model_std(params):
    return None if params is None or "log_std" not in params else params["log_std"].exp().cpu().tolist()


def scales(config):
    """(name, returns key, reward kind): the spec's reward, plus -dist on the same trajectories for N1."""
    reward = config["env"]["reward"]
    out = [("principal", "returns", reward)]
    if reward == "dist2":
        out.append(("dist", "returns_other", "dist"))
    return out


def run_stats(arrays, config, cfg):
    horizon = config["env"]["horizon"]
    return {name: {s: result_stats(arrays[s], kind, key, horizon, cfg["arrive_radius"])
                   for s in SETS} | {"recompensa": kind}
            for name, key, kind in scales(config)}


def evaluate_run(cfg, spec, seed, device, smoke, folder):
    params, config, label = load_nav2d_model(spec, seed, device, smoke)
    overrides = {}
    if smoke:
        overrides.update(goals=cfg["smoke"]["goals"], trajectories=cfg["smoke"]["trajectories"])
    n_goals = overrides.get("goals", cfg["goals"]["count"])
    goals_ood = ood_goals(n_goals, cfg["goals"]["seed"], cfg["goals"]["inner"], cfg["goals"]["outer"])
    arrays, seconds = {}, {}
    for name, goals, figure_goal in (("id", None, cfg["figure_goal_id"]), ("ood", goals_ood, cfg["figure_goal_ood"])):
        start = time.perf_counter()
        result = evaluate_variant(params, config, device, seed, {**overrides, "figure_goal": figure_goal}, goals)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds[name] = time.perf_counter() - start
        arrays[name] = {k: result[k] for k in NPZ_KEYS}
        arrays[name]["other_reward"] = np.array(result["other_reward"])
    folder.mkdir(parents=True, exist_ok=True)
    for name in SETS:
        np.savez_compressed(folder / f"returns_{name}.npz", **arrays[name])
    metrics = {"spec": spec, "seed": seed, "modelo_evaluado": label, "std_politica": model_std(params),
               "recompensa": config["env"]["reward"], "terminacion": config["env"]["termination"],
               "alpha_test": [config["evaluation"]["alpha_first"], config["evaluation"]["alpha_rest"]],
               "oraculo": config["method"] == "oracle", "horizonte": config["env"]["horizon"], "segundos": seconds,
               "protocolo": protocol(cfg, config, smoke), "resumen": run_stats(arrays, config, cfg)}
    save_json(folder / "metrics.json", metrics)
    save_json(folder / "env.json", environment(device))
    main_stats = metrics["resumen"]["principal"]
    print(f"{spec:<19} s{seed} ({label:<6}) | ID  ret {fmt_list(main_stats['id']['retorno_media'])}"
          f" | rel med {fmt_list(main_stats['id']['rel_mediana'], 3)}", flush=True)
    print(f"{'':<19}    {'':<8} | OOD ret {fmt_list(main_stats['ood']['retorno_media'])}"
          f" | rel med {fmt_list(main_stats['ood']['rel_mediana'], 3)} | {seconds['id'] + seconds['ood']:.2f} s",
          flush=True)


def evaluate_all(cfg, specs, seeds, device, root, smoke, reevaluate):
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    save_json(root / "env.json", environment(device))
    for spec in specs:
        for seed in seeds:
            folder = root / spec / f"seed{seed}"
            done = all((folder / f).exists() for f in ("returns_id.npz", "returns_ood.npz", "metrics.json"))
            if done and not reevaluate:
                stored = json.loads((folder / "metrics.json").read_text(encoding="utf-8")).get("protocolo")
                if stored == protocol(cfg, load_config(spec), smoke):
                    print(f"{spec} s{seed}: ya evaluada (usar --reevaluar para repetir)", flush=True)
                    continue
                print(f"{spec} s{seed}: el protocolo cambió, se re-evalúa", flush=True)
            evaluate_run(cfg, spec, seed, device, smoke, folder)


# --------------------------------------------------------------------------------------------- report


def fmt(x, digits=2):
    return "" if x is None else f"{x:.{digits}f}"


def fmt_list(values, digits=2):
    return " / ".join(fmt(v, digits) for v in values)


def load_runs(root, specs):
    """{spec: [run]} with the arrays of returns_{id,ood}.npz and metrics.json (only this experiment's files)."""
    runs = {}
    for spec in specs:
        for folder in sorted((root / spec).glob("seed*")):
            if not all((folder / f).exists() for f in ("returns_id.npz", "returns_ood.npz", "metrics.json")):
                continue
            run = {"metrics": json.loads((folder / "metrics.json").read_text(encoding="utf-8"))}
            for name in SETS:
                with np.load(folder / f"returns_{name}.npz") as data:
                    run[name] = {k: data[k] for k in data.files}
            run["seed"] = run["metrics"]["seed"]
            runs.setdefault(spec, []).append(run)
    return runs


def run_scales(run):
    out = [("principal", "returns", run["metrics"]["recompensa"])]
    if run["metrics"]["recompensa"] == "dist2":
        out.append(("dist", "returns_other", "dist"))
    return out


def averaged(runs, name, key, arrive_radius):
    """Per-goal arrays averaged over seeds: (steps, G)."""
    return np.mean([per_goal(r[name], key, arrive_radius) for r in runs], 0)


def horizon_of(runs):
    return runs[0]["metrics"].get("horizonte", 100)


def seed_mean_stats(runs, name, key, kind, cfg):
    r, horizon = cfg["arrive_radius"], horizon_of(runs)
    return goal_stats(averaged(runs, name, key, r), runs[0][name]["goals"], kind, horizon,
                      averaged(runs, name, "final_distance", r), averaged(runs, name, "terminated", r),
                      averaged(runs, name, "arrived", r))


def rel_rows(runs, name, key, kind):
    """(G, steps): per-goal relative return averaged over seeds."""
    pg = averaged(runs, name, key, 0.01)
    return relative_returns(pg, runs[0][name]["goals"], kind, horizon_of(runs)).T


def scale_for_dist(spec_runs):
    """The returns key in the -dist scale (N1: returns_other)."""
    return "returns_other" if spec_runs[0]["metrics"]["recompensa"] == "dist2" else "returns"


def build_summary(cfg, runs, specs):
    summary = {"specs": {}, "pares": {}, "piso_optimo": {}, "por_meta": {}}
    goals = {s: next(iter(runs.values()))[0][s]["goals"] for s in SETS} if runs else {}
    for s in SETS if runs else ():
        summary["piso_optimo"][s] = {}
        horizon = horizon_of(next(iter(runs.values())))
        for kind in ("dist", "dist2"):
            floor = optimal_return_floor(goals[s], kind, horizon=horizon)
            rel = relative_returns(floor, goals[s], kind, horizon)
            summary["piso_optimo"][s][kind] = {"rel_mediana": float(np.median(rel)),
                                               "rel_agregado": float(floor.mean() / stand_still(goals[s], kind, horizon).mean())}
        norms = np.linalg.norm(goals[s], axis=-1)
        summary["por_meta"][s] = {"goals": goals[s].tolist(), "norma_2": norms.tolist(),
                                  "norma_inf": np.abs(goals[s]).max(-1).tolist(), "rel_por_spec": {}}
    for spec in specs:
        if spec not in runs:
            continue
        rs = runs[spec]
        entry = summary["specs"][spec] = {"semillas": [r["seed"] for r in rs],
                                          "std_politica": {r["seed"]: r["metrics"]["std_politica"] for r in rs},
                                          "modelo_evaluado": rs[0]["metrics"]["modelo_evaluado"],
                                          "alpha_test": rs[0]["metrics"]["alpha_test"],
                                          "terminacion": rs[0]["metrics"]["terminacion"], "escalas": {}}
        for scale, key, kind in run_scales(rs[0]):
            sc = entry["escalas"][scale] = {"recompensa": kind}
            for s in SETS:
                sc[s] = {"por_semilla": {r["seed"]: result_stats(r[s], kind, key, horizon_of(rs), cfg["arrive_radius"])
                                         for r in rs},
                         "promedio_semillas": seed_mean_stats(rs, s, key, kind, cfg)}
                summary["por_meta"][s]["rel_por_spec"].setdefault(spec, {})[kind] = rel_rows(rs, s, key, kind).T.tolist()
    for group in ("principal", "secundario"):
        for maml_spec, pre_spec in cfg["pairs"][group]:
            if maml_spec not in runs or pre_spec not in runs:
                continue
            pre_by_seed = {r["seed"]: r for r in runs[pre_spec]}
            pair = summary["pares"][f"{maml_spec} - {pre_spec}"] = {"grupo": group, "escalas": {}}
            for scale, key, kind in run_scales(runs[maml_spec][0]):
                part = pair["escalas"][scale] = {"recompensa": kind}
                for s in SETS:
                    g = runs[maml_spec][0][s]["goals"]
                    h = horizon_of(runs[maml_spec])
                    by_seed = {r["seed"]: paired_difference(per_goal(r[s], key), per_goal(pre_by_seed[r["seed"]][s], key),
                                                            g, kind, cfg["pairs"]["steps"], h)
                               for r in runs[maml_spec] if r["seed"] in pre_by_seed}
                    mean = paired_difference(averaged(runs[maml_spec], s, key, 0.01),
                                             averaged(runs[pre_spec], s, key, 0.01), g, kind, cfg["pairs"]["steps"], h)
                    part[s] = {"por_semilla": by_seed, "promedio_semillas": mean}
    return summary


def control_id(cfg, runs, smoke):
    """ID returns against the summaries of Nav2D / E9 / E1 (same model, goals and noise), if present."""
    if smoke:
        return {"estado": "omitido (smoke: 8 metas y 4 trayectorias, otro protocolo)"}
    refs = {}
    for path, getter in ((Path("figures/02_nav2d/n1_resumen.json"), lambda d: d.get("corridas", {})),
                         (Path("figures/03_experimentos/E9/e9_resumen.json"), lambda d: d.get("corridas", {}))):
        if path.exists():
            for spec, entries in getter(json.loads(path.read_text(encoding="utf-8"))).items():
                for e in entries:
                    refs.setdefault((spec, e["semilla"]), (str(path), e["media_por_paso"]))
    e1 = Path("figures/03_experimentos/E1/e1_resumen.json")
    if e1.exists():
        for panel in (json.loads(e1.read_text(encoding="utf-8")).get("nav2d") or {}).values():
            for role in ("MAML", "FOMAML"):
                for e in panel.get(role, []):
                    refs.setdefault((e["spec"], e["semilla"]), (str(e1), e["media"]))
    checks = []
    for spec, rs in runs.items():
        for r in rs:
            ref = refs.get((spec, r["seed"]))
            if ref is None:
                continue
            ours = per_goal(r["id"], "returns").mean(-1)
            theirs = np.asarray(ref[1][: len(ours)])
            diff = np.abs(ours - theirs)
            checks.append({"spec": spec, "semilla": r["seed"], "fuente": ref[0], "max_dif_abs": float(diff.max()),
                           "max_dif_rel": float((diff / np.abs(theirs)).max()),
                           "identico": bool(np.array_equal(ours, theirs)),
                           "coincide_rtol_1e-4": bool(np.allclose(ours, theirs, rtol=1e-4, atol=0))})
    return {"estado": "hecho" if checks else "sin resúmenes de referencia en figures/", "chequeos": checks}


# --------------------------------------------------------------------------------------------- tables


def stat(st, key, step):
    values = st.get(key)
    return None if values is None or step >= len(values) else values[step]


def tex_escape(text):
    return str(text).replace("_", r"\_").replace("%", r"\%")


def table_rows(cfg, summary, specs):
    """tab_e3_ood: seed-averaged per goal, ID and OOD, steps of cfg['table_steps'] (rows: spec, scale, step)."""
    rows = []
    for spec in specs:
        entry = summary["specs"].get(spec)
        if entry is None:
            continue
        for scale, sc in entry["escalas"].items():
            for step in cfg["table_steps"]:
                row = {"spec": spec, "recompensa": "-dist^2" if sc["recompensa"] == "dist2" else "-dist", "paso": step}
                for s in SETS:
                    st = sc[s]["promedio_semillas"]
                    pct = stat(st, "fraccion_llega_001", step)
                    row.update({f"{SET_LABEL[s]}_retorno": stat(st, "retorno_media", step),
                                f"{SET_LABEL[s]}_rel_mediana": stat(st, "rel_mediana", step),
                                f"{SET_LABEL[s]}_rel_agregado": stat(st, "rel_agregado", step),
                                f"{SET_LABEL[s]}_dist_final_mediana": stat(st, "dist_final_mediana", step),
                                f"{SET_LABEL[s]}_pct_llega_001": None if pct is None else 100 * pct})
                rows.append(row)
    return rows


DIGITS = {"retorno": 2, "rel_mediana": 3, "rel_agregado": 3, "dist_final_mediana": 3, "pct_llega_001": 0}


def write_table(out, rows):
    if not rows:
        return
    cols = list(rows[0])
    with open(out / "tab_e3_ood.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        for row in rows:
            writer.writerow([row[c] if c in ("spec", "recompensa", "paso") else
                             ("—" if row[c] is None else fmt(row[c], DIGITS[c.split("_", 1)[1]])) for c in cols])
    head = ["Spec", "Recompensa", "Paso"] + [f"{s} {h}" for s in ("ID", "OOD")
                                             for h in ("retorno", r"$r_\mathrm{rel}$ med.", r"$r_\mathrm{rel}$ agr.",
                                                       r"dist. final med.", r"\% llega")]
    lines = [r"\begin{tabular}{ll r " + "rrrrr " * 2 + "}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    previous = None
    for row in rows:
        if previous is not None and row["spec"] != previous:
            lines.append(r"\midrule")
        previous = row["spec"]
        reward = r"$-d^2$" if row["recompensa"] == "-dist^2" else r"$-d$"
        cells = [tex_escape(row["spec"]), reward, str(row["paso"])]
        for c in cols[3:]:
            cells.append("---" if row[c] is None else f"${fmt(row[c], DIGITS[c.split('_', 1)[1]])}$")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_e3_ood.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def seeds_csv(out, summary, specs):
    rows = []
    for spec in specs:
        entry = summary["specs"].get(spec)
        if entry is None:
            continue
        for scale, sc in entry["escalas"].items():
            for s in SETS:
                sources = [(str(k), v) for k, v in sc[s]["por_semilla"].items()] + [("media", sc[s]["promedio_semillas"])]
                for seed, st in sources:
                    for step in range(len(st["retorno_media"])):
                        row = {"tipo": "metricas", "spec": spec, "semilla": seed, "conjunto": SET_LABEL[s],
                               "recompensa": sc["recompensa"], "paso": step}
                        for key, values in st.items():
                            if isinstance(values, list):
                                row[key] = values[step]
                        rows.append(row)
    for name, pair in summary["pares"].items():
        for scale, part in pair["escalas"].items():
            for s in SETS:
                sources = [(str(k), v) for k, v in part[s]["por_semilla"].items()] + \
                          [("media", part[s]["promedio_semillas"])]
                for seed, d in sources:
                    for i, step in enumerate(d["pasos"]):
                        rows.append({"tipo": "diferencia_pareada", "spec": name, "semilla": seed,
                                     "conjunto": SET_LABEL[s], "recompensa": part["recompensa"], "paso": step,
                                     "rel_mediana_diferencia": d["rel_mediana_diferencia"][i],
                                     "ret_mediana_diferencia": d["ret_mediana_diferencia"][i],
                                     "fraccion_maml_mejor": d["fraccion_maml_mejor"][i]})
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with open(out / "tab_e3_ood_semillas.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (fmt(v, 6) if isinstance(v, float) else v) for k, v in row.items()})


# -------------------------------------------------------------------------------------------- figures


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)


def _median_curve(ax, rows, label, color, ls, marker, steps, oracle=False):
    if oracle:
        rows = np.tile(rows[:, :1], (1, steps))  # make_point_plots.py:20-25: the oracle as a flat line
    rows = rows[:, :steps]
    x = np.arange(rows.shape[1])
    low, high = bootstrap_median_band(rows)
    ax.fill_between(x, low, high, color=color, alpha=0.15, lw=0)
    ax.plot(x, np.median(rows, 0), linestyle=ls, marker=marker, color=color, label=label, lw=2, markersize=7)


def _reference_lines(ax, floor, steps):
    ax.axhline(1.0, color="#555555", ls=":", lw=1)
    ax.text(steps - 1, 1.05, "quedarse quieto", ha="right", va="bottom", fontsize=8, color="#555555")
    ax.axhline(floor, color="#999999", ls="--", lw=0.8)
    ax.text(steps - 1, floor * 1.08, f"piso óptimo ({floor:.3f})", ha="right", va="bottom", fontsize=8,
            color="#777777")


def returns_figure(cfg, runs, summary):
    steps = cfg["figure_steps"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, s in zip(axes, SETS):
        for spec, (color, ls, marker) in STYLE.items():
            if spec not in runs:
                continue
            _median_curve(ax, rel_rows(runs[spec], s, "returns", "dist"), f"{spec} ({len(runs[spec])} sem.)",
                          color, ls, marker, steps, oracle=spec.endswith("ORACLE"))
        _reference_lines(ax, summary["piso_optimo"][s]["dist"]["rel_mediana"], steps)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(steps))
        ax.set_xlabel("number of gradient steps", fontsize=13)
        ax.set_title(f"{SET_LABEL[s]}: " + ("metas en [-0.5, 0.5]²" if s == "id" else
                                            "metas en [-1, 1]² \\ [-0.5, 0.5]²"), fontsize=13)
    axes[0].set_ylabel("retorno relativo, mediana por meta (log; menor es mejor)", fontsize=11)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.07))
    fig.text(0.01, -0.11, "−distancia (escala de la Tabla 4). Por meta: media de las semillas; curva: mediana sobre "
             "metas; banda: bootstrap 68% de la mediana. r_rel = R / (−H‖g‖); 1 = quedarse quieto.",
             fontsize=8, color="#555555")
    fig.tight_layout()
    return fig


def h4_figure(cfg, runs, summary):
    steps = cfg["figure_steps"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, s in zip(axes, SETS):
        for group, ls, marker in (("sano", "-", "o"), ("colapsado", "--", "x")):
            for spec in cfg["h4"][group]:
                if spec not in runs:
                    continue
                stds = [np.mean(r["metrics"]["std_politica"]) for r in sorted(runs[spec], key=lambda r: r["seed"])]
                label = f"{spec} (std {'/'.join(f'{v:.2f}' for v in stds)})"
                _median_curve(ax, rel_rows(runs[spec], s, scale_for_dist(runs[spec]), "dist"), label,
                              H4_COLORS[spec], ls, marker, steps)
        _reference_lines(ax, summary["piso_optimo"][s]["dist"]["rel_mediana"], steps)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(steps))
        ax.set_xlabel("number of gradient steps", fontsize=13)
        ax.set_title(f"H4, {SET_LABEL[s]}: std sano (—) vs colapsado (--)", fontsize=13)
    axes[0].set_ylabel("retorno relativo en −distancia, mediana por meta (log)", fontsize=11)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.text(0.01, -0.15, "std por semilla (0/1/2) = media de exp(log_std) del modelo evaluado. N1-*: mismas "
             "trayectorias evaluadas con −distancia (returns_other).", fontsize=8, color="#555555")
    fig.tight_layout()
    return fig


def distance_figure(cfg, runs):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    colors = {spec: STYLE[spec][0] for spec in STYLE}
    for ax, step in zip(axes, (1, 3)):
        for spec in cfg["distance_figure"]:
            if spec not in runs:
                continue
            oracle = spec.endswith("ORACLE")
            for s, marker in (("id", "o"), ("ood", "^")):
                rows = rel_rows(runs[spec], s, "returns", "dist")
                x = np.abs(runs[spec][0][s]["goals"]).max(-1)
                hollow = spec == "N2-MAML"  # its color is close to E9-N2-100IT's
                ax.scatter(x, rows[:, 0 if oracle else step], s=22, marker=marker, alpha=0.8,
                           facecolors="none" if hollow else colors[spec], edgecolors=colors[spec],
                           label=f"{spec}{' (paso 0)' if oracle else ''}" if s == "id" else None)
        ax.axvline(0.5, color="#555555", ls=":", lw=1)
        ax.axhline(1.0, color="#999999", ls=":", lw=0.8)
        ax.set_yscale("log")
        ax.set_xlim([0, 1.02])  # goals_ood[0] has ||g||inf = 0.9998
        ax.set_xlabel("‖g‖∞ (o: ID, ▲: OOD)", fontsize=12)
        ax.set_title(f"paso {step}", fontsize=13)
    axes[0].set_ylabel("retorno relativo por meta (media de semillas; log)", fontsize=11)
    axes[1].legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    return fig


def trajectories_figure(cfg, runs):
    tcfg = cfg["trajectories"]
    lim = tcfg["lim"]
    panels = [(tcfg["specs"][0], ["dodgerblue", "darkblue"]), (tcfg["specs"][1], ["limegreen", "darkgreen"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    outside = []
    goal = None
    for ax, (spec, colors) in zip(axes, panels):
        run = next((r for r in runs.get(spec, []) if r["seed"] == tcfg["seed"]), None)
        if run is not None:
            data = run["ood"]
            goal = data["goals"][cfg["figure_goal_ood"]]
            for step, style, color in zip(tcfg["steps"], (":", "-"), colors):
                if step >= len(data["figure_path"]):
                    continue
                points = data["figure_path"][step][: int(data["figure_path_length"][step])]
                ax.plot(points[:, 0], points[:, 1], style, color=color, lw=2)
                if np.abs(points).max() > lim:
                    outside.append(f"{spec} paso {step}")
            ax.plot(goal[0], goal[1], "r*", markersize=22, markeredgewidth=0)
        ax.plot([-.5, .5, .5, -.5, -.5], [-.5, -.5, .5, .5, -.5], color="#888888", ls=":", lw=1)
        ax.set_title(spec, fontsize=16)
        ax.legend(["pre-update", "3 steps", "goal position", "cuadrado de entrenamiento"], fontsize=11,
                  loc="upper right")
        ax.set_xlim([-lim, lim])
        ax.set_ylim([-lim, lim])
        ax.set_aspect("equal")
    note = f"semilla {tcfg['seed']}, meta OOD {cfg['figure_goal_ood']}"
    if goal is not None:
        note += f" = ({goal[0]:.2f}, {goal[1]:.2f})"
    if outside:
        note += "; salen del marco: " + ", ".join(outside)
    fig.suptitle(note, fontsize=10, color="#555555", x=0.99, ha="right")
    fig.tight_layout()
    return fig, outside


# ----------------------------------------------------------------------------------------------- main


def print_report(summary, cfg, specs):
    print("\n=== E3: mediana del retorno relativo (promedio de semillas por meta), pasos 0..4; menor es mejor ===")
    for s in SETS:
        print(f"piso optimo {SET_LABEL[s]}: -dist {summary['piso_optimo'][s]['dist']['rel_mediana']:.4f}, "
              f"-dist^2 {summary['piso_optimo'][s]['dist2']['rel_mediana']:.4f}")
    for spec in specs:
        entry = summary["specs"].get(spec)
        if entry is None:
            continue
        for scale, sc in entry["escalas"].items():
            tag = f"{spec} [{sc['recompensa']}]"
            for s in SETS:
                st = sc[s]["promedio_semillas"]
                print(f"{tag:<28} {SET_LABEL[s]:<3} rel med {fmt_list(st['rel_mediana'], 3)} | agr "
                      f"{fmt_list(st['rel_agregado'], 3)} | llega<0.01 {fmt_list(st['fraccion_llega_001'], 2)}")
    print("\n=== Diferencia pareada MAML - PRE (promedio de semillas), pasos "
          f"{cfg['pairs']['steps']}: mediana rel (<0 MAML mejor) y fraccion MAML mejor ===")
    for name, pair in summary["pares"].items():
        for scale, part in pair["escalas"].items():
            for s in SETS:
                d = part[s]["promedio_semillas"]
                print(f"{name:<28} [{part['recompensa']:<5}] {SET_LABEL[s]:<3} "
                      f"{fmt_list(d['rel_mediana_diferencia'], 3)} | {fmt_list(d['fraccion_maml_mejor'], 2)}")


def report(cfg, specs, root, out, smoke):
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root, specs)
    if not runs:
        print("No hay corridas de E3 en", root)
        return None
    summary = build_summary(cfg, runs, specs)
    summary["smoke"] = smoke
    summary["control_id"] = control_id(cfg, runs, smoke)
    write_table(out, table_rows(cfg, summary, specs))
    seeds_csv(out, summary, specs)
    save(returns_figure(cfg, runs, summary), out, "fig_e3_retorno_pasos_pytorch")
    save(h4_figure(cfg, runs, summary), out, "fig_e3_variantes_h4_pytorch")
    save(distance_figure(cfg, runs), out, "fig_e3_relativo_vs_distancia_pytorch")
    fig, outside = trajectories_figure(cfg, runs)
    save(fig, out, "fig_e3_trayectorias_pytorch")
    summary["trayectorias_fuera_del_marco"] = outside
    save_json(out / "e3_resumen.json", summary)
    print_report(summary, cfg, specs)
    ctrl = summary["control_id"]
    print(f"\nControl ID contra spec 02 / E1 / E9: {ctrl['estado']}")
    for c in ctrl.get("chequeos", []):
        print(f"  {c['spec']:<19} s{c['semilla']}: identico={c['identico']} coincide_rtol_1e-4={c['coincide_rtol_1e-4']} "
              f"max_dif_abs={c['max_dif_abs']:.2e}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--smoke", action="store_true", help="8 metas ID y 8 OOD, 4 trayectorias, semilla 0")
    parser.add_argument("--solo-reporte", action="store_true", help="solo tablas y figuras (no evalúa modelos)")
    parser.add_argument("--reevaluar", action="store_true", help="re-evaluar aunque existan returns_{id,ood}.npz")
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    specs = cfg["principal"] + cfg["secundario"]
    seeds = cfg["smoke"]["seeds"] if args.smoke else cfg["seeds"]
    prefix = Path("smoke") if args.smoke else Path("")
    root = Path("results") / prefix / "03_experimentos" / "E3"
    out = Path("figures") / prefix / "03_experimentos" / "E3"
    out.mkdir(parents=True, exist_ok=True)
    with log_to_file(out / "eval.log"):
        if not args.solo_reporte:
            device = get_device(args.device)
            print(f"E3-OOD | device {device} | {len(specs)} specs x {len(seeds)} semillas | smoke={args.smoke}",
                  flush=True)
            start = time.perf_counter()
            evaluate_all(cfg, specs, seeds, device, root, args.smoke, args.reevaluar)
            print(f"Evaluación: {time.perf_counter() - start:.1f} s", flush=True)
        report(cfg, specs, root, out, args.smoke)


if __name__ == "__main__":
    main()
