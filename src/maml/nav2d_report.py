"""Tables and figures of the 2D navigation replication from the runs in results/02_nav2d/.

- R1: Table 4 (MAML row) against N1-MAML and N2-MAML, per seed.
- R3: the data the authors published for Fig. 4 (icml/icml_point_results_*.pkl, read with pickletools,
  never pickle.load) against our four curves.
- Fig. 4 top and bottom with the design of icml/make_point_plots.py and icml/make_paths_plot.py
  (colors, markers, axes, title). Nothing is read from the paper's image.
"""

import csv
import json
import pickletools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

PUBLISHED_DIR = Path("Repositorio Paper") / "maml_rl-master" / "icml"
TABLE4 = {"MAML": [-40.41, -11.68, -3.33, -3.23], "context vector": [-42.42, -13.90, -5.17, -3.18]}
FIG_STEPS = 4  # make_point_plots.py:18 (steps 0 to 3)
GOAL_FIG4 = (-0.29554775, 0.37811744)  # make_paths_plot.py:8

# make_point_plots.py:40-43 (color, linestyle, marker, label); FOMAML and Adam are ours (level 3).
STYLE = {
    "MAML": ("g", "-", "o", "MAML (ours)"),
    "PRE": ("b", "--", "s", "pretrained"),
    "RANDOM": ("k", ":", "^", "random"),
    "ORACLE": ("r", "-.", "v", "oracle"),
    "FOMAML": ("#d97706", "-", "D", "FOMAML (propio)"),
    "MAML-ADAM": ("#7c3aed", "-", "P", "MAML + Adam (propio)"),
}
PUBLISHED_FILES = {"MAML": "maml", "PRE": "sens0", "RANDOM": "random", "ORACLE": "oracle"}


# ------------------------------------------------------------------------------------ published data


def read_published(name, folder=PUBLISHED_DIR, prefix="icml_point_results_"):
    """<prefix><name>.pkl -> array (steps, goals), without executing the pickle (the locomotion report reuses it with
    the prefixes icml_cheetah_results_, icml_cheetahdirec_results_, ...).

    The files are protocol-0 pickles of {'task_avg_returns': [[float, ...], ...]} (test_maml_point.py:
    109-121): a LIST opcode opens each list (the first one is the outer list) and FLOAT opcodes are the
    values. Any other opcode with an argument is rejected.
    """
    data = (Path(folder) / f"{prefix}{name}.pkl").read_bytes()
    if not data.startswith(b"\x80"):  # protocol-0 ASCII pickle: guard against Windows Git CRLF checkout
        data = data.replace(b"\r\n", b"\n")
    lists, key = [], None
    for opcode, arg, _ in pickletools.genops(data):
        if opcode.name in ("STRING", "BINUNICODE", "SHORT_BINSTRING", "UNICODE"):
            key = arg
        elif opcode.name in ("LIST", "EMPTY_LIST"):
            lists.append([])
        elif opcode.name in ("FLOAT", "BINFLOAT"):
            lists[-1].append(float(arg))
        elif opcode.name not in ("MARK", "DICT", "EMPTY_DICT", "PUT", "BINPUT", "APPEND", "APPENDS",
                                 "SETITEM", "SETITEMS", "STOP", "PROTO", "MEMOIZE", "FRAME"):
            raise ValueError(f"Opcode inesperado en {name}.pkl: {opcode.name}")
    assert key == "task_avg_returns" and not lists[0], f"Estructura inesperada en {name}.pkl"
    return np.array(lists[1:])


def published_all(folder=PUBLISHED_DIR):
    return {method: read_published(name, folder) for method, name in PUBLISHED_FILES.items()}


# ---------------------------------------------------------------------------------------- our runs


def method_of(spec):
    return spec.split("-", 1)[1]


def load_runs(root, specs):
    """{spec: [run, ...]} with config, metrics and per-goal returns of the evaluated model."""
    runs = {}
    for spec in specs:
        for folder in sorted((Path(root) / spec).glob("seed*")):
            if not (folder / "metrics.json").exists() or not (folder / "returns.npz").exists():
                continue
            config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            arrays = dict(np.load(folder / "returns.npz"))
            label = "random" if config["method"] == "random" else config["training"]["evaluated_model"]
            alt = {"best": "last", "last": "best"}.get(label)
            run = {"spec": spec, "seed": config["seed"], "config": config, "metrics": metrics, "label": label,
                   "per_goal": arrays[f"returns_{label}"].mean(-1),  # (steps, goals)
                   "per_goal_other": arrays[f"returns_other_{label}"].mean(-1),
                   "path": arrays[f"figure_path_{label}"], "path_length": arrays[f"figure_path_length_{label}"],
                   "goals": arrays["goals"]}
            if alt and f"returns_{alt}" in arrays:
                run["per_goal_alt"] = arrays[f"returns_{alt}"].mean(-1)
            runs.setdefault(spec, []).append(run)
    return runs


def ci95(per_goal):
    n = per_goal.shape[1]
    return 1.96 * per_goal.std(1, ddof=1) / np.sqrt(n) if n > 1 else np.zeros(per_goal.shape[0])


def bootstrap_band(rows, ci=68, n_boot=10000, seed=0):
    """seaborn tsplot default (ci=68, bootstrap over units = goals) [DEDUCIDO]."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, rows.shape[0], size=(n_boot, rows.shape[0]))
    means = rows[idx].mean(1)
    return np.percentile(means, 50 - ci / 2, 0), np.percentile(means, 50 + ci / 2, 0)


# -------------------------------------------------------------------------------------------- tables


def _fmt(x):
    return "" if x is None else f"{x:.4f}"


def comparisons(runs, published):
    """R1 (Table 4) and R3 (published data) rows."""
    r1, r3 = [], []
    for family in ("N1", "N2"):
        for run in runs.get(f"{family}-MAML", []):
            variants = [("principal", run["per_goal"], run["config"]["env"]["reward"])]
            if family == "N1":
                variants.append(("mismas trayectorias con -dist", run["per_goal_other"], "dist"))
            for name, per_goal, reward in variants:
                mean, half = per_goal.mean(1), ci95(per_goal)
                for step, paper in enumerate(TABLE4["MAML"]):
                    r1.append({"spec": run["spec"], "semilla": run["seed"], "recompensa": reward, "variante": name,
                               "paso": step, "nuestro": mean[step], "ic95": half[step], "paper": paper,
                               "cociente": mean[step] / paper,
                               "paper_en_ic": bool(abs(paper - mean[step]) <= half[step])})
        for method in ("MAML", "PRE", "RANDOM", "ORACLE"):
            pub = published[method]
            for run in runs.get(f"{family}-{method}", []):
                variants = [(run["config"]["env"]["reward"], run["per_goal"])]
                if family == "N1":
                    variants.append(("dist", run["per_goal_other"]))
                for reward, per_goal in variants:
                    for step in range(min(len(per_goal), len(pub))):
                        r3.append({"spec": run["spec"], "metodo": method, "semilla": run["seed"],
                                   "recompensa": reward, "paso": step, "nuestro": per_goal[step].mean(),
                                   "nuestro_p25": np.percentile(per_goal[step], 25),
                                   "nuestro_p75": np.percentile(per_goal[step], 75),
                                   "publicado": pub[step].mean(), "publicado_p25": np.percentile(pub[step], 25),
                                   "publicado_p75": np.percentile(pub[step], 75),
                                   "cociente": per_goal[step].mean() / pub[step].mean(),
                                   "nota": "preentrenado dudoso (sens0.pkl)" if method == "PRE" else ""})
    return r1, r3


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (_fmt(v) if isinstance(v, float) else v) for k, v in row.items()})


def table_rows(runs, published):
    """tab_n1: Table 4 layout (steps 0 to 3), paper, published data and our runs per seed."""
    rows = [{"fila": "Paper, Tabla 4 (MAML)", "valores": TABLE4["MAML"], "ic": None},
            {"fila": "Paper, Tabla 4 (context vector, no replicada)", "valores": TABLE4["context vector"], "ic": None},
            {"fila": "Datos publicados (icml_point_results_maml.pkl)",
             "valores": published["MAML"][:FIG_STEPS].mean(1).tolist(), "ic": None}]
    for spec in sorted(runs):
        for run in runs[spec]:
            per_goal = run["per_goal"][:FIG_STEPS]
            reward = run["config"]["env"]["reward"]
            rows.append({"fila": f"{spec} semilla {run['seed']} ({'-dist^2' if reward == 'dist2' else '-dist'})",
                         "valores": per_goal.mean(1).tolist(), "ic": ci95(per_goal).tolist()})
            if reward == "dist2":
                other = run["per_goal_other"][:FIG_STEPS]
                rows.append({"fila": f"{spec} semilla {run['seed']} (mismas trayectorias, -dist)",
                             "valores": other.mean(1).tolist(), "ic": ci95(other).tolist()})
    return rows


def write_table(out, rows):
    header = ["fila"] + [f"paso {s}" for s in range(FIG_STEPS)]
    with open(out / "tab_n1.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            cells = [f"{v:.2f}" + (f" ± {row['ic'][i]:.2f}" if row["ic"] else "")
                     for i, v in enumerate(row["valores"])]
            writer.writerow([row["fila"]] + cells + [""] * (FIG_STEPS - len(cells)))
    lines = [r"\begin{tabular}{l" + "r" * FIG_STEPS + "}", r"\toprule",
             " & ".join(["Fila"] + [f"Paso {s}" for s in range(FIG_STEPS)]) + r" \\", r"\midrule"]
    for row in rows:
        cells = [f"${v:.2f}" + (f" \\pm {row['ic'][i]:.2f}$" if row["ic"] else "$")
                 for i, v in enumerate(row["valores"])]
        name = row["fila"].replace("_", r"\_").replace("^2", r"$^2$")
        lines.append(" & ".join([name] + cells + [""] * (FIG_STEPS - len(cells))) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_n1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------- figures


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)


def _curve(ax, rows, method, label=None):
    color, style, marker, default = STYLE[method]
    steps = np.arange(rows.shape[1])
    low, high = bootstrap_band(rows)
    ax.fill_between(steps, low, high, color=color, alpha=0.2, lw=0)
    ax.plot(steps, rows.mean(0), linestyle=style, marker=marker, color=color, label=label or default,
            lw=2, markersize=8)


def returns_figure(curves, title, ylim, linthresh, note=None):
    """Fig. 4 top: curves = {method: rows (goals, steps)}; the oracle is its step-0 value repeated."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for method, rows in curves.items():
        if method == "ORACLE":
            rows = np.tile(rows[:, :1], (1, FIG_STEPS))  # make_point_plots.py:20-25
        _curve(ax, rows[:, :FIG_STEPS], method)
    ax.set_yscale("symlog", linthresh=linthresh)
    ax.set_ylim(ylim)
    ax.set_xticks(np.arange(FIG_STEPS))
    ax.set_xlabel("number of gradient steps", fontsize=16)
    ax.set_ylabel("average return (log scale)", fontsize=16)
    ax.set_title(title, fontsize=16)
    ax.legend(loc=(0.01, 0.51), fontsize=13)
    if note:
        fig.text(0.01, -0.02, note, fontsize=9, color="#555555")
    return fig


def _rows(runs, spec, seed=None, key="per_goal"):
    """(goals, steps): per-goal average return of one seed, or averaged over seeds."""
    chosen = [r for r in runs.get(spec, []) if seed is None or r["seed"] == seed]
    if not chosen:
        return None
    return np.mean([r[key] for r in chosen], 0).T


def n1_ylim(curves):
    values = np.concatenate([np.ravel(r[:, :FIG_STEPS].mean(0)) for r in curves.values()])
    return [values.min() * 1.5, min(values.max() * 0.6, -1e-3)]


def trajectories_figure(runs, family, seed):
    """Fig. 4 bottom (make_paths_plot.py): trajectory 0 of goal 6, before adapting and after 3 steps."""
    panels = [("MAML", f"{family}-MAML", ["dodgerblue", "darkblue"], "upper right"),
              ("pretrained", f"{family}-PRE", ["limegreen", "darkgreen"], "lower left")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, (title, spec, colors, loc) in zip(axes, panels):
        run = next((r for r in runs.get(spec, []) if r["seed"] == seed), None)
        if run is not None and len(run["path"]) > 3:
            for step, style, color in ((0, ":", colors[0]), (3, "-", colors[1])):
                points = run["path"][step][: run["path_length"][step]]
                ax.plot(points[:, 0], points[:, 1], style, color=color, lw=2)
        ax.plot(*GOAL_FIG4, "r*", markersize=22, markeredgewidth=0)
        ax.set_title(title, fontsize=18)
        ax.legend(["pre-update", "3 steps", "goal position"], fontsize=13, loc=loc)
        ax.set_xlim([-0.5, 0.3])
        ax.set_ylim([-0.2, 0.6])
    fig.suptitle(f"{family}, semilla {seed}", fontsize=10, color="#555555", x=0.99, ha="right")
    fig.tight_layout()
    return fig


def meta_training_figure(runs, specs):
    """Average return before (0AverageReturn) and after (1AverageReturn) adapting, per iteration."""
    shown = [s for s in specs if runs.get(s)]
    fig, axes = plt.subplots(1, len(shown), figsize=(5 * len(shown), 4), squeeze=False, sharey=True)
    for ax, spec in zip(axes[0], shown):
        color = STYLE[method_of(spec)][0]
        for run in runs[spec]:
            history = run["metrics"].get("history", [])
            its = [r["iteration"] for r in history]
            ax.plot(its, [r["pre_return"] for r in history], color=color, alpha=0.45, lw=1,
                    label="antes de adaptar" if run["seed"] == runs[spec][0]["seed"] else None)
            if history and "post_return" in history[0]:
                ax.plot(its, [r["post_return"] for r in history], color=color, lw=1.6,
                        label="después de 1 paso" if run["seed"] == runs[spec][0]["seed"] else None)
            best = run["metrics"].get("best_iteration")
            if best is not None:
                ax.axvline(best, color="#999999", lw=0.8, ls=":")
        ax.set_title(spec)
        ax.set_xlabel("meta-iteración")
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel("retorno promedio (trayectorias de entrenamiento)")
    fig.tight_layout()
    return fig


def cost_figure(runs, specs):
    shown = [s for s in specs if runs.get(s)]
    fig, ax = plt.subplots(figsize=(1.6 * len(shown) + 2, 3.5))
    for i, spec in enumerate(shown):
        values = [r["metrics"]["seconds_per_iteration"] for r in runs[spec]]
        ax.bar(i, np.mean(values), color=STYLE[method_of(spec)][0], width=0.6)
        ax.scatter([i] * len(values), values, color="#333333", s=12, zorder=3)
        ax.text(i, np.mean(values), f"{np.mean(values):.2f} s", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(shown)), shown)
    ax.set_ylabel("segundos por meta-iteración")
    fig.tight_layout()
    return fig


def stability(runs, specs):
    """P3: fraction of goals whose return goes down from step k to k + 1, per seed."""
    out = {}
    for spec in specs:
        for run in runs.get(spec, []):
            per_goal = run["per_goal"]
            if per_goal.shape[0] < 2:
                continue
            drops = (np.diff(per_goal, axis=0) < 0).mean(1)
            out.setdefault(spec, []).append({"semilla": run["seed"], "fraccion_metas_que_empeoran": drops.tolist(),
                                             "dispersion_entre_metas": per_goal.std(1, ddof=1).tolist()})
    return out


def stability_figure(stab):
    families = [(title, [s for s in stab if s.startswith(prefix)])
                for prefix, title in (("N1-", "N1 (−distancia²)"), ("N2-", "N2 (−distancia)"))]
    families = [(title, group) for title, group in families if group]
    fig, axes = plt.subplots(1, len(families), figsize=(5.2 * len(families), 3.8), squeeze=False, sharey=True)
    for ax, (title, group) in zip(axes[0], families):
        width = 0.8 / len(group)
        for i, spec in enumerate(group):
            values = np.array([s["fraccion_metas_que_empeoran"] for s in stab[spec]])
            x = np.arange(values.shape[1]) + i * width
            ax.bar(x, values.mean(0), width=width * 0.9, color=STYLE[method_of(spec)][0], label=spec)
        ax.set_xticks(np.arange(4) + 0.4 - width / 2, [f"{k}→{k + 1}" for k in range(4)])
        ax.set_title(title)
        ax.set_xlabel("paso de adaptación")
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel("fracción de metas que empeoran")
    fig.tight_layout()
    return fig


def published_figure(published):
    """The four published curves with the same design (columna 2; pretrained = sens0.pkl, dudoso)."""
    curves = {m: published[m].T for m in ("MAML", "PRE", "RANDOM", "ORACLE")}
    return returns_figure(curves, "point robot, 2d navigation", [-100, -2.0], 2,
                          note="Datos publicados por los autores (icml/*.pkl). 'pretrained' = sens0.pkl (dudoso).")


# ----------------------------------------------------------------------------------------------- main


def write_report(root, out, specs, seeds):
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root, specs)
    published = published_all()
    r1, r3 = comparisons(runs, published)
    write_csv(out / "n1_vs_paper.csv", r1)
    write_csv(out / "n1_vs_datos_publicados.csv", r3)
    write_table(out, table_rows(runs, published))
    stab = stability(runs, [s for s in specs if not s.startswith("N0")])
    summary = {
        "tabla4": TABLE4,
        "datos_publicados_medias": {m: v.mean(1).tolist() for m, v in published.items()},
        "corridas": {spec: [{"semilla": r["seed"], "modelo_evaluado": r["label"],
                             "media_por_paso": r["per_goal"].mean(1).tolist(), "ic95": ci95(r["per_goal"]).tolist(),
                             "media_por_paso_otra_recompensa": r["per_goal_other"].mean(1).tolist(),
                             "media_por_paso_modelo_alternativo": (r["per_goal_alt"].mean(1).tolist()
                                                                   if "per_goal_alt" in r else None),
                             "mejor_iteracion": r["metrics"].get("best_iteration"),
                             "segundos_por_iteracion": r["metrics"].get("seconds_per_iteration"),
                             "rechazos_trpo": r["metrics"].get("trpo_rejections")}
                            for r in rs] for spec, rs in runs.items()},
        "estabilidad": stab, "r1": r1,
    }
    (out / "n1_resumen.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float),
                                         encoding="utf-8")
    seed_options = [None] + list(seeds)
    for family in ("N1", "N2"):
        for seed in seed_options:
            curves = {m: rows for m in ("MAML", "PRE", "RANDOM", "ORACLE")
                      if (rows := _rows(runs, f"{family}-{m}", seed)) is not None}
            if not curves:
                continue
            suffix = "" if seed is None else f"_semilla{seed}"
            note = "Media sobre semillas por meta; banda: bootstrap 68% sobre metas." if seed is None else None
            if family == "N2":
                fig = returns_figure(curves, "point robot, 2d navigation", [-100, -2.0], 2, note)
            else:
                fig = returns_figure(curves, "point robot, 2d navigation (-distancia²)", n1_ylim(curves), 0.1, note)
            _save(fig, out, f"fig_{family.lower()}_retorno_pasos{suffix}_pytorch")
        if family == "N1":
            extra = {m: rows for m in ("MAML", "FOMAML", "MAML-ADAM", "PRE")
                     if (rows := _rows(runs, f"N1-{m}")) is not None}
            if extra:
                _save(returns_figure(extra, "N1: variantes propias (-distancia²)", n1_ylim(extra), 0.1,
                                     "Media sobre semillas por meta; banda: bootstrap 68% sobre metas."),
                      out, "fig_n1_retorno_pasos_extra_pytorch")
        for seed in seeds:
            if not any(r["seed"] == seed for s in (f"{family}-MAML", f"{family}-PRE") for r in runs.get(s, [])):
                continue
            name = f"fig_{family.lower()}_trayectorias_pytorch" if seed == seeds[0] else \
                f"fig_{family.lower()}_trayectorias_semilla{seed}_pytorch"
            _save(trajectories_figure(runs, family, seed), out, name)
        training_specs = [f"{family}-{m}" for m in ("MAML", "FOMAML", "MAML-ADAM", "PRE", "ORACLE")]
        if any(runs.get(s) for s in training_specs):
            _save(meta_training_figure(runs, training_specs), out, f"fig_{family.lower()}_meta_entrenamiento_pytorch")
    cost_specs = ["N1-MAML", "N1-FOMAML", "N1-MAML-ADAM", "N2-MAML"]
    if any(runs.get(s) for s in cost_specs):
        _save(cost_figure(runs, cost_specs), out, "fig_n1_costo_pytorch")
    if stab:
        _save(stability_figure(stab), out, "fig_n1_estabilidad_pytorch")
    _save(published_figure(published), out, "fig_n2_retorno_pasos_datos_publicados")
    return summary
