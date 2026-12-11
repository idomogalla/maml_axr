"""Tables and figures of the locomotion experiments from the runs in results/06_locomocion/.

- R1: Table 5 (half-cheetah forward/backward, MAML) against L1-CD-MAML (own reward and returns_other in
  the L2 scale) and L2-CD-MAML, per seed.
- R2: every configuration against the data the authors published (icml/icml_<task>_results_*.pkl, read
  with pickletools, never pickle.load).
- R3: random in the velocity tasks against the Fig. 5 caption (< -200 cheetah, < -25 ant).
- R4: the claims of Sec. 5.3, as numbers (no verdicts).
- P1/P3: every evaluated variant (cross protocols, best/last, it500, best500, α of random in CD).
- Fig. 5 with the design of icml/make_*_plots.py (1 x 4 panels + the two robots stacked on the right).
Nothing is read from the paper's image.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from maml.locomotion_env import TASKS  # noqa: E402
from maml.nav2d_report import STYLE, bootstrap_band, ci95, read_published, write_csv  # noqa: E402

TABLE5 = {"MAML": [-50.69, 293.19, 313.48, 315.65], "context vector": [-40.49, -44.08, -38.27, -42.50]}
CAPTION_RANDOM = {"CV": -200.0, "AV": -25.0}  # Fig. 5 caption: "< -200 for cheetah and < -25 for ant"
PREFIX = {"CV": "cheetah", "CD": "cheetahdirec", "AV": "ant", "AD": "antdirec"}
FILES = {"MAML": "maml", "PRE": "pretrain", "RANDOM": "random", "ORACLE": "oracle"}
METHODS = ("MAML", "PRE", "RANDOM", "ORACLE")
TASK_ORDER = ("CV", "CD", "AV", "AD")
FIG_STEPS = 4  # make_*_plots.py: n_itr = 4
RANDOM_SHOWN = ("CD", "AD")  # caption: "We exclude the goal velocity, random baseline curves"


def published_all():
    return {task: {m: read_published(FILES[m], prefix=f"icml_{PREFIX[task]}_results_") for m in METHODS}
            for task in TASK_ORDER}


def load_runs(root):
    """{spec: [run]}; run = config, metrics, principal per-goal returns (steps, goals) and all variants."""
    runs = {}
    for folder in sorted(Path(root).glob("L[12]-*/seed*")):
        metrics_file = folder / "metrics.json"
        if not metrics_file.is_file() or not (folder / "returns.npz").is_file():
            continue
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        if "evaluation" not in metrics:
            continue
        config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
        arrays = dict(np.load(folder / "returns.npz"))
        principal = metrics["evaluation"]["principal"]
        variants = {k[len("returns_"):]: v for k, v in arrays.items()
                    if k.startswith("returns_") and not k.startswith("returns_other_")}
        run = {"spec": config["spec"], "family": config["family"], "task": config["task"],
               "method": config["spec"].rsplit("-", 1)[1], "seed": config["seed"], "config": config,
               "metrics": metrics, "principal": principal, "per_goal": arrays[f"returns_{principal}"],
               "per_goal_other": arrays[f"returns_other_{principal}"], "variants": variants,
               "variants_other": {k: arrays[f"returns_other_{k}"] for k in variants}}
        runs.setdefault(config["spec"], []).append(run)
    return runs


def _mean(rows):
    return rows.mean(1)


# --------------------------------------------------------------------------------------------- tables


def r1_rows(runs):
    rows = []
    for family in ("L1", "L2"):
        for run in runs.get(f"{family}-CD-MAML", []):
            versions = [(family, run["per_goal"]), ("L2" if family == "L1" else "L1", run["per_goal_other"])]
            for reward, per_goal in versions:
                mean, half = _mean(per_goal), ci95(per_goal)
                for step, paper in enumerate(TABLE5["MAML"]):
                    if step >= len(mean):
                        continue
                    rows.append({"spec": run["spec"], "semilla": run["seed"], "modelo": run["principal"],
                                 "recompensa": reward, "paso": step, "nuestro": mean[step], "ic95": half[step],
                                 "paper": paper, "cociente": mean[step] / paper,
                                 "paper_en_ic": bool(abs(paper - mean[step]) <= half[step])})
    return rows


def r2_rows(runs, published):
    rows = []
    for spec, rs in sorted(runs.items()):
        for run in rs:
            pub = published[run["task"]][run["method"]]
            for reward, per_goal in ((run["family"], run["per_goal"]),
                                     ("L2" if run["family"] == "L1" else "L1", run["per_goal_other"])):
                for step in range(min(len(per_goal), len(pub))):
                    rows.append({"spec": spec, "tarea": run["task"], "metodo": run["method"], "semilla": run["seed"],
                                 "recompensa": reward, "paso": step, "nuestro": per_goal[step].mean(),
                                 "ic95": ci95(per_goal)[step], "publicado": pub[step].mean(),
                                 "cociente": per_goal[step].mean() / pub[step].mean()})
    return rows


def r3_rows(runs, published):
    rows = []
    for task, limit in CAPTION_RANDOM.items():
        pub = published[task]["RANDOM"].mean(1)
        for family in ("L1", "L2"):
            for run in runs.get(f"{family}-{task}-RANDOM", []):
                for reward, per_goal in ((family, run["per_goal"]),
                                         ("L2" if family == "L1" else "L1", run["per_goal_other"])):
                    for step, value in enumerate(per_goal.mean(1)):
                        rows.append({"spec": run["spec"], "semilla": run["seed"], "recompensa": reward, "paso": step,
                                     "nuestro": value, "epigrafe": limit, "menor_que_epigrafe": bool(value < limit),
                                     "publicado": pub[step]})
    return rows


def r4_rows(runs):
    """Claims of Sec. 5.3 as numbers, per family, task and seed (each comparison is just reported)."""
    rows = []
    for family in ("L1", "L2"):
        for task in TASK_ORDER:
            maml = {r["seed"]: r["per_goal"].mean(1) for r in runs.get(f"{family}-{task}-MAML", [])}
            pre = {r["seed"]: r["per_goal"].mean(1) for r in runs.get(f"{family}-{task}-PRE", [])}
            rnd = {r["seed"]: r["per_goal"].mean(1) for r in runs.get(f"{family}-{task}-RANDOM", [])}
            for seed, m in maml.items():
                row = {"familia": family, "tarea": task, "semilla": seed,
                       "a_mejora_con_1_paso": float(m[1] - m[0]) if len(m) > 1 else None,
                       "b_mejora_pasos_2_3": [float(m[s] - m[s - 1]) for s in range(2, len(m))]}
                if seed in pre:
                    row["c_maml_menos_pre"] = (m - pre[seed]).tolist()
                if seed in rnd:
                    row["c_maml_menos_random"] = (m - rnd[seed]).tolist()
                if seed in pre and seed in rnd:
                    row["d_pasos_pre_peor_que_random"] = [int(s) for s in np.nonzero(pre[seed] < rnd[seed])[0]]
                rows.append(row)
    return rows


def variants_rows(runs):
    """P1 and P3: every evaluated variant (mean per step, own reward and the other one)."""
    rows = []
    for spec, rs in sorted(runs.items()):
        for run in rs:
            for name, per_goal in run["variants"].items():
                other = run["variants_other"][name]
                rows.append({"spec": spec, "semilla": run["seed"], "variante": name,
                             "principal": name == run["principal"],
                             "media_por_paso": per_goal.mean(1).tolist(), "ic95": ci95(per_goal).tolist(),
                             "media_otra_recompensa": other.mean(1).tolist()})
    return rows


def write_table5(out, runs, published):
    """tab_l: Table 5 layout (steps 0-3): paper, published data and our L1/L2 CD-MAML per seed."""
    rows = [("Paper, Tabla 5 (MAML)", TABLE5["MAML"], None),
            ("Paper, Tabla 5 (context vector, no replicada)", TABLE5["context vector"], None),
            ("Datos publicados (icml_cheetahdirec_results_maml.pkl)", published["CD"]["MAML"].mean(1).tolist(), None)]
    for family in ("L1", "L2"):
        family_runs = runs.get(f"{family}-CD-MAML", [])
        for run in family_runs:
            ckpt_desc = (f"mejor modelo, it. {run['metrics'].get('best_iteration')}"
                         if run["principal"] == "best" else f"checkpoint autores {run['principal']}")
            rows.append((f"{run['spec']} s{run['seed']} ({ckpt_desc}; recompensa {family})",
                         run["per_goal"].mean(1).tolist(), ci95(run["per_goal"]).tolist()))
            other = "L2" if family == "L1" else "L1"
            rows.append((f"{run['spec']} s{run['seed']} ({ckpt_desc}; mismas tray., recompensa {other})",
                         run["per_goal_other"].mean(1).tolist(), ci95(run["per_goal_other"]).tolist()))
        if len(family_runs) >= 2:  # media entre semillas además de cada semilla
            other = "L2" if family == "L1" else "L1"
            for label, key in ((f"{family}-CD-MAML media ({len(family_runs)} semillas, recompensa {family})", "per_goal"),
                               (f"{family}-CD-MAML media ({len(family_runs)} semillas, recompensa {other})", "per_goal_other")):
                seed_means = np.stack([r[key].mean(1) for r in family_runs], 1)  # (steps, seeds)
                rows.append((label, seed_means.mean(1).tolist(), ci95(seed_means).tolist()))
    with open(out / "tab_l.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["fila"] + [f"paso {s}" for s in range(FIG_STEPS)])
        for name, values, ic in rows:
            writer.writerow([name] + [f"{v:.2f}" + (f" ± {ic[i]:.2f}" if ic else "") for i, v in enumerate(values)])
    lines = [r"\begin{tabular}{l" + "r" * FIG_STEPS + "}", r"\toprule",
             " & ".join(["Fila"] + [f"Paso {s}" for s in range(FIG_STEPS)]) + r" \\", r"\midrule"]
    for name, values, ic in rows:
        cells = [f"${v:.2f}" + (f" \\pm {ic[i]:.2f}$" if ic else "$") for i, v in enumerate(values)]
        lines.append(" & ".join([name.replace("_", r"\_")] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_l.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


# -------------------------------------------------------------------------------------------- figures


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)


def render_robot(task, width=480, height=360):
    """One frame of the robot in its initial state (init_qpos, no noise; not a chosen 'nice' frame).

    Uses mujoco.Renderer (in Colab, MUJOCO_GL=egl). Returns None if there is no OpenGL.
    """
    try:
        import mujoco

        from maml.locomotion_env import Physics, load_model

        model = load_model(task)
        physics = Physics(model)
        data = mujoco.MjData(model)
        data.qpos[:] = physics.init_qpos
        mujoco.mj_forward(model, data)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = data.subtree_com[physics.torso]
        robot = TASKS[task].robot
        camera.distance, camera.azimuth, camera.elevation = (3.0, 90.0, -15.0) if robot == "cheetah" else (4.0, 135.0, -25.0)
        with mujoco.Renderer(model, height, width) as renderer:
            renderer.update_scene(data, camera)
            return renderer.render()
    except Exception as error:  # no OpenGL context: the figure is drawn without the pictures
        print(f"Sin imagen del robot ({task}): {error}", flush=True)
        return None


def _curve(ax, rows, method):
    color, style, marker, label = STYLE[method]
    steps = np.arange(rows.shape[1])
    low, high = bootstrap_band(rows)
    ax.fill_between(steps, low, high, color=color, alpha=0.2, lw=0)
    ax.plot(steps, rows.mean(0), linestyle=style, marker=marker, color=color, label=label, lw=2, markersize=8)


def figure5(curves, note=None, robots=None):
    """curves = {task: {method: rows (goals, steps)}}. 1 x 4 panels + two robot images stacked."""
    fig = plt.figure(figsize=(24, 4.8))
    grid = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.75], wspace=0.28, hspace=0.05)
    axes = [fig.add_subplot(grid[:, i]) for i in range(4)]
    for i, (ax, task) in enumerate(zip(axes, TASK_ORDER)):
        for method in METHODS:
            rows = curves.get(task, {}).get(method)
            if rows is None or (method == "RANDOM" and task not in RANDOM_SHOWN):
                continue
            if method == "ORACLE":
                rows = np.tile(rows[:, :1], (1, FIG_STEPS))  # make_*_plots.py: np.tile(oracle[:, 0:1], [1, n_itr])
            _curve(ax, rows[:, :FIG_STEPS], method)
        ax.set_title(TASKS[task].title, fontsize=15)
        ax.set_xlabel("number of gradient steps", fontsize=13)
        ax.set_xticks(np.arange(FIG_STEPS))
        if i == 0:
            ax.set_ylabel("average return", fontsize=13)
        if i == 3:
            ax.legend(fontsize=10)
    robots = robots or {}
    for row, task in enumerate(("CD", "AD")):
        ax = fig.add_subplot(grid[row, 4])
        image = robots.get(TASKS[task].robot)
        if image is not None:
            ax.imshow(image)
        else:
            ax.text(0.5, 0.5, TASKS[task].robot, ha="center", va="center")
        ax.axis("off")
    if note:
        fig.text(0.01, -0.04, note, fontsize=9, color="#555555")
    return fig


def _curves(runs, family, seed):
    out = {}
    for task in TASK_ORDER:
        for method in METHODS:
            chosen = [r for r in runs.get(f"{family}-{task}-{method}", []) if seed is None or r["seed"] == seed]
            if chosen:
                out.setdefault(task, {})[method] = np.mean([r["per_goal"] for r in chosen], 0).T
    return out


def meta_training_figure(runs):
    """Average return during training: MAML before/after adapting, PRE and ORACLE (no adaptation)."""
    fam_desc = {"L1": "L1 (texto del paper — evalúa mejor modelo)",
                "L2": "L2 (código oficial — evalúa checkpoint de los autores)"}
    fig, axes = plt.subplots(2, 4, figsize=(22, 8.4), squeeze=False)
    for i, family in enumerate(("L1", "L2")):
        for j, task in enumerate(TASK_ORDER):
            ax = axes[i][j]
            for method in ("MAML", "PRE", "ORACLE"):
                color = STYLE[method][0]
                for run in runs.get(f"{family}-{task}-{method}", []):
                    history = run["metrics"].get("history", [])
                    its = [r["iteration"] for r in history]
                    seed_label = f" s{run['seed']}"
                    ax.plot(its, [r["pre_return"] for r in history], color=color, alpha=0.45, lw=1,
                            label=f"{method} antes{seed_label}" if method == "MAML" else f"{method}{seed_label}")
                    if method == "MAML":
                        ax.plot(its, [r["post_return"] for r in history], color=color, lw=1.4,
                                label=f"MAML después{seed_label}")
                        # Vertical dashed line showing which MAML iteration was evaluated
                        p = run["principal"]
                        eval_it = (run["metrics"].get("best_iteration") if p == "best"
                                   else (int(p.split("_")[1]) if p.startswith("itr_") else (its[-1] if its else None)))
                        if eval_it is not None:
                            ax.axvline(eval_it, color=color, ls="--", lw=1.0, alpha=0.75,
                                       label=f"MAML eval ({p}: it.{eval_it})")
            ax.set_title(f"{fam_desc[family]}\n{TASKS[task].title}", fontsize=10.5)
            ax.set_xlabel("iteración")
            ax.legend(fontsize=7)
        axes[i][0].set_ylabel("retorno promedio (entrenamiento)")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------- main


def write_report(root, out, seed=0):
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root)
    published = published_all()
    r1, r2, r3, r4 = r1_rows(runs), r2_rows(runs, published), r3_rows(runs, published), r4_rows(runs)
    write_csv(out / "l_vs_tabla5.csv", r1)
    write_csv(out / "l_vs_datos_publicados.csv", r2)
    write_csv(out / "l_random_epigrafe.csv", r3)
    table = write_table5(out, runs, published)
    summary = {
        "tabla5": TABLE5,
        "datos_publicados_medias": {t: {m: v.mean(1).tolist() for m, v in d.items()} for t, d in published.items()},
        "r1": r1, "r3": r3, "r4": r4, "variantes": variants_rows(runs),
        "corridas": {spec: [{"semilla": r["seed"], "modelo_evaluado": r["principal"],
                             "media_por_paso": r["per_goal"].mean(1).tolist(), "ic95": ci95(r["per_goal"]).tolist(),
                             "media_por_paso_otra_recompensa": r["per_goal_other"].mean(1).tolist(),
                             "mejor_iteracion": r["metrics"].get("best_iteration"),
                             "rendimiento": r["metrics"].get("performance"),
                             "rechazos_trpo": r["metrics"].get("trpo_rejections"),
                             "metas_fijas": r["metrics"].get("fixed_goals")}
                            for r in rs] for spec, rs in runs.items()},
        "tabla": [{"fila": n, "valores": v, "ic95": ic} for n, v, ic in table],
    }
    (out / "l_resumen.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float),
                                        encoding="utf-8")
    robots = {}
    for task in ("CD", "AD"):
        image = render_robot(task)
        if image is not None:
            robots[TASKS[task].robot] = image
            plt.imsave(out / f"robot_{TASKS[task].robot}.png", image)
    fam_notes = {
        "L1": (f"Familia L1 (texto del paper), semilla {seed}: recompensa pura de velocidad, Pretrained entrenado "
               "en todas las tareas y mejor checkpoint de entrenamiento en cada método. Banda: IC 68% bootstrap "
               "(40 metas). Curva random omitida en velocidad, como en la Fig. 5."),
        "L2": (f"Familia L2 (código oficial), semilla {seed}: recompensa con costo de control/contacto, Pretrained "
               "con metas fijas (1 cheetah, 8 ant) y checkpoints elegidos por los autores (MAML: itr_475 / itr_100 "
               "/ itr_375 / itr_575). Banda: IC 68% bootstrap (40 metas). Curva random omitida en velocidad."),
    }
    for family in ("L1", "L2"):
        curves = _curves(runs, family, seed)
        if curves:
            _save(figure5(curves, fam_notes[family], robots), out, f"fig_{family.lower()}_retorno_pasos_pytorch")
    pub_curves = {t: {m: published[t][m].T for m in METHODS} for t in TASK_ORDER}
    _save(figure5(pub_curves, "Datos publicados por los autores (icml/icml_*_results_*.pkl).", robots), out,
          "fig_l_retorno_pasos_datos_publicados")
    if runs:
        _save(meta_training_figure(runs), out, "fig_l_meta_entrenamiento_pytorch")
    return summary
