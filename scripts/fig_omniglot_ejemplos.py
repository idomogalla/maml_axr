"""What a test task looks like and what the model predicts before and after adapting.

For O1-5w1s (test tasks 0, 1, 2) and O1-20w1s (test task 0): the first test tasks of the fixed test set, never
chosen by looking at the result. Support row (one letter per character, images as the network sees
them: inverted and rotated) and query images with the predicted letter before adapting, after 1 step and at
the step of Table 1. "Before adapting" is measured here on the query set; the official step 0 is on the
support set (main.py:193).

Check: the query accuracy at steps 1-10 of all 600 test tasks, recomputed here with the same function that
draws the figure, against errors.npz (computed on the Colab GPU).

    uv run python scripts/fig_omniglot_ejemplos.py [--smoke] [--data data/omniglot28.npz]

Output (figures/04_omniglot/, smoke: figures/smoke/04_omniglot/): fig_o1_ejemplos_pytorch.{pdf,png}
(O1-5w1s), fig_o1_ejemplos_20w1s_pytorch.{pdf,png} and ejemplos_omniglot.log.
"""

import argparse
import string
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from maml.common import log_to_file  # noqa: E402
from maml.meta import inner_update  # noqa: E402
from maml.omniglot import (forward, is_adapted, load_images, rotated_dataset, split_characters,  # noqa: E402
                           task_loss, test_batch)

EXPERIMENT = "04_omniglot"
FIGURES = (("O1-5w1s", (0, 1, 2), "fig_o1_ejemplos_pytorch"),
           ("O1-20w1s", (0,), "fig_o1_ejemplos_20w1s_pytorch"))
LETTERS = string.ascii_uppercase
OK, WRONG = "#15803d", "#b91c1c"


def load_run(root, spec):
    path = root / spec / "seed0"
    config = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
    state = torch.load(path / "model.pt", map_location="cpu", weights_only=True)["last"]
    with np.load(path / "errors.npz") as stored:
        accuracy = stored["accuracy"]
    return config, {n: p.float() for n, p in state.items()}, accuracy


def predictions(params, config, task):
    """Predicted labels on the query set at steps 0..steps, adapting on the support set as evaluate() does."""
    model_type, k = config["model"]["type"], config["task"]["k_shot"]
    steps, alpha = config["evaluation"]["steps"], config["evaluation"]["alpha"]
    xs, ys, xq, _ = task
    adapted = {n: p.clone().requires_grad_() for n, p in params.items() if is_adapted(n)}
    shared = {n: p for n, p in params.items() if not is_adapted(n)}
    out = []
    for step in range(steps + 1):
        if step:
            loss = task_loss(forward({**adapted, **shared}, xs, model_type), ys, k)
            adapted = inner_update(adapted, loss, alpha, first_order=True)
            adapted = {n: p.detach().requires_grad_() for n, p in adapted.items()}
        with torch.no_grad():
            out.append(forward({**adapted, **shared}, xq, model_type).argmax(-1).numpy())
    return np.stack(out)  # (steps + 1, N·K)


def check_all(params, config, dataset, pool, stored, spec):
    """Every test task through predictions(): accuracy at steps 1..10 against errors.npz."""
    mine = []
    for index in range(len(stored)):
        xs, ys, xq, yq = (a[0] for a in test_batch(dataset, pool, config, index, 1))
        mine.append((predictions(params, config, (xs, ys, xq, yq))[1:] == yq.numpy()).mean(1))
    mine = np.stack(mine)
    per_query = len(yq)
    changed = np.rint(np.abs(mine - stored[:, 1:]) * per_query)  # accuracies are counts / per_query
    print(f"{spec}, las {len(stored)} tareas de test: tareas con alguna predicción distinta {int((changed.max(1) > 0).sum())}, "
          f"diferencia neta de aciertos sumada {int(changed.sum())} de {changed.size * per_query} predicciones; "
          f"precisión media por paso (acá / errors.npz): "
          + " ".join(f"{100 * a:.2f}/{100 * b:.2f}" for a, b in zip(mine.mean(0), stored[:, 1:].mean(0))))


def draw(config, tasks, out, name):
    n, k, paper_step = config["task"]["n_way"], config["task"]["k_shot"], config["evaluation"]["paper_step"]
    shown = (0, 1, paper_step)
    cols = n * k
    rows = 2 * len(tasks)
    size = 1.0 if n <= 5 else 0.62
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols + 1.6, (size + 0.75) * rows), squeeze=False)
    for t, (index, (xs, ys, xq, yq), pred) in enumerate(tasks):
        for j in range(cols):
            ax = axes[2 * t][j]
            ax.imshow(xs[j, 0].numpy(), cmap="Greys", vmin=0, vmax=1)
            ax.set_title(LETTERS[int(ys[j])], fontsize=10 if n <= 5 else 7, fontweight="bold", pad=2)
            ax = axes[2 * t + 1][j]
            ax.imshow(xq[j, 0].numpy(), cmap="Greys", vmin=0, vmax=1)
            truth = int(yq[j])
            for line, step in enumerate(shown):
                guess = int(pred[step, j])
                ax.text(0.5, -0.08 - 0.2 * line, f"{step}: {LETTERS[guess]}", transform=ax.transAxes, ha="center",
                        va="top", fontsize=8 if n <= 5 else 5.5, color=OK if guess == truth else WRONG)
        acc = [(pred[s] == yq.numpy()).mean() * 100 for s in shown]
        axes[2 * t][0].set_ylabel(f"tarea {index}\nsoporte", fontsize=8 if n <= 5 else 6)
        axes[2 * t + 1][0].set_ylabel("consulta", fontsize=8 if n <= 5 else 6)
        axes[2 * t + 1][cols - 1].text(1.15, 0.5, "\n".join(f"paso {s}: {a:.0f}%" for s, a in zip(shown, acc)),
                                       transform=axes[2 * t + 1][cols - 1].transAxes, va="center", fontsize=7)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{config['spec']}: {n} caracteres nuevos, {k} dibujo(s) de cada uno para adaptar", fontsize=11)
    fig.text(0.5, 0.003, f"Arriba: soporte (con su letra). Abajo: consulta, con la letra predicha en el paso de gradiente "
             f"0 (sin adaptar), 1 y {paper_step} (el de la Tabla 1); verde = acierto, rojo = error. Tareas de test "
             f"{', '.join(str(t[0]) for t in tasks)} del conjunto fijo (no elegidas). El paso 0 se mide acá en la "
             "consulta; en la Tabla 1, en el soporte.", ha="center", va="bottom", fontsize=6.5, color="#555555",
             wrap=True)
    fig.tight_layout(rect=(0, 0.03, 0.97, 0.97), h_pad=2.6 if n <= 5 else 2.0)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data/omniglot28.npz"))
    args = parser.parse_args()
    root = Path("results") / ("smoke" if args.smoke else "") / EXPERIMENT
    out = Path("figures") / ("smoke" if args.smoke else "") / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    pixels, characters = load_images(args.data)
    dataset = rotated_dataset(pixels, torch.device("cpu"))
    with log_to_file(out / "ejemplos_omniglot.log", append=True):
        for spec, indices, name in FIGURES:
            if not (root / spec / "seed0" / "model.pt").is_file():
                print(f"{spec}: sin model.pt en {root}, se saltea.")
                continue
            config, params, stored = load_run(root, spec)
            pool = split_characters(characters, config["split"])["test"]
            tasks = []
            for index in indices:
                xs, ys, xq, yq = (a[0] for a in test_batch(dataset, pool, config, index, 1))
                pred = predictions(params, config, (xs, ys, xq, yq))
                mine = (pred[1:] == yq.numpy()).mean(1)
                theirs = stored[index, 1:]
                changed = int(np.rint(np.abs(mine - theirs) * len(yq)).max())
                print(f"{spec} tarea {index}: precisión en la consulta, pasos 1-{len(mine)}: "
                      + " ".join(f"{100 * a:.0f}" for a in mine)
                      + f" | errors.npz: " + " ".join(f"{100 * a:.0f}" for a in theirs)
                      + f" | diferencia máxima {np.abs(mine - theirs).max():.3f} (~{changed} predicción(es))")
                tasks.append((index, (xs, ys, xq, yq), pred))
            check_all(params, config, dataset, pool, stored, spec)
            draw(config, tasks, out, name)
            print(f"  {out / name}.pdf")


if __name__ == "__main__":
    main()
