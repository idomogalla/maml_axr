"""Generate 2D navigation policy animations (.mp4 and .gif) emulating sites.google.com/view/maml.

    uv run python scripts/make_nav2d_videos.py [--seed 0] [--smoke]

Uses the exact evaluation trajectory 0 of goal 6 (Fig. 4 bottom) stored in returns.npz of the already
trained runs (no retraining, no cherry-picking). Outputs to presentacion/videos/ (smoke:
results/smoke/videos/):
  1. nav2d_maml_vs_baselines.{mp4,gif}: MAML (E9-N2-100IT), Pretrained (N2-PRE), Random (N2-RANDOM)
     and Oracle (N2-ORACLE) side by side across gradient steps 0 -> 1 -> 2 -> 3.
  2. nav2d_500it_vs_100it.{mp4,gif}: N2-MAML (500 it., collapsed std) vs E9-N2-100IT (100 it.) on the
     same seed and goal, illustrating the E9 finding visually.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from maml.nav2d_report import GOAL_FIG4  # noqa: E402

PHASE_LABELS = [
    "Paso 0 — sin adaptar (política inicial)",
    "Paso 1 — tras 1 actualización de gradiente",
    "Paso 2 — tras 2 actualizaciones de gradiente",
    "Paso 3 — tras 3 actualizaciones de gradiente",
]


def load_panel(folder, title, color, oracle=False):
    cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    label = "random" if cfg["method"] == "random" else cfg["training"]["evaluated_model"]
    arrays = np.load(folder / "returns.npz")
    paths = arrays[f"figure_path_{label}"]          # (steps, H, 2)
    lengths = arrays[f"figure_path_length_{label}"]  # (steps,)
    goal = arrays["goals"][6] if len(arrays["goals"]) > 6 else np.array(GOAL_FIG4)
    goal_returns = arrays[f"returns_{label}"][:, 6, 0]  # trajectory 0 return per step
    std_txt = ""
    ckpt_path = folder / "model.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        params = ckpt.get(label)
        if params is not None and "log_std" in params:
            std = float(params["log_std"].exp().mean())
            std_txt = f" (std≈{std:.2f})"
    return {
        "title": title + std_txt,
        "color": color,
        "paths": paths,
        "lengths": lengths,
        "goal": goal,
        "returns": goal_returns,
        "oracle": oracle,
    }


def _cumulative_dist(points, goal):
    if len(points) == 0:
        return np.zeros(0)
    dists = np.linalg.norm(points - goal[None, :], axis=-1)
    return -np.cumsum(dists)


def render_video(panels, out_stem, xlim, ylim, steps_shown, stride=2, hold=14, fps=20, preview_path=None):
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.9 * n, 4.3), dpi=130)
    if n == 1:
        axes = [axes]
    fig.subplots_adjust(top=0.80, bottom=0.12, left=0.06, right=0.98, wspace=0.22)
    suptitle = fig.suptitle("", fontsize=13, fontweight="bold", y=0.96)

    artists = []
    for ax, panel in zip(axes, panels):
        goal = panel["goal"]
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25, lw=0.6)
        ax.plot(0.0, 0.0, "o", color="#888888", markersize=5, zorder=2)
        ax.plot(goal[0], goal[1], "r*", markersize=15, markeredgewidth=0, zorder=5)
        ax.set_title(panel["title"], fontsize=10.5, pad=6)
        ax.tick_params(labelsize=8)
        trail, = ax.plot([], [], color=panel["color"], lw=1.8, alpha=0.85, zorder=3)
        head, = ax.plot([], [], "o", color=panel["color"], markersize=7, markeredgecolor="white",
                        markeredgewidth=0.8, zorder=6)
        badge = ax.text(0.03, 0.04, "", transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left",
                        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.9))
        artists.append((trail, head, badge))

    # Build timeline: list of (phase_idx, sim_t)
    timeline = []
    for phase in steps_shown:
        max_len = max(int(p["lengths"][0 if p["oracle"] else phase]) for p in panels)
        ts = list(range(1, max_len + 1, stride))
        if not ts or ts[-1] != max_len:
            ts.append(max_len)
        for t in ts:
            timeline.append((phase, t))
        for _ in range(hold):
            timeline.append((phase, max_len))

    def update(frame_idx):
        phase, sim_t = timeline[frame_idx]
        suptitle.set_text(PHASE_LABELS[phase])
        changed = [suptitle]
        for panel, (trail, head, badge) in zip(panels, artists):
            idx = 0 if panel["oracle"] else phase
            length = int(panel["lengths"][idx])
            t = min(sim_t, length)
            pts = panel["paths"][idx][:t]
            reached = length < 100 and t >= length
            if reached:
                pts_draw = np.vstack([pts, panel["goal"][None, :]])
            else:
                pts_draw = pts
            trail.set_data(pts_draw[:, 0], pts_draw[:, 1])
            head.set_data([pts_draw[-1, 0]], [pts_draw[-1, 1]])
            if t >= length:
                ret = float(panel["returns"][idx])
            else:
                ret = float(_cumulative_dist(pts[1:], panel["goal"])[-1]) if len(pts) > 1 else 0.0
            status = f"Meta en t={length}" if reached else f"t={t}/100"
            badge.set_text(f"{status} | ret={ret:.1f}")
            badge.get_bbox_patch().set_edgecolor("#16a34a" if reached else "#cccccc")
            changed.extend((trail, head, badge))
        return changed

    anim = animation.FuncAnimation(fig, update, frames=len(timeline), interval=1000 / fps, blit=False)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_stem.with_suffix(".mp4")), writer=animation.FFMpegWriter(fps=fps, bitrate=1800))
    anim.save(str(out_stem.with_suffix(".gif")), writer=animation.PillowWriter(fps=fps))
    if preview_path is not None:
        update(len(timeline) - 1)
        fig.savefig(preview_path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--preview", action="store_true", help="guardar un PNG del último cuadro en results/smoke/")
    args = parser.parse_args()

    out_dir = Path("results/smoke/videos") if args.smoke else Path("presentacion/videos")
    steps = [0, 3] if args.smoke else [0, 1, 2, 3]
    stride = 10 if args.smoke else 2
    hold = 3 if args.smoke else 16
    fps = 12 if args.smoke else 20

    r_n2 = Path("results/02_nav2d")
    r_e9 = Path("results/03_experimentos/E9")
    s = f"seed{args.seed}"

    panels_main = [
        load_panel(r_e9 / "E9-N2-100IT" / s, "MAML (100 it.)", "#15803d"),
        load_panel(r_n2 / "N2-PRE" / s, "Pretrained", "#1d4ed8"),
        load_panel(r_n2 / "N2-RANDOM" / s, "Random", "#111111"),
        load_panel(r_n2 / "N2-ORACLE" / s, "Oracle", "#dc2626", oracle=True),
    ]
    preview1 = Path("results/smoke/videos/preview_maml_vs_baselines.png") if args.preview else None
    if preview1:
        preview1.parent.mkdir(parents=True, exist_ok=True)
    render_video(panels_main, out_dir / "nav2d_maml_vs_baselines", [-0.55, 0.35], [-0.25, 0.65],
                 steps, stride=stride, hold=hold, fps=fps, preview_path=preview1)
    print(out_dir / "nav2d_maml_vs_baselines.{mp4,gif}")

    panels_cmp = [
        load_panel(r_n2 / "N2-MAML" / s, "N2-MAML (500 it.)", "#dc2626"),
        load_panel(r_e9 / "E9-N2-100IT" / s, "E9-N2-100IT (100 it.)", "#15803d"),
    ]
    preview2 = Path("results/smoke/videos/preview_500it_vs_100it.png") if args.preview else None
    render_video(panels_cmp, out_dir / "nav2d_500it_vs_100it", [-0.5, 0.3], [-0.2, 0.6],
                 steps, stride=stride, hold=hold, fps=fps, preview_path=preview2)
    print(out_dir / "nav2d_500it_vs_100it.{mp4,gif}")


if __name__ == "__main__":
    main()
