"""Physics of the translation, on the CPU of the development PC.

    uv run python scripts/fisica_locomocion.py [--episodios 20] [--workers 3]

For each robot (half-cheetah and ant) and a fixed set of random action sequences (H = 200):
1. translation (LocomotionEnv, one robot) against the batched simulator (MjBatch, several processes):
   largest difference of observations and velocities (expected: exactly 0, test F3 at full length);
2. chaos: the same episode with the initial state moved by 1e-12 in qpos[2]; how fast the two
   trajectories separate (qpos distance per step) and how much the L2 return changes. It tells how much a
   rounding difference (for instance, another MuJoCo version) can change one episode.
Output: results/06_locomocion/P4-FISICA/fisica.json and figures/06_locomocion/fig_l_p4_fisica_pytorch.pdf.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from maml.common import log_to_file  # noqa: E402
from maml.locomotion_env import HORIZON, LocomotionEnv, Physics, load_model, rewards  # noqa: E402
from maml.mjbatch import MjBatch, padded_key  # noqa: E402

TASKS = {"cheetah": "CD", "ant": "AD"}


def episode(physics, task, actions, start_key, perturb=0.0):
    data = mujoco.MjData(physics.model)
    physics.reset_state(data, np.random.default_rng(start_key))
    if perturb:
        data.qpos[2] += perturb  # torso angle (cheetah) or height (ant); x itself does not change the dynamics
        physics.forward(data)
    qpos, total = [], 0.0
    for a in actions:
        scaled = physics.scale_action(a)
        physics.physics_step(data, scaled)
        obs = physics.observe_base(data)
        total += float(rewards(task, "L2", physics.body_comvel(data)[0], scaled, obs, 2.0))
        qpos.append(data.qpos.copy())
    return np.array(qpos), total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodios", type=int, default=20)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = Path("results") / "06_locomocion" / "P4-FISICA"
    figures = Path("figures") / "06_locomocion"
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    summary = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    with log_to_file(out / "fisica.log"):
        for ax, (robot, task) in zip(axes, TASKS.items()):
            model = load_model(task)
            physics = Physics(model)
            rng = np.random.default_rng(2017)
            actions = rng.normal(size=(args.episodios, HORIZON, model.nu))
            # 1. translation vs batch
            n = args.episodios
            with MjBatch(task, n, workers=args.workers, model=model) as batch:
                batch.reset(range(n), [[4, e] for e in range(n)])
                batch_obs, batch_vel = [batch.obs.copy()], []
                for t in range(HORIZON):
                    batch.step(range(n), np.stack([batch.physics.scale_action(a) for a in actions[:, t]]))
                    batch_obs.append(batch.obs.copy())
                    batch_vel.append(batch.vel.copy())
            max_obs = max_vel = 0.0
            for e in range(n):
                env = LocomotionEnv(task, model=model, goal=2.0)
                obs, _ = env.reset(options={"rng": np.random.default_rng(padded_key([4, e]))})
                max_obs = max(max_obs, float(np.abs(obs - batch_obs[0][e]).max()))
                for t in range(HORIZON):
                    obs, _, done, _, info = env.step(actions[e, t])
                    max_obs = max(max_obs, float(np.abs(obs - batch_obs[t + 1][e]).max()))
                    max_vel = max(max_vel, abs(info["velocity"] - batch_vel[t][e]))
            # 2. chaos
            distances, return_changes = [], []
            for e in range(n):
                q0, r0 = episode(physics, task, actions[e], padded_key([4, e]))
                q1, r1 = episode(physics, task, actions[e], padded_key([4, e]), perturb=1e-12)
                d = np.linalg.norm(q0 - q1, axis=1)
                distances.append(d)
                return_changes.append(abs(r1 - r0))
                ax.semilogy(np.maximum(d, 1e-18), color="#888888", lw=0.6)
            distances = np.array(distances)
            ax.semilogy(np.exp(np.log(np.maximum(distances, 1e-18)).mean(0)), color="k", lw=2, label="media geométrica")
            ax.set_title(f"{robot}: separación de qpos (perturbación inicial 1e-12)")
            ax.set_xlabel("paso")
            ax.legend()
            summary[robot] = {
                "traduccion_vs_lote_max_dif_obs": max_obs, "traduccion_vs_lote_max_dif_velocidad": max_vel,
                "workers": args.workers, "episodios": n,
                "separacion_qpos_paso": {str(t): float(np.median(distances[:, t])) for t in (0, 9, 49, 99, 199)},
                "cambio_retorno_L2": {"mediana": float(np.median(return_changes)), "max": float(np.max(return_changes))},
            }
            print(robot, json.dumps(summary[robot], ensure_ascii=False), flush=True)
    axes[0].set_ylabel("‖qpos − qpos perturbado‖")
    fig.tight_layout()
    fig.savefig(figures / "fig_l_p4_fisica_pytorch.pdf", bbox_inches="tight")
    fig.savefig(figures / "fig_l_p4_fisica_pytorch.png", bbox_inches="tight", dpi=150)
    (out / "fisica.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
