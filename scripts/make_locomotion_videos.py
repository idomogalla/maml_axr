"""Generate MuJoCo locomotion animations from already trained models in results/06_locomocion/.

    uv run python scripts/make_locomotion_videos.py [--modo todos|replica|ejemplos] [--tareas CV CD AV AD] [--seed 0] [--smoke]

No retraining is needed: loads model.pt from results/06_locomocion/, runs the exact VPG test adaptation
(src/maml/loco_eval.py) on the official video goals in CPU, simulates episodes with LocomotionEnv and
renders frames with mujoco.Renderer + tracking camera on the torso (+x moves right, -x moves left).

Outputs are explicitly separated by methodological level:
  - Level 1 — Replica of the authors (presentacion/videos/replica_autores/<CV|CD|AV|AD>/):
      Replicates test_maml_{cheetah,cheetah_direc,ant,ant_direc}.py (make_video = True) + scripts/sim_policy.py
      using our L2 models (code reward & checkpoints):
        * Official goals: [0.0, 2.0] (CV, CD) and [0.0, 3.0] (AV, AD)
        * Methods: maml, pretrain, random (prestep + step_0, step_1, step_2) and oracle (prestep)
        * Episode lengths: 500 steps (cheetah), 300 steps (ant), speedup = 4 (80 sim steps/s)
        * Clean simulator video (.mp4), 4 x 2 x 13 = 104 individual clips
  - Level 3 — Own presentation examples (presentacion/videos/ejemplos/):
      Composite side-by-side videos (.mp4 and .gif) with HUD (gradient step, velocity v_x, goal, return):
        1. loco_{CD,AD,CV,AV}_maml_vs_baselines: 4 panels (MAML, Pretrained, Random, Oracle), steps 0 -> 3
        2. loco_{CD,AD}_maml_adelante_vs_atras: same initial MAML policy adapting to d = -1 vs d = +1
        3. loco_CD_pre_L1_vs_L2: experiment Delta6 (all-task L1-PRE vs single-fixed-goal L2-PRE on d = -1)
        4. loco_CD_maml_itr100_vs_best: experiment P3/Delta5 (L2-CD-MAML itr_100 vs best it. 384 on d = +1)
  - Manifest: presentacion/videos/locomocion_videos.json with every generated file and episode metrics.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import matplotlib.font_manager as fm
import mujoco
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

from maml import policy as pol
from maml.common import save_json
from maml.loco_eval import random_policies
from maml.loco_sampler import Sampler, to_data
from maml.locomotion_env import LocomotionEnv, TASKS, direction, load_model
from maml.maml_loco import PHASE_EVAL, sampling_kwargs, slots_needed
from maml.maml_rl import adapt

# Official video settings from Repositorio Paper/maml_rl-master/maml_examples/test_maml_*.py (make_video = True)
OFFICIAL_GOALS = {"CV": [0.0, 2.0], "CD": [0.0, 2.0], "AV": [0.0, 3.0], "AD": [0.0, 3.0]}
OFFICIAL_LENGTH = {"CV": 500, "CD": 500, "AV": 300, "AD": 300}
OFFICIAL_SPEEDUP = 4  # rllab/sampler/utils.py:43 -> fps = 20 * speedup = 80 sim steps/s
METHOD_FILE_NAME = {"MAML": "maml", "PRE": "pretrain", "RANDOM": "random", "ORACLE": "oracle"}
TASK_INDEX = {"CV": 0, "CD": 1, "AV": 2, "AD": 3}

PHASE_TITLES = [
    "Paso 0 — sin adaptar (política inicial)",
    "Paso 1 — tras 1 paso de gradiente",
    "Paso 2 — tras 2 pasos de gradiente",
    "Paso 3 — tras 3 pasos de gradiente",
]
COLORS_RGB = {
    "MAML": (21, 128, 61),
    "PRE": (29, 78, 216),
    "RANDOM": (30, 30, 30),
    "ORACLE": (220, 38, 38),
    "ALT": (180, 83, 9),
}


TASK_TITLE_ES = {
    "CV": "Guepardo 2D — velocidad objetivo",
    "CD": "Guepardo 2D — adelante / atrás",
    "AV": "Hormiga 3D — velocidad objetivo",
    "AD": "Hormiga 3D — adelante / atrás",
}


def _ckpt_subtitle(spec, variant, config, metrics=None):
    """Plain-Spanish explanation of which checkpoint is being shown (no opaque codes)."""
    method = config["method"]
    if method == "random":
        return "Pesos al azar (se adapta desde 0)"
    total_it = (config.get("training") or {}).get("iterations")
    extra = ""
    if config["family"] == "L2" and method == "pre":
        extra = " · 1 meta fija" if TASKS[config["task"]].robot == "cheetah" else " · 8 metas fijas"
    elif config["family"] == "L1" and method == "pre":
        extra = " · todas las tareas"
    if variant == "best":
        best_it = (metrics or {}).get("best_iteration")
        it_txt = f"it. {best_it}" if best_it is not None else "mejor it."
        return f"Mejor modelo ({it_txt}/{total_it}){extra}"
    if variant == "last":
        return f"Última it. ({total_it - 1}, ckpt paper){extra}"
    if variant.startswith("itr_"):
        n = variant.split("_")[1]
        return f"Ckpt paper: it. {n}/{total_it}{extra}"
    return f"Checkpoint: {variant}{extra}"


def _load_font(size, bold=False):
    weight = "bold" if bold else "normal"
    try:
        path = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight=weight))
        return ImageFont.truetype(path, size=size)
    except Exception:
        return ImageFont.load_default()


def _goal_label(task, goal):
    if TASKS[task].kind == "direction":
        d = int(direction(task, goal))
        return "d = +1 (adelante →)" if d > 0 else "d = −1 (← atrás)"
    return f"vel. meta g = {goal:.1f}"


def load_run_params(results_root, spec, seed, variant=None):
    """Load config and model parameters for (spec, seed, variant). Returns (config, params_or_None, label)."""
    folder = results_root / spec / f"seed{seed}"
    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    if config["method"] == "random":
        return config, None, "random"
    ckpt = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    label = variant or ckpt["principal"]
    if label not in ckpt["models"]:
        raise KeyError(f"Variante '{label}' no encontrada en {folder / 'model.pt'} (disponibles: {list(ckpt['models'])})")
    return config, ckpt["models"][label], label


def adapt_on_goals(results_root, spec, seed, goals, variant=None, workers=2, samplers_cache=None):
    """Run the exact VPG evaluation protocol of config on `goals` in CPU.

    Returns dict: {
        "config": config,
        "variant": label,
        "goals": [float, ...],
        "params": list[step] of list[goal_idx] of param dicts,
        "batch_returns": np.ndarray (steps, G),
    }
    """
    config, base_params, label = load_run_params(results_root, spec, seed, variant=variant)
    task, family = config["task"], config["family"]
    oracle = config["method"] == "oracle"
    nonlin = config["policy"]["nonlinearity"]
    horizon = config["env"]["horizon"]
    protocol = config["evaluation"]
    goals_arr = np.asarray(goals, dtype=np.float64)
    G = len(goals_arr)
    device = torch.device("cpu")

    if base_params is None:
        current = random_policies(config, seed, G, device)
    else:
        current = {k: v.detach().clone() for k, v in pol.expand(base_params, G).items()}

    n_returns = 1 if oracle else protocol["steps"] + 1
    kw = sampling_kwargs(protocol["sampling"], horizon)
    sampling_seed = protocol["sampling_seed"]
    alpha_first = protocol["alpha_first"]
    params_by_step = []
    batch_returns = []

    if oracle:
        params_by_step.append([{k: v[g].detach().clone() for k, v in current.items()} for g in range(G)])
        batch_returns.append(np.zeros(G))
    else:
        capacity = slots_needed(protocol["sampling"], horizon, G)
        s_key = (task, family, capacity, config["env"]["comvel"], horizon, nonlin)
        own_sampler = samplers_cache is None
        if own_sampler:
            sampler = Sampler(task, family, capacity, workers=max(1, workers), comvel=config["env"]["comvel"],
                              horizon=horizon, device=device, nonlinearity=nonlin)
        else:
            if s_key not in samplers_cache:
                samplers_cache[s_key] = Sampler(task, family, capacity, workers=max(1, workers),
                                                comvel=config["env"]["comvel"], horizon=horizon,
                                                device=device, nonlinearity=nonlin)
            sampler = samplers_cache[s_key]
        try:
            for step in range(n_returns):
                params_by_step.append([{k: v[g].detach().clone() for k, v in current.items()} for g in range(G)])
                keys = [[PHASE_EVAL, g if sampling_seed == "goal" else int(sampling_seed), step] for g in range(G)]
                batch = sampler.sample(current, keys, goals_arr, oracle=False, **kw)
                batch_returns.append(batch.per_group_return(family))
                if step < n_returns - 1:
                    alpha = alpha_first if step == 0 else alpha_first * protocol["alpha_rest_factor"]
                    current = pol.detach(adapt(current, to_data(batch, config["algorithm"], device), alpha, nonlin))
        finally:
            if own_sampler:
                sampler.close()

    return {
        "config": config,
        "variant": label,
        "goals": [float(g) for g in goals_arr],
        "params": params_by_step,
        "batch_returns": np.asarray(batch_returns),
    }


def _tracking_camera(task, torso_id):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = torso_id
    if TASKS[task].robot == "cheetah":
        cam.distance, cam.azimuth, cam.elevation = 3.2, 90.0, -14.0
    else:
        cam.distance, cam.azimuth, cam.elevation = 4.2, 90.0, -24.0
    return cam


def simulate_and_render(task, family, params, goal, max_steps, oracle, nonlin, comvel, rollout_seed,
                        width=480, height=360, stride=2, model=None):
    """Simulate one deterministic stochastic rollout (like rllab's sim_policy.py) and render RGB frames.

    Returns dict with frames (list of uint8 HxWx3), velocities, cumulative_returns, length, total_return,
    mean_velocity, fallen.
    """
    if model is None:
        model = load_model(task)
    env = LocomotionEnv(task, family=family, oracle=oracle, model=model, goal=float(goal), comvel=comvel)
    env_rng = np.random.default_rng([2017, TASK_INDEX[task], int(round(goal * 1000)), int(rollout_seed)])
    act_gen = torch.Generator().manual_seed(100_003 + 997 * TASK_INDEX[task] + 31 * int(round(goal * 100)) + int(rollout_seed))
    obs, _ = env.reset(options={"rng": env_rng, "goal": float(goal)})
    assert abs(env.goal - float(goal)) < 1e-12, f"goal mismatch: {env.goal} vs {goal}"

    cam = _tracking_camera(task, env.physics.torso)
    frames, vels, cum_rets, sim_ts = [], [], [], []
    total_ret = 0.0
    all_vels = []
    fallen = False

    with mujoco.Renderer(model, height, width) as renderer:
        renderer.update_scene(env.data, cam)
        frames.append(renderer.render().copy())
        vels.append(0.0)
        cum_rets.append(0.0)
        sim_ts.append(0)

        for t in range(1, max_steps + 1):
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                mean, log_std = pol.forward(params, obs_t, nonlin)
                noise = torch.randn(mean.shape, generator=act_gen, dtype=mean.dtype)
                action = (mean + log_std.exp() * noise).squeeze(0).numpy()
            obs, reward, terminated, _, info = env.step(action)
            total_ret += float(reward)
            vx = float(info["velocity"])
            all_vels.append(vx)
            if t % stride == 0 or terminated or t == max_steps:
                renderer.update_scene(env.data, cam)
                frames.append(renderer.render().copy())
                vels.append(vx)
                cum_rets.append(total_ret)
                sim_ts.append(t)
            if terminated:
                fallen = True
                break

    return {
        "frames": frames,
        "velocities": vels,
        "cum_returns": cum_rets,
        "sim_ts": sim_ts,
        "length": len(all_vels),
        "max_steps": max_steps,
        "total_return": float(total_ret),
        "mean_velocity": float(np.mean(all_vels)) if all_vels else 0.0,
        "fallen": fallen,
    }


def write_mp4(frames, out_path, fps):
    """Encode a list of RGB uint8 frames (all same HxW) into H.264 .mp4 via ffmpeg stdin pipe."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "fast", "-crf", "22", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg fallo ({rc}) al escribir {out_path}")


def mp4_to_gif(mp4_path, gif_path, fps=12, width=720):
    """Convert an .mp4 to a crisp, compact palette-optimized .gif via ffmpeg."""
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    vf = f"fps={fps},scale={width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse=dither=bayer"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4_path), "-vf", vf, str(gif_path)]
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        raise RuntimeError(f"ffmpeg fallo ({rc}) al convertir {mp4_path} -> {gif_path}")


def compose_grid_video(panels_spec, task, goal_desc, steps_shown, out_stem, fps=25, hold_frames=18,
                       make_gif=True, gif_width=960, preview_path=None):
    """Compose side-by-side panels across `steps_shown` with header and per-panel HUD.

    panels_spec: list of dicts: {
        "title": str,
        "subtitle": str,
        "color": (r, g, b),
        "episodes": dict[step -> episode_dict],  # oracle passes {0: ep} and oracle=True
        "oracle": bool,
    }
    """
    n = len(panels_spec)
    sample_ep = next(iter(panels_spec[0]["episodes"].values()))
    pw, ph = sample_ep["frames"][0].shape[1], sample_ep["frames"][0].shape[0]
    gap = 8
    pad = 8
    total_w = pad * 2 + n * pw + (n - 1) * gap
    two_line_header = total_w < 1100
    header_h = 62 if two_line_header else 52
    panel_top_h = 46
    hud_h = 34
    total_h = header_h + panel_top_h + ph + hud_h + pad
    # Ensure even dimensions for yuv420p
    total_w += total_w % 2
    total_h += total_h % 2

    font_header = _load_font(17 if two_line_header else 19, bold=True)
    font_header_sub = _load_font(14, bold=False)
    font_sub = _load_font(12, bold=False)
    font_panel = _load_font(14, bold=True)
    font_hud = _load_font(13, bold=False)

    composed_frames = []
    for step in steps_shown:
        max_len = max(len(p["episodes"][0 if p.get("oracle") else step]["frames"]) for p in panels_spec)
        indices = list(range(max_len)) + [max_len - 1] * hold_frames
        top_title = f"{TASK_TITLE_ES[task]} ({goal_desc})"
        phase_text = f"{top_title}   |   {PHASE_TITLES[step]}"
        for fi in indices:
            canvas = Image.new("RGB", (total_w, total_h), (245, 247, 250))
            draw = ImageDraw.Draw(canvas)
            # Top banner
            draw.rectangle([0, 0, total_w, header_h], fill=(24, 32, 46))
            if two_line_header:
                draw.text((14, 9), top_title, fill=(255, 255, 255), font=font_header)
                draw.text((14, 35), PHASE_TITLES[step], fill=(147, 197, 253), font=font_header_sub)
            else:
                draw.text((14, 15), phase_text, fill=(255, 255, 255), font=font_header)

            for i, p in enumerate(panels_spec):
                x0 = pad + i * (pw + gap)
                y_title = header_h + 4
                y_img = header_h + panel_top_h
                y_hud = y_img + ph
                color = p["color"]

                # Panel title bar
                draw.rectangle([x0, y_title, x0 + pw, y_img - 2], fill=(255, 255, 255), outline=(215, 220, 228))
                draw.rectangle([x0, y_title, x0 + 6, y_img - 2], fill=color)
                draw.text((x0 + 12, y_title + 4), p["title"], fill=color, font=font_panel)
                if p.get("subtitle"):
                    draw.text((x0 + 12, y_title + 23), p["subtitle"], fill=(90, 98, 110), font=font_sub)

                ep = p["episodes"][0 if p.get("oracle") else step]
                idx = min(fi, len(ep["frames"]) - 1)
                canvas.paste(Image.fromarray(ep["frames"][idx]), (x0, y_img))

                # Bottom HUD bar
                fallen_now = ep["fallen"] and idx == len(ep["frames"]) - 1
                hud_bg = (254, 226, 226) if fallen_now else (255, 255, 255)
                draw.rectangle([x0, y_hud, x0 + pw, y_hud + hud_h], fill=hud_bg, outline=(215, 220, 228))
                sim_t = ep["sim_ts"][idx]
                vx = ep["velocities"][idx]
                ret = ep["cum_returns"][idx]
                status = f"Caída t={sim_t}" if fallen_now else f"t={sim_t}/{ep['max_steps']}"
                hud_txt = f"{status} | v_x={vx:+.2f} | ret={ret:+.1f}"
                draw.text((x0 + 8, y_hud + 9), hud_txt, fill=(153, 27, 27) if fallen_now else (30, 41, 59), font=font_hud)

            composed_frames.append(np.asarray(canvas))

    mp4_path = out_stem.with_suffix(".mp4")
    write_mp4(composed_frames, mp4_path, fps=fps)
    if preview_path is not None:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(composed_frames[-1]).save(preview_path)
    gif_path = None
    if make_gif:
        gif_path = out_stem.with_suffix(".gif")
        mp4_to_gif(mp4_path, gif_path, fps=min(fps, 12), width=min(gif_width, 720))
    return mp4_path, gif_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modo", choices=("todos", "replica", "ejemplos"), default="todos")
    parser.add_argument("--tareas", nargs="+", choices=("CV", "CD", "AV", "AD"), default=["CV", "CD", "AV", "AD"])
    parser.add_argument("--results", type=Path, default=Path("results/06_locomocion"))
    parser.add_argument("--out", type=Path, default=None, help="carpeta base de videos (defecto: presentacion/videos)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="genera 1 clip de replica y 1 compuesto corto en results/smoke/videos")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_base = args.out or (Path("results/smoke/videos") if args.smoke else Path("presentacion/videos"))
    replica_dir = out_base / "replica_autores"
    ejemplos_dir = out_base / "ejemplos"

    models_cache = {}
    adapted_cache = {}
    samplers_cache = {}

    def get_model(task):
        if task not in models_cache:
            models_cache[task] = load_model(task)
        return models_cache[task]

    def get_adapted(spec, goals, variant=None):
        key = (spec, variant, tuple(float(g) for g in goals))
        if key not in adapted_cache:
            adapted_cache[key] = adapt_on_goals(args.results, spec, args.seed, goals, variant=variant,
                                                workers=args.workers, samplers_cache=samplers_cache)
        return adapted_cache[key]

    manifest_path = out_base / "locomocion_videos.json"
    prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    manifest = {
        "origen_resultados": args.results.as_posix(),
        "seed": args.seed,
        "smoke": args.smoke,
        "replica_autores": prev_manifest.get("replica_autores", []) if args.modo == "ejemplos" else [],
        "ejemplos_propios": prev_manifest.get("ejemplos_propios", []) if args.modo == "replica" else [],
    }

    # ------------------------------------------------------------------ LEVEL 1: Authors' replica clips
    if args.modo in ("todos", "replica"):
        tasks_rep = ["CD"] if args.smoke else args.tareas
        for task in tasks_rep:
            goals = [2.0] if args.smoke else OFFICIAL_GOALS[task]
            max_len = 80 if args.smoke else OFFICIAL_LENGTH[task]
            methods = ["MAML"] if args.smoke else ["MAML", "PRE", "RANDOM", "ORACLE"]
            stride = 2
            fps = 20 * OFFICIAL_SPEEDUP // stride  # 80 sim steps/s = exact speedup 4 of sim_policy.py
            print(f"[Nivel 1 - Replica autores] Tarea {task}: metas={goals}, largo={max_len}, metodos={methods}", flush=True)
            for method in methods:
                spec = f"L2-{task}-{method}"
                ad = get_adapted(spec, goals)
                oracle = method == "ORACLE"
                nonlin = ad["config"]["policy"]["nonlinearity"]
                comvel = ad["config"]["env"]["comvel"]
                steps_to_run = [0] if oracle else ([0, 3] if args.smoke else [0, 1, 2, 3])
                for gi, goal in enumerate(goals):
                    for step in steps_to_run:
                        ep = simulate_and_render(
                            task, "L2", ad["params"][step][gi], goal, max_len, oracle, nonlin, comvel,
                            rollout_seed=step, width=480, height=360, stride=stride, model=get_model(task),
                        )
                        frames = ep["frames"]
                        if ep["fallen"]:
                            frames = frames + [frames[-1]] * (fps // 2)  # breve pausa si el ant cae
                        suffix = "prestep" if step == 0 else f"step_{step - 1}"
                        fname = f"{METHOD_FILE_NAME[method]}_goal_{goal:.1f}_{suffix}.mp4"
                        out_path = replica_dir / task / fname
                        write_mp4(frames, out_path, fps=fps)
                        manifest["replica_autores"].append({
                            "archivo": out_path.as_posix(),
                            "tarea": task,
                            "spec": spec,
                            "variante": ad["variant"],
                            "metodo": method,
                            "meta": float(goal),
                            "meta_etiqueta": _goal_label(task, goal),
                            "paso": step,
                            "largo": ep["length"],
                            "largo_max": max_len,
                            "caida": ep["fallen"],
                            "retorno_episodio": round(ep["total_return"], 2),
                            "velocidad_media": round(ep["mean_velocity"], 3),
                            "retorno_lote_adaptacion": round(float(ad["batch_returns"][step, gi]), 2) if not oracle else None,
                        })
            print(f"  -> {task} terminada ({len([x for x in manifest['replica_autores'] if x['tarea'] == task])} clips)", flush=True)

    # ------------------------------------------------------------------ LEVEL 3: Own composite examples
    if args.modo in ("todos", "ejemplos"):
        steps_shown = [0, 3] if args.smoke else [0, 1, 2, 3]
        stride_cmp = 4 if args.smoke else 2
        fps_cmp = 25
        hold_cmp = 6 if args.smoke else 16

        # Helper to simulate a list of steps for (spec, variant, goal)
        def run_panel_episodes(spec, goal, max_len, steps, variant=None, width=320, height=240):
            task = spec.split("-")[1]
            family = spec.split("-")[0]
            ad = get_adapted(spec, OFFICIAL_GOALS[task] if goal in OFFICIAL_GOALS[task] else [goal], variant=variant)
            gi = ad["goals"].index(float(goal))
            oracle = ad["config"]["method"] == "oracle"
            nonlin = ad["config"]["policy"]["nonlinearity"]
            comvel = ad["config"]["env"]["comvel"]
            eps = {}
            for s in ([0] if oracle else steps):
                eps[s] = simulate_and_render(
                    task, family, ad["params"][s][gi], goal, max_len, oracle, nonlin, comvel,
                    rollout_seed=s, width=width, height=height, stride=stride_cmp, model=get_model(task),
                )
            return ad, eps

        # 1. MAML vs Baselines (4 panels) for each selected task
        tasks_cmp = ["CD"] if args.smoke else args.tareas
        example_goals = {"CD": 2.0, "AD": 3.0, "CV": 2.0, "AV": 3.0}
        for task in tasks_cmp:
            goal = example_goals[task]
            max_len = 80 if args.smoke else 200
            print(f"[Nivel 3 - Ejemplo] loco_{task}_maml_vs_baselines (L2, meta={goal})", flush=True)
            panels = []
            ep_summary = {}
            for method, label in (("MAML", "MAML (código oficial)"), ("PRE", "Preentrenado (código oficial)"),
                                  ("RANDOM", "Aleatorio (sin entrenar)"), ("ORACLE", "Oráculo (recibe la meta)")):
                spec = f"L2-{task}-{method}"
                ad, eps = run_panel_episodes(spec, goal, max_len, steps_shown, width=320, height=240)
                mfile = args.results / spec / f"seed{args.seed}" / "metrics.json"
                mdata = json.loads(mfile.read_text(encoding="utf-8")) if mfile.is_file() else None
                panels.append({
                    "title": label,
                    "subtitle": _ckpt_subtitle(spec, ad["variant"], ad["config"], mdata),
                    "color": COLORS_RGB[method],
                    "episodes": eps,
                    "oracle": method == "ORACLE",
                })
                ep_summary[method] = {str(s): {"ret": round(e["total_return"], 2), "vx": round(e["mean_velocity"], 3),
                                               "len": e["length"]} for s, e in eps.items()}
            preview = out_base / f"preview_loco_{task}_maml_vs_baselines.png" if args.smoke else None
            mp4, gif = compose_grid_video(
                panels, task, _goal_label(task, goal), steps_shown,
                ejemplos_dir / f"loco_{task}_maml_vs_baselines",
                fps=fps_cmp, hold_frames=hold_cmp, make_gif=True, gif_width=960, preview_path=preview,
            )
            manifest["ejemplos_propios"].append({
                "nombre": f"loco_{task}_maml_vs_baselines",
                "mp4": mp4.as_posix(), "gif": gif.as_posix() if gif else None,
                "descripcion": f"4 paneles lado a lado (MAML, Preentrenado, Aleatorio, Oráculo) en {TASK_TITLE_ES[task]} (familia L2, checkpoints del paper), pasos 0->3",
                "tarea": task, "meta": goal, "resumen": ep_summary,
            })

        if not args.smoke:
            # 2. MAML same initialization adapting forward vs backward (CD and AD)
            for task, variant, label_v in (("CD", "best", "mejor modelo entrenado, it. 384/500"),
                                           ("AD", "itr_575", "checkpoint del paper, it. 575/600")):
                if task not in args.tareas:
                    continue
                print(f"[Nivel 3 - Ejemplo] loco_{task}_maml_adelante_vs_atras", flush=True)
                g_back, g_fwd = OFFICIAL_GOALS[task]
                spec = f"L2-{task}-MAML"
                _, eps_b = run_panel_episodes(spec, g_back, 200, steps_shown, variant=variant, width=420, height=316)
                _, eps_f = run_panel_episodes(spec, g_fwd, 200, steps_shown, variant=variant, width=420, height=316)
                panels = [
                    {"title": "Misma red inicial → Correr atrás (←)", "subtitle": f"MAML ({label_v}) · meta d = −1",
                     "color": COLORS_RGB["ALT"], "episodes": eps_b, "oracle": False},
                    {"title": "Misma red inicial → Correr adelante (→)", "subtitle": f"MAML ({label_v}) · meta d = +1",
                     "color": COLORS_RGB["MAML"], "episodes": eps_f, "oracle": False},
                ]
                mp4, gif = compose_grid_video(
                    panels, task, "misma política inicial, 2 direcciones opuestas", steps_shown,
                    ejemplos_dir / f"loco_{task}_maml_adelante_vs_atras",
                    fps=fps_cmp, hold_frames=hold_cmp, make_gif=True, gif_width=860,
                )
                manifest["ejemplos_propios"].append({
                    "nombre": f"loco_{task}_maml_adelante_vs_atras",
                    "mp4": mp4.as_posix(), "gif": gif.as_posix() if gif else None,
                    "descripcion": f"Misma política inicial de MAML ({label_v}) adaptando a atrás vs adelante en pasos 0->3",
                    "tarea": task, "metas": [g_back, g_fwd],
                    "resumen": {
                        "atras": {str(s): {"ret": round(e["total_return"], 2), "vx": round(e["mean_velocity"], 3)} for s, e in eps_b.items()},
                        "adelante": {str(s): {"ret": round(e["total_return"], 2), "vx": round(e["mean_velocity"], 3)} for s, e in eps_f.items()},
                    },
                })

            # 3. Experiment Delta6: L1-CD-PRE (all tasks) vs L2-CD-PRE (1 fixed goal d=+1) tested on d=-1
            if "CD" in args.tareas:
                print("[Nivel 3 - Ejemplo] loco_CD_pre_L1_vs_L2 (hallazgo Delta6)", flush=True)
                _, eps_l1 = run_panel_episodes("L1-CD-PRE", 0.0, 200, steps_shown, width=420, height=316)
                _, eps_l2 = run_panel_episodes("L2-CD-PRE", 0.0, 200, steps_shown, width=420, height=316)
                panels = [
                    {"title": "Preentrenado en todas las tareas (paper)", "subtitle": "Mejor modelo (it. 979) · meta nueva por episodio",
                     "color": COLORS_RGB["PRE"], "episodes": eps_l1, "oracle": False},
                    {"title": "Preentrenado en 1 meta fija (código oficial)", "subtitle": "Última it. (999) · entrenado adelante, corre al revés",
                     "color": COLORS_RGB["ORACLE"], "episodes": eps_l2, "oracle": False},
                ]
                mp4, gif = compose_grid_video(
                    panels, "CD", "Bug del preentrenado — evaluado en atrás (←)", steps_shown,
                    ejemplos_dir / "loco_CD_pre_L1_vs_L2",
                    fps=fps_cmp, hold_frames=hold_cmp, make_gif=True, gif_width=860,
                )
                manifest["ejemplos_propios"].append({
                    "nombre": "loco_CD_pre_L1_vs_L2",
                    "mp4": mp4.as_posix(), "gif": gif.as_posix() if gif else None,
                    "descripcion": "Hallazgo Delta6: preentrenado en todas las tareas (L1, best it. 979) vs 1 meta fija (L2, última it.) evaluados en atrás (d=-1)",
                    "tarea": "CD", "meta": 0.0,
                    "resumen": {
                        "L1-CD-PRE": {str(s): {"ret": round(e["total_return"], 2), "vx": round(e["mean_velocity"], 3)} for s, e in eps_l1.items()},
                        "L2-CD-PRE": {str(s): {"ret": round(e["total_return"], 2), "vx": round(e["mean_velocity"], 3)} for s, e in eps_l2.items()},
                    },
                })

                # 4. Experiment P3/Delta5: L2-CD-MAML itr_100 vs best (it. 384) on d=+1
                print("[Nivel 3 - Ejemplo] loco_CD_maml_itr100_vs_best (hallazgo P3/Delta5)", flush=True)
                _, eps_100 = run_panel_episodes("L2-CD-MAML", 2.0, 200, steps_shown, variant="itr_100", width=420, height=316)
                _, eps_best = run_panel_episodes("L2-CD-MAML", 2.0, 200, steps_shown, variant="best", width=420, height=316)
                panels = [
                    {"title": "MAML — it. 100 (checkpoint del paper)", "subtitle": "Media test paso 3: 244.7 (todavía subiendo)",
                     "color": COLORS_RGB["ALT"], "episodes": eps_100, "oracle": False},
                    {"title": "MAML — it. 384 (mejor modelo)", "subtitle": "Media test paso 3: 286.6 (91 % de la Tabla 5)",
                     "color": COLORS_RGB["MAML"], "episodes": eps_best, "oracle": False},
                ]
                mp4, gif = compose_grid_video(
                    panels, "CD", "Efecto del checkpoint — meta adelante (→)", steps_shown,
                    ejemplos_dir / "loco_CD_maml_itr100_vs_best",
                    fps=fps_cmp, hold_frames=hold_cmp, make_gif=True, gif_width=860,
                )
                manifest["ejemplos_propios"].append({
                    "nombre": "loco_CD_maml_itr100_vs_best",
                    "mp4": mp4.as_posix(), "gif": gif.as_posix() if gif else None,
                    "descripcion": "Hallazgo P3/Delta5: MAML en el checkpoint del paper (it. 100) vs mejor modelo entrenado (it. 384) en adelante (d=+1)",
                    "tarea": "CD", "meta": 2.0,
                    "resumen": {
                        "itr_100": {str(s): {"ret": round(e["total_return"], 2), "vx": round(e["mean_velocity"], 3)} for s, e in eps_100.items()},
                        "best": {str(s): {"ret": round(e["total_return"], 2), "vx": round(e["mean_velocity"], 3)} for s, e in eps_best.items()},
                    },
                })

    for s in samplers_cache.values():
        s.close()
    manifest["segundos_totales"] = round(time.perf_counter() - t0, 2)
    save_json(out_base / "locomocion_videos.json", manifest)
    print(f"Listo en {manifest['segundos_totales']} s: {len(manifest['replica_autores'])} clips replica + "
          f"{len(manifest['ejemplos_propios'])} ejemplos -> {out_base}", flush=True)


if __name__ == "__main__":
    main()
