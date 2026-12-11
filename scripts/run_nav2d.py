"""Train and evaluate one spec of the 2D navigation.

    uv run python scripts/run_nav2d.py --spec N1-MAML --seed 0 [--device cpu|cuda] [--smoke]
    uv run python scripts/run_nav2d.py --spec N1-MAML --seed 0 --solo-evaluar   # re-evaluate model.pt

Output: results/02_nav2d/<SPEC>/seed<N>/ (smoke: results/smoke/02_nav2d/...): config.yaml, env.json,
model.pt (best and last), metrics.json (training curve and evaluation summary), returns.npz (return of
every test trajectory, per model, step and goal; trajectory 0 of the figure goal) and train.log.
N*-RANDOM has no training: the evaluation creates one new policy per goal.
"""

import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

from maml.common import environment, get_device, load_config, log_to_file, save_json, set_seed
from maml.maml_rl import train
from maml.nav2d_eval import evaluate, summarize

SPECS = ("N0-SANITY-N1", "N0-SANITY-N2", "N1-MAML", "N1-FOMAML", "N1-MAML-ADAM", "N1-PRE", "N1-RANDOM",
         "N1-ORACLE", "N2-MAML", "N2-PRE", "N2-RANDOM", "N2-ORACLE", "E9-N2-100IT", "E9-N2-COD",
         "E1-N2-FOMAML", "E1-N2-FOMAML-100IT", "E6-N2-100IT", "E6-N2-MAML")
EXPERIMENT = "02_nav2d"


def smoke_config(config):
    """Same logic, tiny budget (< 1-2 min on the development PC)."""
    train_cfg, ev = config.get("training"), config.get("evaluation")
    if train_cfg:
        train_cfg["iterations"] = 6 if config["method"] == "sanity" else 3
        for key, value in (("tasks", 3), ("trajectories", 4), ("transitions", 200), ("gate_window", 2)):
            if key in train_cfg:
                train_cfg[key] = value
    if ev:
        ev.update(goals=8, trajectories=4)
    return config


def run_folder(spec, seed, smoke):
    base = Path("results") / ("smoke" if smoke else "")
    experiment = Path("03_experimentos") / spec.split("-", 1)[0] if spec.startswith("E") else Path(EXPERIMENT)
    return base / experiment / spec / f"seed{seed}"


def evaluate_models(config, models, device, seed):
    """Evaluate the best and the last model (N*-RANDOM: new policies). Returns (summary, arrays)."""
    summary, arrays = {"evaluated_model": (config.get("training") or {}).get("evaluated_model")}, {}
    for label, params in models.items():
        print(f"Evaluando el modelo '{label}' (protocolo de test_maml_point.py)...", flush=True)
        start = time.perf_counter()
        result = evaluate(params, config, device, seed)
        summary[label] = summarize(result)
        summary[label]["seconds"] = time.perf_counter() - start
        for key in ("returns", "returns_other", "lengths", "figure_path", "figure_path_length"):
            arrays[f"{key}_{label}"] = result[key]
        arrays["goals"] = result["goals"]
        means = " / ".join(f"{m:.3f}" for m in summary[label]["returns"]["mean"])
        print(f"  retorno medio por paso ({config['env']['reward']}): {means}", flush=True)
        if config["env"]["reward"] == "dist2":
            other = " / ".join(f"{m:.3f}" for m in summary[label]["returns_other"]["mean"])
            print(f"  mismas trayectorias con -dist (escala de la Tabla 4): {other}", flush=True)
    arrays["other_reward"] = np.array(result["other_reward"])
    return summary, arrays


def models_of(config, outcome):
    if config["method"] == "random":
        return {"random": None}
    if config["method"] == "sanity":
        return {}
    return {"best": outcome["best"], "last": outcome["last"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", required=True, choices=SPECS)
    parser.add_argument("--seed", type=int, help="semilla de la spec (por defecto, la primera de configs/<SPEC>.yaml)")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--solo-evaluar", action="store_true",
                        help="volver a evaluar el model.pt de una corrida existente (no reentrena)")
    args = parser.parse_args()
    config = load_config(args.spec)
    if args.seed is None:
        args.seed = config["seeds"][0]
    if args.seed not in config["seeds"]:
        parser.error(f"Elegir una semilla de la spec: {config['seeds']}")
    config.update(seed=args.seed, smoke=args.smoke)
    if args.smoke:
        smoke_config(config)
    path = run_folder(args.spec, args.seed, args.smoke)
    device = get_device(args.device)
    if args.solo_evaluar:
        return reevaluate(path, device)
    if path.exists() and not args.smoke:
        parser.error(f"La corrida ya existe en {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    log_path = path.parent / f"seed{args.seed}.log"
    if log_path.exists():  # log of an earlier failed attempt: keep it as evidence
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(log_path.stat().st_mtime))
        log_path.rename(path.parent / f"seed{args.seed}_fallida_{stamp}.log")
    with log_to_file(log_path):
        iterations = (config.get("training") or {}).get("iterations", 0)
        print(f"{args.spec} seed {args.seed} | device {device} | {iterations} iteraciones | "
              f"recompensa {config['env']['reward']}", flush=True)
        set_seed(args.seed)
        run_and_publish(args, config, path, device)
    log_path.replace(path / "train.log")
    print(path)


def _to_cpu(params):
    return None if params is None else {k: v.detach().cpu() for k, v in params.items()}


def run_and_publish(args, config, path, device):
    """Train and publish model.pt before evaluating (never lose a model to a later error)."""
    with TemporaryDirectory(dir=path.parent) as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        save_json(run / "env.json", environment(device))
        metrics = {"spec": config["spec"], "seed": config["seed"]}
        outcome = None
        if config["method"] != "random":
            start = time.perf_counter()
            outcome = train(config, device, config["seed"])
            metrics["training_seconds"] = time.perf_counter() - start
            history = outcome["history"]
            metrics["history"] = history
            metrics["seconds_per_iteration"] = float(np.mean([r["seconds"] for r in history]))
            metrics["best_iteration"], metrics["best_value"] = outcome["best_iteration"], outcome["best_value"]
            metrics["selection"] = outcome["selection"]
            if "rejected" in history[0]:
                metrics["trpo_rejections"] = int(sum(r["rejected"] for r in history))
                print(f"TRPO: {metrics['trpo_rejections']} pasos rechazados de {len(history)}", flush=True)
            torch.save({"best": _to_cpu(outcome["best"]), "last": _to_cpu(outcome["last"]),
                        "best_iteration": outcome["best_iteration"],
                        "nonlinearity": config["policy"]["nonlinearity"]}, run / "model.pt")
            if outcome.get("gate"):
                metrics["gate"] = gate = outcome["gate"]
                verdict = "PASA" if gate["passed"] else "NO PASA"
                print(f"Compuerta G1: {verdict}. Retorno medio de las primeras {config['training']['gate_window']} "
                      f"iteraciones {gate['first_window_mean']:.3f}, de las últimas {gate['last_window_mean']:.3f} "
                      f"(mejora {gate['improvement']:.1%}, umbral {gate['threshold']:.0%})", flush=True)
            save_json(run / "metrics.json", metrics)
        else:
            metrics["evaluation"], arrays = evaluate_models(config, {"random": None}, device, config["seed"])
            np.savez_compressed(run / "returns.npz", **arrays)
            save_json(run / "metrics.json", metrics)
        previous = Path(tmp) / "previous"
        if args.smoke and path.exists():
            path.rename(previous)
        try:
            run.rename(path)
        except OSError:
            if previous.exists() and not path.exists():
                previous.rename(path)
            raise
    # The trained model is already on disk: if evaluation fails, rerun with --solo-evaluar.
    if config["method"] != "random":
        models = models_of(config, outcome)
        if models:
            metrics["evaluation"], arrays = evaluate_models(config, models, device, config["seed"])
            np.savez_compressed(path / "returns.npz", **arrays)
            save_json(path / "metrics.json", metrics)


def reevaluate(path, device):
    """Evaluate model.pt of an existing run with its own config.yaml (reads only its own folder)."""
    import json

    config = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8")) if (path / "metrics.json").exists() \
        else {"spec": config["spec"], "seed": config["seed"]}
    outcome = (torch.load(path / "model.pt", map_location=device, weights_only=True)
               if (path / "model.pt").exists() else None)
    models = models_of(config, outcome)
    with log_to_file(path / "train.log", append=True):
        metrics["evaluation"], arrays = evaluate_models(config, models, device, config["seed"])
        np.savez_compressed(path / "returns.npz", **arrays)
        save_json(path / "metrics.json", metrics)


if __name__ == "__main__":
    main()
