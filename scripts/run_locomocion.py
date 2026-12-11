"""Train and evaluate one locomotion configuration, resuming from its checkpoint if there is one.

    uv run python scripts/run_locomocion.py --spec L1-CD-MAML --seed 0 [--out DIR] [--device cpu|cuda]
                                            [--workers W] [--smoke]
    uv run python scripts/run_locomocion.py --spec L0-SANITY          # gate before Colab (not a result)

Everything is written in place under <out>/<SPEC>/seed<N>/ (default out: results/06_locomocion; smoke:
results/smoke/06_locomocion), so that a Colab run survives a disconnection: checkpoint.pt every 25
iterations (temporary file + rename), train.log appended across sessions, env.json with one entry per
session, model.pt published before testing, snapshots/itr_N.pt (L2), and metrics.json + returns.npz when
the evaluation is done.
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from maml.common import environment, get_device, load_config, log_to_file, save_json, set_seed
from maml.loco_eval import evaluate, summarize
from maml.maml_loco import Trainer, evaluated_models, gate, make_sampler

EXPERIMENT = "06_locomocion"


def default_out(smoke):
    return Path("results") / ("smoke" if smoke else "") / EXPERIMENT


def smoke_config(config):
    """Same logic, tiny budget: 2 tasks, 2 trajectories, H = 20, 2 iterations."""
    config["env"]["horizon"] = 20
    train = config.get("training")
    if train:
        if config["method"] == "sanity":
            train.update(iterations=6, gate_window=2)
            train["sampling"]["trajectories"] = 4
        else:
            train["iterations"] = 2
            train["sampling"]["trajectories"] = 2
        if "tasks" in train:
            train["tasks"] = 2
        train["checkpoint_every"] = 1
        if train.get("snapshot_every"):
            train["snapshot_every"] = 1
        train["extra_snapshots"] = []
        if isinstance(train.get("evaluated_model"), dict):
            train["evaluated_model"] = {"snapshot": 0}
    for key in ("evaluation", "evaluation_other"):
        if config.get(key):
            config[key]["sampling"]["trajectories"] = 2
    if config.get("evaluation"):
        config["evaluation"]["goals"] = 2
    return config


def prepare_config(spec, seed, smoke):
    config = load_config(spec)
    if seed not in config["seeds"]:
        raise ValueError(f"Semilla {seed} fuera de la spec: {config['seeds']}")
    config.update(seed=seed, smoke=smoke)
    return smoke_config(config) if smoke else config


def finished(path):
    metrics = Path(path) / "metrics.json"
    if not metrics.is_file():
        return False
    data = json.loads(metrics.read_text(encoding="utf-8"))
    return "evaluation" in data or "gate" in data


def session_info(device, sampler):
    import mujoco

    info = environment(device)
    info.update(mujoco=mujoco.__version__, cpu_count=os.cpu_count(), workers=sampler.sim.workers)
    return info


# ----------------------------------------------------------------------------------------- evaluation


def evaluation_plan(config, models):
    """[(variant name, params, protocol, alpha_first)]: every model with its own protocol, the
    principal model also with the other family's protocol, and the second α of random
    in CD."""
    ev = config["evaluation"]
    other = dict(ev, sampling=config["evaluation_other"]["sampling"],
                 alpha_rest_factor=config["evaluation_other"]["alpha_rest_factor"])
    other_name = config["evaluation_other"]["family_protocol"]
    plan = []
    labels = list(models)
    for label in labels:
        plan.append((label, models[label], ev, None))
    principal = labels[0]
    plan.append((f"{principal}_protocolo_{other_name}", models[principal], other, None))
    other_c = config["evaluation_other"]["alpha_rest_factor"]
    if other_c != ev["alpha_rest_factor"]:  # AD: only the c of the other family, own sample counting)
        plan.append((f"{principal}_c{other_c}", models[principal], dict(ev, alpha_rest_factor=other_c), None))
        plan.append((f"{principal}_muestras_{other_name}", models[principal],
                     dict(ev, sampling=config["evaluation_other"]["sampling"]), None))  # only the other family's sample counting
    for alpha in ev.get("alpha_first_variants", []):
        plan.append((f"{principal}_alpha{alpha}", models[principal], ev, alpha))
        plan.append((f"{principal}_alpha{alpha}_protocolo_{other_name}", models[principal], other, alpha))
    return plan


def run_evaluation(config, models, sampler, device, metrics, path):
    arrays, summary = {}, {"principal": list(models)[0]}
    for name, params, protocol, alpha in evaluation_plan(config, models):
        start = time.perf_counter()
        print(f"Evaluando '{name}' ({protocol['sampling']['mode']}, {protocol['sampling']['trajectories']}, "
              f"c = {protocol['alpha_rest_factor']}, alpha1 = {alpha if alpha is not None else protocol['alpha_first']})...",
              flush=True)
        result = evaluate(params, config, sampler, device, config["seed"], protocol, alpha)
        summary[name] = summarize(result)
        summary[name]["seconds"] = time.perf_counter() - start
        summary[name]["protocol"] = {"sampling": protocol["sampling"], "alpha_rest_factor": protocol["alpha_rest_factor"],
                                     "alpha_first": alpha if alpha is not None else protocol["alpha_first"]}
        for key in ("returns", "returns_other", "transitions", "paths"):
            arrays[f"{key}_{name}"] = result[key]
        arrays["goals"] = result["goals"]
        means = " / ".join(f"{m:.2f}" for m in summary[name]["returns"]["mean"])
        other = " / ".join(f"{m:.2f}" for m in summary[name]["returns_other"]["mean"])
        print(f"  {config['family']}: {means} | otra recompensa: {other} | {summary[name]['seconds']:.0f} s", flush=True)
    np.savez_compressed(path / "returns.npz", **arrays)
    metrics["evaluation"] = summary
    save_json(path / "metrics.json", metrics)


# ---------------------------------------------------------------------------------------------- run


def run(spec, seed, out, device, workers=None, smoke=False, overlap=True, policy_device=None):
    config = prepare_config(spec, seed, smoke)
    path = Path(out) / spec / f"seed{seed}"
    if smoke and path.exists():
        shutil.rmtree(path)
    if finished(path):
        print(f"{path}: ya terminada, se saltea.", flush=True)
        return path
    path.mkdir(parents=True, exist_ok=True)
    config_file = path / "config.yaml"
    if config_file.is_file():
        if yaml.safe_load(config_file.read_text(encoding="utf-8")) != config:
            raise ValueError(f"{config_file} no coincide con configs/{spec}.yaml: no se retoma una corrida distinta")
    else:
        config_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with log_to_file(path / "train.log", append=True):
        set_seed(seed)
        sampler = make_sampler(config, policy_device or device, workers, overlap)
        try:
            env = session_info(device, sampler)
            sessions_file = path / "env.json"
            sessions = json.loads(sessions_file.read_text(encoding="utf-8"))["sessions"] if sessions_file.is_file() else []
            save_json(sessions_file, {"sessions": sessions + [env]})
            print(f"{spec} seed {seed} | device {device} ({env['gpu']}) | {env['cpu_count']} núcleos, "
                  f"{env['workers']} procesos de física | mujoco {env['mujoco']} | git {env['git']} "
                  f"dirty {env['git_dirty']}", flush=True)
            metrics = {"spec": spec, "seed": seed}
            if config["method"] == "random":
                models = {"random": None}
            else:
                trainer = Trainer(config, device, sampler, checkpoint=path / "checkpoint.pt")
                state = trainer.run()
                metrics.update(history=state["history"], performance=trainer.performance(),
                               best_iteration=state["best"]["iteration"], best_value=state["best"]["value"],
                               best500_iteration=(state["best500"] or {}).get("iteration"),
                               fixed_goals=state["fixed_goals"],
                               trpo_rejections=int(sum(bool(r.get("rejected")) for r in state["history"])))
                if config["method"] == "sanity":
                    train = config["training"]
                    metrics["gate"] = g = gate(state["history"], train["gate_window"], train["gate_improvement"])
                    save_json(path / "metrics.json", metrics)
                    print(f"Compuerta L0-SANITY: {'PASA' if g['passed'] else 'NO PASA'}. Primeras "
                          f"{train['gate_window']} it. {g['first_window_mean']:.2f}, últimas {g['last_window_mean']:.2f} "
                          f"(mejora {g['improvement']:+.2f}, umbral +{g['threshold']:.0f})", flush=True)
                    return path
                models = evaluated_models(config, state)
                # published before testing (never lose a model to a later error)
                torch.save({"models": models, "principal": list(models)[0],
                            "best_iteration": state["best"]["iteration"],
                            "nonlinearity": config["policy"]["nonlinearity"]}, path / "model.pt")
                if state["snapshots"]:
                    (path / "snapshots").mkdir(exist_ok=True)
                    for it, params in state["snapshots"].items():
                        torch.save(params, path / "snapshots" / f"itr_{it}.pt")
                print(f"TRPO: {metrics['trpo_rejections']} pasos rechazados de {len(state['history'])}; "
                      f"mejor iteración {state['best']['iteration']} ({state['best']['value']:.2f}); "
                      f"{metrics['performance']['seconds_per_iteration']:.2f} s/it", flush=True)
            run_evaluation(config, models, sampler, device, metrics, path)
        finally:
            sampler.close()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="Carpeta de salida (por defecto results/06_locomocion).")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--politica-cpu", action="store_true",
                        help="evaluar la política de muestreo en CPU mientras TRPO corre en --device")
    parser.add_argument("--workers", type=int, help="procesos de física (por defecto: núcleos - 1; 0 = sin procesos)")
    parser.add_argument("--sin-superposicion", action="store_true", help="desactivar el doble buffer")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = default_out(args.smoke) if args.out is None else (args.out / "smoke" if args.smoke else args.out)
    policy_device = torch.device("cpu") if args.politica_cpu else None
    try:
        print(run(args.spec, args.seed, out, get_device(args.device), args.workers, args.smoke,
                  overlap=not args.sin_superposicion, policy_device=policy_device))
    except ValueError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
