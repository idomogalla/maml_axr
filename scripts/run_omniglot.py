"""Train and evaluate one Omniglot configuration, resuming from its checkpoint if there is one.

Everything is written in place under <out>/<spec>/seed<N>/ (default out: results/04_omniglot,
smoke: results/smoke/04_omniglot) so that a run on Colab survives a
disconnection: checkpoint.pt every `checkpoint_every` iterations (written to a temporary file and
renamed), train.log appended across sessions, and metrics.json only when the test is done.
"""

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from maml.common import environment, get_device, load_config, log_to_file, peak_memory, save_json, set_seed
from maml.omniglot import (TRAIN_TASK_LIST, VAL_TASK_LIST, TaskStream, evaluate, init_parameters,
                           load_images, meta_objective, official_interval, rotated_dataset,
                           split_characters)

SUMMARY_INTERVAL, PRINT_INTERVAL = 100, 100  # cbfinn/maml main.py, omniglot
TIMING_WARMUP = 20  # iterations after each (re)start excluded from ms/it (CUDA start-up)


def _clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{seconds:02d}"


def smoke_config(config):
    config["training"].update(iterations=4, validation_every=2, checkpoint_every=2)
    config["evaluation"].update(tasks=8, steps=config["evaluation"]["paper_step"])
    return config


def prepare(config, data_path, device):
    pixels, characters = load_images(data_path)
    splits = split_characters(characters, config["split"])
    return rotated_dataset(pixels, device), splits


def _save_checkpoint(path, state):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(config, device, dataset, splits, run_dir=None, stop_at=None):
    """Meta-train; returns (params, training metrics). run_dir=None: no checkpoints (calibration)."""
    settings = config["training"]
    set_seed(config["seed"])
    params = init_parameters(config, torch.Generator().manual_seed(config["seed"])).to(device)
    optimizer = torch.optim.Adam(params.parameters(), lr=settings["lr"])
    train_stream = TaskStream(splits["train"], config, 0, TRAIN_TASK_LIST)
    val_stream = TaskStream(splits["val"], config, 1, VAL_TASK_LIST)
    state = {"iteration": 0, "history": [], "validation": [], "timed_seconds": 0.0, "timed_iterations": 0,
             "sessions": 0}
    checkpoint = run_dir / "checkpoint.pt" if run_dir else None
    if checkpoint and checkpoint.is_file():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        params.load_state_dict(saved["params"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        print(f"Retomando desde la iteración {state['iteration']}", flush=True)
    state["sessions"] += 1
    last = stop_at or settings["iterations"]
    batch_size = settings["meta_batch"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    window = []
    first = state["iteration"] + 1
    wall_start = time.perf_counter()
    timer = None
    for step in range(first, last + 1):
        if step == first + TIMING_WARMUP:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timer = time.perf_counter()
            timer_from = step
        batch = train_stream.batch(dataset, (step - 1) * batch_size, batch_size)
        optimizer.zero_grad(set_to_none=True)
        loss, stats = meta_objective(params, config, batch)
        loss.backward()
        optimizer.step()
        window.append(torch.stack(list(stats.values())))
        if step % SUMMARY_INTERVAL == 0 or step == last:
            values = torch.stack(window).mean(0).tolist()
            window.clear()
            if not all(math.isfinite(v) for v in values):
                raise FloatingPointError(f"Pérdida no finita en la iteración {step}: {values}")
            state["history"].append({"iteration": step, **dict(zip(stats, values))})
        if step % settings["validation_every"] == 0 or step == last:
            # main.py: validation every 500 iterations on meta_batch validation tasks (read in a cycle).
            count = sum(1 for v in state["validation"] if v["iteration"] < step)
            val_batch = val_stream.batch(dataset, count * batch_size, batch_size)
            _, val = meta_objective(params, config, val_batch, first_order=True)  # same values, less memory
            state["validation"].append({"iteration": step, **{k: v.item() for k, v in val.items()}})
        if step % PRINT_INTERVAL == 0 or step == last:
            elapsed = time.perf_counter() - wall_start
            remaining = elapsed / (step - first + 1) * (last - step)
            h = state["history"][-1]
            v = state["validation"][-1] if state["validation"] else None
            val_text = f"val acc post {v['post_accuracy']:.3f} (it. {v['iteration']}) | " if v else ""
            print(f"{config['spec']} | {step}/{last} | train acc pre {h['pre_accuracy']:.3f} "
                  f"post {h['post_accuracy']:.3f} loss post {h['post_loss']:.4f} | {val_text}"
                  f"{_clock(elapsed)} esta sesión, ~{_clock(remaining)} restante", flush=True)
        state["iteration"] = step
        if checkpoint and (step % settings["checkpoint_every"] == 0 or step == last):
            if timer is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                state["timed_seconds"] += time.perf_counter() - timer
                state["timed_iterations"] += step + 1 - timer_from
                timer, timer_from = time.perf_counter(), step + 1
            _save_checkpoint(checkpoint, {"params": params.state_dict(), "optimizer": optimizer.state_dict(),
                                          "state": state})
    if timer is not None and not checkpoint:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        state["timed_seconds"] += time.perf_counter() - timer
        state["timed_iterations"] += last + 1 - timer_from
    timed = state["timed_iterations"]
    performance = {"seconds_per_iteration": state["timed_seconds"] / timed if timed else None,
                   "timed_iterations": timed, "sessions": state["sessions"], **peak_memory(device)}
    return params, {"training_curve": state["history"], "validation_curve": state["validation"],
                    "performance": performance}


def finished(path):
    metrics = path / "metrics.json"
    return metrics.is_file() and '"test"' in metrics.read_text(encoding="utf-8")


def run(spec, seed, out, data_path, device, smoke=False):
    config = load_config(spec)
    if seed not in config["seeds"]:
        raise ValueError(f"Semilla {seed} fuera de la spec: {config['seeds']}")
    config.update(seed=seed, smoke=smoke)
    if smoke:
        smoke_config(config)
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
        env = environment(device)
        sessions_file = path / "env.json"
        sessions = []
        if sessions_file.is_file():
            sessions = json.loads(sessions_file.read_text(encoding="utf-8"))["sessions"]
        save_json(sessions_file, {"sessions": sessions + [env]})
        print(f"{spec} seed {seed} | device {device} ({env['gpu']}) | {config['training']['iterations']} "
              f"iteraciones | git {env['git']} dirty {env['git_dirty']}", flush=True)
        dataset, splits = prepare(config, data_path, device)
        params, metrics = train(config, device, dataset, splits, run_dir=path)
        torch.save({"last": params.state_dict()}, path / "model.pt")  # published before testing
        print("Evaluando 600 tareas de test...", flush=True)
        accuracies = evaluate(params, config, dataset, splits["test"])
        np.savez_compressed(path / "errors.npz", accuracy=accuracies)
        test = official_interval(accuracies)
        step = config["evaluation"]["paper_step"]
        paper = config["paper"]
        metrics.update(checkpoint="last", test=test, paper=paper, paper_step=step,
                       split_sizes={k: len(v) for k, v in splits.items()})
        save_json(path / "metrics.json", metrics)
        print(f"Precisión en test (paso {step}): {100 * test['mean'][step]:.2f} ± {100 * test['ci95'][step]:.2f}% "
              f"| paper {paper['accuracy']} ± {paper['ci95']}% | por paso: "
              + " ".join(f"{100 * m:.1f}" for m in test["mean"]), flush=True)
    return path


EXPERIMENT = "04_omniglot"


def default_out(smoke):
    """results/04_omniglot (smoke: results/smoke/04_omniglot), like the other specs."""
    return Path("results") / ("smoke" if smoke else "") / EXPERIMENT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="Carpeta de salida (por defecto results/04_omniglot).")
    parser.add_argument("--data", type=Path, default=Path("data/omniglot28.npz"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        out = default_out(args.smoke)
    else:
        out = args.out / "smoke" if args.smoke else args.out
    print(run(args.spec, args.seed, out, args.data, get_device(args.device), smoke=args.smoke))


if __name__ == "__main__":
    main()
