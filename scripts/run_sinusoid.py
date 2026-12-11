"""Train and evaluate one S1 method and seed from the repository root."""

import argparse
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from maml.common import (environment, get_device, load_config, log_to_file, peak_memory, save_json,
                         set_seed)
from maml.sinusoid import build_model, sample_tasks, training_loss
from maml.sinusoid_eval import evaluate, save_evaluation

SUMMARY_INTERVAL, PRINT_INTERVAL = 100, 1000  # cbfinn/maml main.py, sinusoid
# S1-* and sinusoid experiments that train: E6-S1-MAML and
# E8-MAML / E8-FOMAML (alpha_train = 0.001).
SPECS = ["S1-MAML", "S1-FOMAML", "S1-PRE", "S1-ORACLE", "E6-S1-MAML", "E8-MAML", "E8-FOMAML"]


def run_folder(spec, seed, smoke=False, results_root=Path("results")):
    """S1-*: results/01_sinusoides/[smoke/]<SPEC>/seed<N> (S1, E1 and E2 read it there).
    E*: results/[smoke/]03_experimentos/<E*>/<SPEC>/seed<N>, the same rule as experiment_nav2d.run_folder."""
    results_root = Path(results_root)
    if spec.startswith("E"):
        return results_root / ("smoke" if smoke else "") / "03_experimentos" / spec.split("-", 1)[0] / spec / f"seed{seed}"
    root = results_root / "01_sinusoides"
    return (root / "smoke" if smoke else root) / spec / f"seed{seed}"


def _clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{seconds:02d}"


def train(config, device):
    settings = config["training"]
    set_seed(config["seed"])
    model = build_model(config["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    points = settings["support_points"] + settings["query_points"]
    # CPU generators: the same seed gives the same training tasks on the CPU and on the GPU.
    # Only the network runs on the device.
    generator = torch.Generator().manual_seed(config["seed"])
    validation_rng = torch.Generator().manual_seed(config["validation_seed"])
    validation = sample_tasks(config["task"], settings["tasks"], points, validation_rng).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    history, validation_history = [], []
    best_loss = float("inf")
    timed_seconds = 0.0
    window = []  # (post-update, pre-update) losses since the last summary
    last = settings["iterations"]
    start = wall_start = time.perf_counter()
    for step in range(1, last + 1):
        batch = sample_tasks(config["task"], settings["tasks"], points, generator).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss, pre_loss = training_loss(model, config, batch)
        loss.backward()
        optimizer.step()
        window.append(torch.stack((loss.detach(), pre_loss)))
        # Same cadence as cbfinn/maml: summary every 100 iterations, print every 1000.
        if step % SUMMARY_INTERVAL == 0 or step == last:
            post, pre = torch.stack(window).mean(0).tolist()
            history.append({"iteration": step, "loss": post, "pre_update_loss": pre})
            window.clear()
        if step == 1 or step % PRINT_INTERVAL == 0 or step == last:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if step > 1:  # Exclude first-step startup and validation from the timing.
                timed_seconds += time.perf_counter() - start
            val_loss, val_pre = (v.item() for v in training_loss(model, config, validation))
            if not math.isfinite(val_loss):
                raise FloatingPointError(f"Non-finite validation loss at iteration {step}")
            validation_history.append({"iteration": step, "validation_loss": val_loss,
                                       "validation_pre_update_loss": val_pre})
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {name: p.detach().cpu().clone() for name, p in model.state_dict().items()}
                best_step = step
            train_text = (f"train pre {history[-1]['pre_update_loss']:.4f} post {history[-1]['loss']:.4f} | "
                          if history and history[-1]["iteration"] == step else "")
            elapsed = time.perf_counter() - wall_start
            remaining = elapsed / step * (last - step)
            print(f"{config['spec']} seed {config['seed']} | {step}/{last} | {train_text}"
                  f"validation pre {val_pre:.4f} post {val_loss:.4f} | "
                  f"{timed_seconds / max(step - 1, 1) * 1e3:.2f} ms/it | "
                  f"{_clock(elapsed)} transcurrido, ~{_clock(remaining)} restante", flush=True)
            start = time.perf_counter()
    checkpoint = {"last": model.state_dict(), "best": best_state, "best_iteration": best_step}
    performance = {"seconds_per_iteration": timed_seconds / (last - 1),
                   "timed_iterations": last - 1,
                   "training_wall_seconds": time.perf_counter() - wall_start, **peak_memory(device)}
    return model, checkpoint, {"training_curve": history, "validation_curve": validation_history,
                               "best_iteration": best_step, "performance": performance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, choices=SPECS)
    parser.add_argument("--seed", type=int, help="semilla de la spec (por defecto, la primera de configs/<SPEC>.yaml)")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config(args.spec)
    if args.seed is None:
        args.seed = config["seeds"][0]
    if args.seed not in config["seeds"]:
        parser.error(f"Elegir una semilla de la spec: {config['seeds']}")
    config.update(seed=args.seed, smoke=args.smoke, validation_seed=1235)
    if args.smoke:
        config["training"]["iterations"] = 4
        config["evaluation"]["tasks"] = 8
    path = run_folder(args.spec, args.seed, args.smoke)
    if path.exists() and not args.smoke:
        parser.error(f"La corrida ya existe en {path}.")
    device = get_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The log lives next to the run while it trains; if the run fails, seed<N>.log stays there.
    log_path = path.parent / f"seed{args.seed}.log"
    if log_path.exists():  # Log of an earlier failed attempt: keep it as evidence.
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(log_path.stat().st_mtime))
        log_path.rename(path.parent / f"seed{args.seed}_fallida_{stamp}.log")
    with log_to_file(log_path):
        print(f"{args.spec} seed {args.seed} | device {device} | {config['training']['iterations']} iterations",
              flush=True)
        model, metrics = run_and_publish(args, config, path, device)
        # The trained model is already on disk: if evaluation fails, rerun only
        # scripts/eval_sinusoid.py, without training again.
        print("Evaluando el último modelo...", flush=True)
        errors, example = evaluate(model, config, device)
        metrics["evaluation_config"] = config["evaluation"]
        save_evaluation(path, metrics, errors, example)
    log_path.replace(path / "train.log")
    print(path)


def run_and_publish(args, config, path, device):
    """Train, then publish config, env, model and training metrics atomically."""
    with TemporaryDirectory(dir=path.parent) as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        save_json(run / "env.json", environment(device))
        model, checkpoint, metrics = train(config, device)
        torch.save(checkpoint, run / "model.pt")
        # Report the final, fixed-budget iterate for all methods.
        metrics["checkpoint"] = "last"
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
    return model, metrics


if __name__ == "__main__":
    main()
