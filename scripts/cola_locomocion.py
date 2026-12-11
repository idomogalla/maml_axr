"""Run the locomotion queue unattended, or measure how long each configuration would take.

Queue (the most informative first, it can be cut after any line):
  1. L1-CD-* and L2-CD-*, seed 0 (Table 5, the only printed number)
  2. L1-CV-* and L2-CV-*, seed 0
  3. L1-AV-* and L2-AV-*, seed 0
  4. L1-AD-* and L2-AD-*, seed 0 (the most expensive)
  5. L1-CD-* and L2-CD-*, seeds 1 and 2
Inside each task: ORACLE, PRE, MAML, then RANDOM (no training, evaluation only).
A finished run (metrics.json with the evaluation) is skipped and a cut one resumes from its checkpoint, so
after a Colab disconnection the same command continues where it stopped. An error in one configuration is
logged and the queue goes on. At the end: scripts/eval_locomocion.py on the output folder.

--calibrar N: N iterations of the MAML, PRE and ORACLE configurations of each task (nothing saved);
prints s/it, transitions per second, peak GPU memory and the estimated hours of the whole queue.
"""

import argparse
import copy
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

from maml.common import get_device, load_config, log_to_file
from maml.maml_loco import Trainer, make_sampler
from run_locomocion import default_out, finished, prepare_config, run

TASK_ORDER = ("CD", "CV", "AV", "AD")
METHOD_ORDER = ("ORACLE", "PRE", "MAML", "RANDOM")


def default_queue():
    items = []
    for task in TASK_ORDER:
        for family in ("L1", "L2"):
            items += [(f"{family}-{task}-{m}", 0) for m in METHOD_ORDER]
    for seed in (1, 2):
        for family in ("L1", "L2"):
            items += [(f"{family}-CD-{m}", seed) for m in METHOD_ORDER]
    return items


def measure(spec, device, iterations, workers, policy_device=None):
    """Train `iterations` iterations without saving; mean of the rows after the first (start-up)."""
    config = prepare_config(spec, load_config(spec)["seeds"][0], smoke=False)
    sampler = make_sampler(config, policy_device or device, workers)
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        trainer = Trainer(copy.deepcopy(config), device, sampler, checkpoint=None)
        trainer.run(stop_at=iterations)
        perf = trainer.performance()
    finally:
        sampler.close()
    rows = trainer.state["history"][1:] or trainer.state["history"]
    mean = {k: sum(r[k] for r in rows) / len(rows)
            for k in ("seconds", "sample_seconds", "policy_seconds", "physics_wait_seconds", "trpo_seconds")}
    return config, mean, perf


def calibrate(items, device, iterations, workers, policy_device=None):
    print(f"Calibración: {os.cpu_count()} núcleos de CPU | device {device}"
          + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "")
          + (f" | política {policy_device}" if policy_device is not None else ""), flush=True)
    rows, total = [], 0.0
    specs = list(dict.fromkeys(spec for spec, _ in items if not spec.endswith("RANDOM")))
    for spec in specs:
        start = time.perf_counter()
        config, mean, perf = measure(spec, device, iterations, workers, policy_device)
        hours = mean["seconds"] * config["training"]["iterations"] / 3600
        runs = sum(1 for s, _ in items if s == spec)
        total += hours * runs
        memory = perf.get("cuda_peak_allocated_bytes")
        rows.append((spec, mean["seconds"], hours, runs))
        print(f"{spec}: {mean['seconds']:.2f} s/it (muestreo {mean['sample_seconds']:.2f}: política "
              f"{mean['policy_seconds']:.2f}, esperando la física {mean['physics_wait_seconds']:.2f}; TRPO "
              f"{mean['trpo_seconds']:.2f}) | {perf['transitions_per_second']:.0f} trans./s | {perf['workers']} procesos | "
              f"memoria GPU pico {'-' if memory is None else f'{memory / 2**30:.2f} GiB'} | ~{hours:.2f} h por corrida "
              f"x {runs} (calibración: {time.perf_counter() - start:.0f} s)", flush=True)
    print()
    print("Resumen (sin la evaluación, que suma ~5-10% más):")
    acumulado = 0.0
    for spec, seconds, hours, runs in rows:
        acumulado += hours * runs
        print(f"  {spec:15s} {seconds:7.2f} s/it {hours:7.2f} h x {runs}   (acumulado {acumulado:7.2f} h)")
    print(f"  Total de la cola: ~{total:.1f} h")
    print("  Nota: si 'esperando la física' domina s/it y el total queda alto, comvel: subtree acelera la física ~1.5-1.9x.")
    if device.type == "cuda" and specs:
        # with batches of 800 robots the sampling policy may be faster on the CPU
        spec = next((s for s in specs if s.endswith("MAML")), specs[0])
        _, pol_cpu, _ = measure(spec, device, iterations, workers, policy_device=torch.device("cpu"))
        _, pol_gpu, _ = measure(spec, device, iterations, workers, policy_device=device)
        print()
        print(f"Política de muestreo en CPU vs GPU (TRPO en GPU, {spec}): "
              f"política CPU {pol_cpu['seconds']:.2f} s/it (muestreo {pol_cpu['sample_seconds']:.2f}, "
              f"política {pol_cpu['policy_seconds']:.2f}, TRPO {pol_cpu['trpo_seconds']:.2f}) | "
              f"política GPU {pol_gpu['seconds']:.2f} s/it (muestreo {pol_gpu['sample_seconds']:.2f}, "
              f"política {pol_gpu['policy_seconds']:.2f}, TRPO {pol_gpu['trpo_seconds']:.2f}). "
              f"Si política CPU fuera más rápida: --politica-cpu en la cola.")


def queue(items, out, device, workers, policy_device=None):
    status = {}
    for spec, seed in items:
        name = f"{spec} seed {seed}"
        if finished(Path(out) / spec / f"seed{seed}"):
            status[name] = "ya estaba terminada"
            print(f"{name}: ya terminada, se saltea.", flush=True)
            continue
        print(f"\n===== {name} ({time.strftime('%Y-%m-%d %H:%M:%S')}) =====", flush=True)
        try:
            run(spec, seed, out, device, workers, policy_device=policy_device)
            status[name] = "terminada"
        except Exception:  # keep going: one failed configuration must not waste the session
            traceback.print_exc()
            status[name] = "FALLÓ (ver su train.log)"
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print("\nEstado de la cola:")
    for name, text in status.items():
        print(f"  {name:22s} {text}")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="Carpeta de salida (por defecto results/06_locomocion).")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--politica-cpu", action="store_true",
                        help="evaluar la política de muestreo en CPU mientras TRPO corre en --device")
    parser.add_argument("--workers", type=int, help="procesos de física (por defecto: núcleos - 1)")
    parser.add_argument("--specs", nargs="+", help="solo estas configuraciones (semilla 0, o --semillas)")
    parser.add_argument("--semillas", nargs="+", type=int)
    parser.add_argument("--calibrar", type=int, metavar="ITERACIONES",
                        help="medir el tiempo con esta cantidad de iteraciones por configuración")
    parser.add_argument("--smoke", action="store_true", help="la cola completa en miniatura (CPU)")
    parser.add_argument("--sin-evaluacion", action="store_true", help="no correr eval_locomocion.py al final")
    args = parser.parse_args()
    device = get_device(args.device)
    policy_device = torch.device("cpu") if args.politica_cpu else None
    items = default_queue()
    if args.specs:
        seeds = args.semillas or [0]
        items = [(s, seed) for s in args.specs for seed in seeds]
    elif args.semillas:
        items = [(s, seed) for s, seed in items if seed in args.semillas]
    if args.calibrar:
        if args.calibrar < 2:
            parser.error("--calibrar necesita al menos 2 iteraciones (la primera no se cuenta)")
        calibrate(items, device, args.calibrar, args.workers, policy_device)
        return
    if args.smoke:
        items = [(s, 0) for s, seed in items if seed == 0]
        out = default_out(True) if args.out is None else args.out / "smoke"
        for spec, seed in items:
            run(spec, seed, out, device, args.workers, smoke=True, policy_device=policy_device)
    else:
        out = default_out(False) if args.out is None else args.out
        out.mkdir(parents=True, exist_ok=True)
        with log_to_file(out / "cola_locomocion.log", append=True):
            queue(items, out, device, args.workers, policy_device)
    if not args.sin_evaluacion:
        command = [sys.executable, str(Path(__file__).with_name("eval_locomocion.py")), "--results", str(out)]
        if args.smoke:
            command.append("--smoke")
        subprocess.run(command, check=False)


if __name__ == "__main__":
    main()
