"""Run the Omniglot queue unattended, or measure how long each configuration would take.

Queue: the configurations run one after the other, from the cheapest to the most expensive. A run
that already finished is skipped and one that was cut resumes from its checkpoint, so after a Colab
disconnection the same command continues where it stopped. An error in one configuration is logged
and the queue goes on with the next one.

--calibrar N: N iterations of each configuration, nothing saved; prints ms per iteration (without the
first 20, CUDA start-up), peak memory and the estimated hours for the full run.
"""

import argparse
import copy
import time
import traceback
from pathlib import Path

import torch

from maml.common import get_device, load_config, log_to_file
from run_omniglot import TIMING_WARMUP, finished, prepare, run, train

QUEUE = ("O1-5w1s", "O1-5w1s-fc", "O1-5w5s", "O1-5w5s-fc", "O1-20w1s", "O1-20w5s")


def calibrate(specs, data, device, iterations):
    rows = []
    dataset = splits = None
    for spec in specs:
        config = load_config(spec)
        config.update(seed=config["seeds"][0], smoke=False)
        if dataset is None:
            dataset, splits = prepare(config, data, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        start = time.perf_counter()
        _, metrics = train(copy.deepcopy(config), device, dataset, splits, run_dir=None, stop_at=iterations)
        seconds = metrics["performance"]["seconds_per_iteration"]
        memory = metrics["performance"].get("cuda_peak_allocated_bytes",
                                            metrics["performance"].get("process_peak_rss_bytes"))
        hours = seconds * config["training"]["iterations"] / 3600
        rows.append((spec, seconds * 1e3, memory / 2**30, hours))
        print(f"{spec}: {seconds * 1e3:.1f} ms/it | memoria pico {memory / 2**30:.2f} GiB | "
              f"~{hours:.2f} h para {config['training']['iterations']} iteraciones "
              f"(calibración: {time.perf_counter() - start:.0f} s)", flush=True)
    total = sum(r[3] for r in rows)
    print("\nResumen de la calibración (sin contar la evaluación, que tarda minutos):")
    acumulado = 0.0
    for spec, ms, gib, hours in rows:
        acumulado += hours
        print(f"  {spec:12s} {ms:8.1f} ms/it {gib:6.2f} GiB {hours:6.2f} h   (acumulado {acumulado:6.2f} h)")
    print(f"  Total de la cola: ~{total:.2f} h")


def queue(specs, out, data, device):
    status = {}
    for spec in specs:
        path = out / spec / "seed0"
        if finished(path):
            status[spec] = "ya estaba terminada"
            print(f"{spec}: ya terminada, se saltea.", flush=True)
            continue
        print(f"\n===== {spec} ({time.strftime('%H:%M:%S')}) =====", flush=True)
        try:
            run(spec, 0, out, data, device)
            status[spec] = "terminada"
        except Exception:  # keep going: one failed configuration must not waste the night
            traceback.print_exc()
            status[spec] = "FALLÓ (ver su train.log)"
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print("\nEstado de la cola:")
    for spec, text in status.items():
        print(f"  {spec:12s} {text}")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results") / "04_omniglot")
    parser.add_argument("--data", type=Path, default=Path("data/omniglot28.npz"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--specs", nargs="+", default=list(QUEUE), choices=QUEUE)
    parser.add_argument("--calibrar", type=int, metavar="ITERACIONES",
                        help="Medir el tiempo con esta cantidad de iteraciones por configuración.")
    args = parser.parse_args()
    device = get_device(args.device)
    if args.calibrar:
        if args.calibrar <= TIMING_WARMUP:
            parser.error(f"--calibrar necesita más de {TIMING_WARMUP} iteraciones")
        calibrate(args.specs, args.data, device, args.calibrar)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with log_to_file(args.out / "cola_omniglot.log", append=True):
        queue(args.specs, args.out, args.data, device)


if __name__ == "__main__":
    main()
