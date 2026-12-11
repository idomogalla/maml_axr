"""Time a few full-size meta-iterations of a Nav2D spec on CPU and on GPU.

    uv run python scripts/medir_device_nav2d.py [--spec N1-MAML] [--iteraciones 5]

Diagnostic, not a run: prints seconds per iteration and writes them to
results/diagnosticos/medir_device_nav2d/<spec>.json (outside git). Use it to choose --device for the runs.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from maml.common import environment, get_device, load_config
from maml.maml_rl import train


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", default="N1-MAML")
    parser.add_argument("--iteraciones", type=int, default=5)
    args = parser.parse_args()
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    out = {"spec": args.spec, "iteraciones": args.iteraciones, "por_dispositivo": {}}
    for name in devices:
        config = load_config(args.spec)
        config["training"]["iterations"] = args.iteraciones
        device = get_device(name)
        start = time.perf_counter()
        outcome = train(config, device, 0)
        seconds = [r["seconds"] for r in outcome["history"]]
        steady = seconds[1:] if len(seconds) > 1 else seconds  # the first one includes warm-up
        out["por_dispositivo"][name] = {"segundos_por_iteracion": sum(steady) / len(steady),
                                        "total": time.perf_counter() - start,
                                        "hilos_cpu": torch.get_num_threads(), "env": environment(device)}
        iterations = config["training"].get("iterations")
        full = load_config(args.spec)["training"]["iterations"]
        per = out["por_dispositivo"][name]["segundos_por_iteracion"]
        print(f"{name}: {per:.2f} s por iteración -> {per * full / 60:.1f} min para {full} iteraciones "
              f"(medido con {iterations})", flush=True)
    folder = Path("results") / "diagnosticos" / "medir_device_nav2d"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{args.spec}.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
