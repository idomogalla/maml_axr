"""Experiment E1: time and peak memory of MAML vs FOMAML, one isolated subprocess per case.

    uv run python scripts/medir_costo_e1.py [--dispositivos cuda [cpu]] [--smoke]

Cases (spec, inner steps): sinusoids S1-MAML / S1-FOMAML with 1 (replica) and 5 inner steps [NUESTRO];
Nav2D N1-MAML / N1-FOMAML with 1 inner step (maml_rl.train_maml only implements one). Each case runs in a
new child process (`--worker`), so the CUDA allocator and the process peak working set start clean.

Budget: sinusoids 200 iterations, the first 20 discarded; Nav2D 10 iterations, the first discarded
(smoke: 12/2 and 3/1, on the CPU). The trained networks are thrown away: this only measures cost.

Output: results/03_experimentos/E1/costo/ (smoke: results/smoke/03_experimentos/E1/costo/):
costo.json, env.json, medir_costo.log.
"""

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from maml.common import environment, get_device, load_config, log_to_file, peak_memory, save_json, set_seed

SINUSOID_CASES = [("S1-MAML", 1), ("S1-FOMAML", 1), ("S1-MAML", 5), ("S1-FOMAML", 5)]
NAV2D_CASES = [("N1-MAML", 1), ("N1-FOMAML", 1)]
BUDGET = {"sinusoides": (200, 20), "nav2d": (10, 1)}  # (iterations, discarded warm-up iterations)
SMOKE_BUDGET = {"sinusoides": (12, 2), "nav2d": (3, 1)}
SEED = 0
MIB = 2 ** 20


def output_folder(smoke):
    return Path("results") / ("smoke" if smoke else "") / "03_experimentos" / "E1" / "costo"


# ------------------------------------------------------------------------------------------- workers


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_sinusoid(spec, inner_steps, device, iterations):
    """Dedicated loop over maml.sinusoid (run_sinusoid.train keeps no per-iteration times)."""
    from maml.sinusoid import build_model, sample_tasks, training_loss

    config = load_config(spec)
    config["training"]["inner_steps"] = inner_steps
    settings = config["training"]
    set_seed(SEED)
    model = build_model(config["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    generator = torch.Generator().manual_seed(SEED)  # CPU generator, as run_sinusoid.py
    points = settings["support_points"] + settings["query_points"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    seconds = []
    for _ in range(iterations):
        start = time.perf_counter()
        batch = sample_tasks(config["task"], settings["tasks"], points, generator).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = training_loss(model, config, batch)
        loss.backward()
        optimizer.step()
        _sync(device)  # per-step synchronization: the time is the GPU work, not the launch
        seconds.append(time.perf_counter() - start)
    return seconds, {"final_loss": float(loss.detach())}


def measure_nav2d(spec, inner_steps, device, iterations):
    """maml_rl.train with the iteration budget cut (the training loop of the replica, unchanged)."""
    from maml.maml_rl import train

    config = load_config(spec)
    assert config["training"]["inner_steps"] == inner_steps == 1
    config["training"]["iterations"] = iterations
    set_seed(SEED)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    outcome = train(config, device, SEED)
    history = outcome["history"]
    return [r["seconds"] for r in history], {
        "trpo_rejections": int(sum(r.get("rejected", False) for r in history)),
        "backtracks": [r.get("backtracks") for r in history]}


def worker(args):
    device = torch.device(args.device)
    domain = "sinusoides" if args.spec.startswith("S1") else "nav2d"
    if device.type == "cpu" and domain == "sinusoides":
        torch.set_num_threads(1)  # as run_sinusoid.py:109
    iterations, discard = (SMOKE_BUDGET if args.smoke else BUDGET)[domain]
    measure = measure_sinusoid if domain == "sinusoides" else measure_nav2d
    seconds, extra = measure(args.spec, args.inner_steps, device, iterations)
    measured = np.array(seconds[discard:])
    memory = peak_memory(device)
    memory_bytes = next(iter(memory.values()))
    result = {"dominio": domain, "spec": args.spec, "pasos_internos": args.inner_steps, "device": str(device),
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "torch_threads": torch.get_num_threads(), "iteraciones": iterations, "descartadas": discard,
              "s_por_it_media": float(measured.mean()),
              "s_por_it_desvio": float(measured.std(ddof=1)) if len(measured) > 1 else 0.0,
              "s_por_it": [float(s) for s in seconds], "memoria": memory,
              "memoria_clave": next(iter(memory)), "memoria_pico_mib": memory_bytes / MIB, **extra}
    Path(args.salida).write_text(json.dumps(result), encoding="utf-8")


# -------------------------------------------------------------------------------------- orchestrator


def run_case(spec, inner_steps, device, smoke, tmp):
    out = Path(tmp) / f"{spec}_{inner_steps}_{device}.json"
    command = [sys.executable, __file__, "--worker", "--spec", spec, "--inner-steps", str(inner_steps),
               "--device", device, "--salida", str(out)] + (["--smoke"] if smoke else [])
    print(f"-> {spec}, {inner_steps} paso(s) interno(s), {device} (subproceso nuevo)", flush=True)
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode != 0:
        print(done.stdout + done.stderr, flush=True)
        raise RuntimeError(f"Falló el caso {spec} / {inner_steps} / {device}")
    return json.loads(out.read_text(encoding="utf-8"))


def ratios(cases):
    """FOMAML / MAML for every (domain, inner steps, device) pair present."""
    out = []
    for case in cases:
        if "FOMAML" not in case["spec"]:
            continue
        pair = next((c for c in cases if c["spec"] == case["spec"].replace("FOMAML", "MAML")
                     and c["pasos_internos"] == case["pasos_internos"] and c["device"] == case["device"]), None)
        if pair is None:
            continue
        out.append({"dominio": case["dominio"], "pasos_internos": case["pasos_internos"], "device": case["device"],
                    "tiempo_fomaml_sobre_maml": case["s_por_it_media"] / pair["s_por_it_media"],
                    "velocidad_maml_sobre_fomaml": pair["s_por_it_media"] / case["s_por_it_media"],
                    "memoria_fomaml_sobre_maml": case["memoria_pico_mib"] / pair["memoria_pico_mib"]})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dispositivos", nargs="+", choices=("cuda", "cpu"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--spec", help=argparse.SUPPRESS)
    parser.add_argument("--inner-steps", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--device", help=argparse.SUPPRESS)
    parser.add_argument("--salida", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args)
    devices = args.dispositivos or (["cpu"] if args.smoke else [get_device().type])
    if "cuda" in devices and not torch.cuda.is_available():
        parser.error("No hay CUDA en esta PC: usar --dispositivos cpu (o --smoke).")
    out = output_folder(args.smoke)
    out.mkdir(parents=True, exist_ok=True)
    with log_to_file(out / "medir_costo.log"):
        budget = SMOKE_BUDGET if args.smoke else BUDGET
        print(f"E1 costo | dispositivos {devices} | presupuesto {budget}", flush=True)
        cases = []
        with TemporaryDirectory() as tmp:
            for device in devices:
                for spec, steps in SINUSOID_CASES + NAV2D_CASES:
                    case = run_case(spec, steps, device, args.smoke, tmp)
                    cases.append(case)
                    print(f"   {case['s_por_it_media'] * 1e3:9.3f} ± {case['s_por_it_desvio'] * 1e3:.3f} ms/it | "
                          f"memoria pico {case['memoria_pico_mib']:.2f} MiB ({case['memoria_clave']})"
                          + (f" | rechazos TRPO {case['trpo_rejections']}" if "trpo_rejections" in case else ""),
                          flush=True)
        summary = ratios(cases)
        for r in summary:
            print(f"FOMAML / MAML ({r['dominio']}, {r['pasos_internos']} paso(s), {r['device']}): tiempo "
                  f"{r['tiempo_fomaml_sobre_maml']:.3f} (MAML {r['velocidad_maml_sobre_fomaml']:.2f}x más lento), "
                  f"memoria {r['memoria_fomaml_sobre_maml']:.3f}", flush=True)
        save_json(out / "costo.json", {"smoke": args.smoke, "semilla": SEED, "presupuesto": copy.deepcopy(budget),
                                       "casos": cases, "cocientes": summary})
        save_json(out / "env.json", environment(torch.device(devices[0])))
    print(out)


if __name__ == "__main__":
    main()
