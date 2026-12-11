"""Stability diagnosis of test-time adaptation.

Evaluates a model with more gradient steps than the protocol (default 40) under both protocols and
records, per task, whether the MSE goes up between steps or overflows. The model comes from a
finished run (--corrida results/01_sinusoides/S1-MAML/seed0) or is trained here for a few iterations (--entrenar).

Everything goes to results/diagnosticos/<name>/: diagnostico.log, errors.npz (every task × step),
metrics.json (stability summaries and worst tasks) and config.yaml.
"""

import argparse
import copy
from pathlib import Path

import torch
import yaml

from maml.common import environment, get_device, load_config, log_to_file, save_json
from maml.sinusoid import build_model
from maml.sinusoid_eval import evaluate, save_evaluation
from run_sinusoid import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--corrida", type=Path, help="Carpeta de una corrida terminada (con model.pt).")
    source.add_argument("--entrenar", type=int, metavar="ITERACIONES",
                        help="Entrenar acá esta cantidad de iteraciones (diagnóstico corto).")
    parser.add_argument("--spec", default="S1-MAML", choices=("S1-MAML", "S1-FOMAML", "S1-PRE"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pasos", type=int, default=40)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    device = get_device(args.device)

    if args.corrida:
        config = yaml.safe_load((args.corrida / "config.yaml").read_text(encoding="utf-8"))
        name = f"{config['spec']}_seed{config['seed']}_{config['training']['iterations']}it"
    else:
        config = load_config(args.spec)
        config.update(seed=args.seed, smoke=False, validation_seed=1235)
        config["training"]["iterations"] = args.entrenar
        name = f"{args.spec}_seed{args.seed}_{args.entrenar}it"
    name += f"_{args.pasos}pasos"
    out = Path("results") / "diagnosticos" / name
    out.mkdir(parents=True, exist_ok=True)

    with log_to_file(out / "diagnostico.log"):
        print(f"Diagnóstico de estabilidad: {name} | device {device}", flush=True)
        if args.corrida:
            model = build_model(config["model"]).to(device)
            state = torch.load(args.corrida / "model.pt", map_location=device, weights_only=True)
            model.load_state_dict(state["last"])
            metrics = {"source": str(args.corrida)}
        else:
            model, checkpoint, metrics = train(config, device)
            torch.save(checkpoint, out / "model.pt")
        evaluation_config = copy.deepcopy(config)
        evaluation_config["evaluation"]["steps"] = args.pasos
        (out / "config.yaml").write_text(yaml.safe_dump(evaluation_config, sort_keys=False), encoding="utf-8")
        save_json(out / "env.json", environment(device))
        evaluation, qualitative = evaluate(model, evaluation_config, device)
        save_evaluation(out, metrics, evaluation, qualitative)
    print(out)


if __name__ == "__main__":
    main()
