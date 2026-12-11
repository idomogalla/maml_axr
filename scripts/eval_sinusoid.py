"""Collect S1 evaluations (cached per run, or recomputed from checkpoints) and export figures and tables.

Each run folder keeps errors.npz (MSE per test task, step and K) and the qualitative examples in
metrics.json. By default they are reused, so this script only rebuilds the summary and the figures.
"""

import argparse
import json
from pathlib import Path

import torch
import yaml

from maml.common import get_device, load_config, log_to_file
from maml.sinusoid import build_model
from maml.sinusoid_eval import evaluate, evaluate_qualitative, load_evaluation, save_evaluation, save_qualitative
from maml.sinusoid_report import METHODS, TABLE2, TABLE2_STEPS, official_code_runs, write_report

LEVELS = {"R": "réplica (evidencia exacta del paper)",
          "P": "propio (no está en el paper)"}


def print_summary(report):
    for protocol, summary in report["protocolos"].items():
        print(f"\n[{protocol}] MSE con K = 5: media, o diverge si alguna semilla tiene tareas con MSE > 100 o infinito (mediana) [tareas no finitas]; Tabla 2 del paper entre llaves")
        print(f"{'método':<14}" + "".join(f"{f'{s} paso' + ('s' if s > 1 else ''):>30}" for s in TABLE2_STEPS))
        for spec, method in summary.items():
            curve = method["mse"][5]
            tasks = curve["tasks"]
            paper = TABLE2.get(spec)
            cells = [("diverge" if any(part["diverging"][s] for part in curve["per_seed"]) else f"{tasks['mean'][s]:.3f}")
                     + f" ({tasks['median'][s]:.3f}) [{tasks['non_finite'][s]}]"
                     + (f" {{{paper[i]:.2f}}}" if paper else "") for i, s in enumerate(TABLE2_STEPS)]
            print(f"{METHODS[spec][0]:<14}" + "".join(f"{c:>30}" for c in cells))
            for seed, part in zip(method["seeds"], curve["per_seed"], strict=True):
                margin = part.get("ci95") or [h - m for h, m in zip(part["ci95_high"], part["mean"], strict=True)]
                cells = [f"diverge ({part['diverging'][s]}/{part['n']})" if part["diverging"][s]
                         else f"{part['mean'][s]:.3f} ± {margin[s]:.3f}" for s in TABLE2_STEPS]
                print(f"{'  semilla ' + str(seed):<14}" + "".join(f"{c:>30}" for c in cells))
        for spec, method in summary.items():
            for k, curve in method["mse"].items():
                for seed, st in zip(method["seeds"], curve.get("stability_by_seed", [])):
                    if st["tasks_with_increase"] or st["tasks_non_finite"]:
                        print(f"   {METHODS[spec][0]} K = {k} semilla {seed}: {st['tasks_with_increase']} tareas "
                              f"con subida > 10%, {st['tasks_rebound_2x']} rebote > 2x, "
                              f"{st['tasks_non_finite']} no finitas")
    for spec, method in report["methods"].items():
        print(f"{METHODS[spec][0]}: {method['mean_seconds_per_iteration'] * 1e3:.2f} ms por iteración")
    if report.get("codigo_oficial"):
        print("\nCodigo oficial (Docker, TF1) / nuestra traduccion {paper}, protocolo oficial, pasos 1, 5 y 10; "
              "diverge (a/b): a de b corridas o semillas con alguna tarea de MSE > 100 o infinito")
        for name, item in report["codigo_oficial"].items():
            spec, k = name.split(" K=")
            paper = TABLE2.get(spec) if k == "5" else None
            show = lambda value, runs_bad, total: (f"diverge ({runs_bad}/{total})" if runs_bad else f"{value:.3f}")
            cells = [show(item["codigo_oficial"][s], item["diverge_oficial"][s], item["corridas_oficiales"]) + " / "
                     + show(item["nuestro"][s], item["diverge_nuestro"][s], 3)
                     + (f" {{{paper[i]:.2f}}}" if paper else "") for i, s in enumerate(TABLE2_STEPS)]
            print(f"   {name:<16}" + "".join(f"{c:>38}" for c in cells)
                  + f"   ({item['corridas_oficiales']} corridas oficiales)")
    for protocol, items in report.get("comparacion", {}).items():
        print(f"\nComparación con el paper [{protocol}] (solo números; no hay aprobado/desaprobado, D5)")
        for name, item in sorted(items.items()):
            print(f"   {name} ({LEVELS[name[0]]}): {item.get('claim') or item.get('source') or item.get('status', '')}")
            for row in item.get("steps", []):  # R1, R2: Table 2
                seeds = ", ".join(
                    f"s{s['seed']} diverge ({s['diverging_tasks']}/{s['n']} tareas; mediana {s['median']:.3f})"
                    if s["diverging_tasks"] else
                    f"s{s['seed']} {s['mse']:.3f}±{s['ci95']:.3f}" + (" (paper dentro del IC)" if s["paper_inside_ci"] else "")
                    for s in row["seeds"])
                ours = ("diverge en alguna semilla" if row["ours_seed_mean"] is None
                        else f"{row['ours_seed_mean']:.3f} (x{row['ratio']:.2f})")
                print(f"      paso {row['step']:>2}: paper {row['paper']:.2f} | nuestro {ours} | {seeds}")
            for k, words in item.get("adjacent_verdict", {}).items():  # R3
                steps = " ".join(f"{i + 1}-{i + 2}:{w}" for i, w in enumerate(words))
                medians = " ".join(f"{m:.3f}" for m in item["median_by_step"][k][1:])
                print(f"      K = {k}, cambio de la media entre pasos (IC 95% emparejado): {steps}")
                print(f"      K = {k}, mediana por tarea, pasos 1 a 10: {medians}")
            for change in item.get("steps_where_order_differs", []):  # R4
                print(f"      orden distinto en K = {change['k']}, paso {change['step']}")
            if "time_ratio_fo_to_maml" in item and item["time_ratio_fo_to_maml"] is not None:  # P1
                print(f"      tiempo FOMAML / MAML: {item['time_ratio_fo_to_maml']:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specs", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--reevaluar", action="store_true",
                        help="Recalcular el MSE desde model.pt aunque haya valores guardados.")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    seeds = sorted(set(args.seeds or ([0] if args.smoke else [0, 1, 2])))
    specs = list(dict.fromkeys(args.specs))
    root, figures = Path("results") / "01_sinusoides", Path("figures") / "01_sinusoides"
    if args.smoke:
        root, figures = root / "smoke", figures / "smoke"
    device = get_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    if set(specs) != METHODS.keys() or seeds != ([0] if args.smoke else [0, 1, 2]):
        figures /= "_".join(specs) + "_seeds" + "-".join(map(str, seeds))
    figures.mkdir(parents=True, exist_ok=True)
    # Append: re-evaluating never erases the log of an earlier evaluation.
    with log_to_file(figures / "eval.log", append=True):
        runs = collect(parser, args, specs, seeds, root, device)
        tf1 = official_code_runs(Path("results") / "01_sinusoides" / "oficial_tf1" / ("smoke" if args.smoke else ""))
        report = write_report(figures, runs, smoke=args.smoke, official_code=tf1)
        print_summary(report)
    print(figures)


def collect(parser, args, specs, seeds, root, device):
    runs = {}
    protocol = None
    for spec in specs:
        runs[spec] = []
        for seed in seeds:
            path = root / spec / f"seed{seed}"
            if not (path / "metrics.json").is_file():
                parser.error(f"Falta el entrenamiento de {spec}, semilla {seed}: {path}")
            config = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
            # The test protocol always comes from configs/<spec>.yaml (the current spec), not from the
            # run's config.yaml: a run trained before a change of the protocol (e.g. the oracle's test
            # step) is evaluated with the current one. Training is not affected.
            current = load_config(spec)["evaluation"]
            if args.smoke:  # run_sinusoid.py --smoke shrinks the grid test set; keep that size
                current["tasks"] = config["evaluation"]["tasks"]
            if config["evaluation"] != current:
                print(f"{path}: se evalúa con el protocolo actual de configs/{spec}.yaml "
                      f"(el de config.yaml era {config['evaluation']})", flush=True)
                config["evaluation"] = current
            settings = config["evaluation"].copy()
            settings["k"] = sorted(settings.pop("alpha_by_k"))
            if protocol is not None and protocol != (settings, config["task"]):
                parser.error(f"El protocolo de test de {path} difiere del resto.")
            protocol = settings, config["task"]
            metrics, evaluation, qualitative = load_evaluation(path)
            # Compare as JSON: metrics.json stores alpha_by_k with string keys ("5"), the YAML config
            # with int keys (5); compared raw they never match and every run was re-evaluated.
            as_json = lambda value: json.loads(json.dumps(value))
            def trained_model():
                model = build_model(config["model"]).to(device)
                state = torch.load(path / "model.pt", map_location=device, weights_only=True)
                model.load_state_dict(state["last"])
                return model

            if (evaluation is None or args.reevaluar
                    or as_json(metrics.get("evaluation_config", config["evaluation"])) != as_json(config["evaluation"])):
                print(f"Evaluando {path}", flush=True)
                evaluation, qualitative = evaluate(trained_model(), config, device)
                metrics["evaluation_config"] = config["evaluation"]
                save_evaluation(path, metrics, evaluation, qualitative)
            elif qualitative is None:
                # Only the qualitative examples are stale (QUALITATIVE_VERSION): errors.npz and every
                # number of the tables stay as they are; only metrics.json["qualitative"] is rewritten.
                print(f"Recalculando solo los ejemplos cualitativos de {path} ({device})", flush=True)
                qualitative = evaluate_qualitative(trained_model(), config, device)
                save_qualitative(path, metrics, qualitative)
            env = json.loads((path / "env.json").read_text(encoding="utf-8"))
            runs[spec].append({
                "seed": seed, "errors": evaluation["grilla"]["errors"],
                "errors_oficial": evaluation["oficial"]["errors"],
                "stability": {p: part["stability"] for p, part in evaluation.items()},
                "qualitative": qualitative,
                "training_curve": metrics["training_curve"], "validation_curve": metrics["validation_curve"],
                "performance": metrics["performance"],
                "hardware": (env["device"], env["gpu"], env.get("cpu")),
            })
    return runs


if __name__ == "__main__":
    main()
