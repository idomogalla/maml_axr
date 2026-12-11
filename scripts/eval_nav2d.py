"""Tables and figures of the 2D navigation replication from the runs in results/02_nav2d/ (does not train or re-evaluate).

    uv run python scripts/eval_nav2d.py [--specs N1-MAML N2-MAML ...] [--smoke]

Output in figures/02_nav2d/ (smoke: figures/smoke/02_nav2d/): tab_n1.{csv,tex}, n1_resumen.json,
n1_vs_paper.csv (R1), n1_vs_datos_publicados.csv (R3) and the figures
To re-evaluate a model: scripts/run_nav2d.py --spec <SPEC> --seed <N> --solo-evaluar.
"""

import argparse
import json
from pathlib import Path

from maml.common import log_to_file
from maml.nav2d_report import write_report

SPECS = ["N1-MAML", "N1-FOMAML", "N1-MAML-ADAM", "N1-PRE", "N1-RANDOM", "N1-ORACLE",
         "N2-MAML", "N2-PRE", "N2-RANDOM", "N2-ORACLE"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--specs", nargs="+", default=SPECS, choices=SPECS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = Path("results") / ("smoke" if args.smoke else "") / "02_nav2d"
    out = Path("figures") / ("smoke" if args.smoke else "") / "02_nav2d"
    out.mkdir(parents=True, exist_ok=True)
    seeds = [0] if args.smoke else [0, 1, 2]
    with log_to_file(out / "eval.log"):
        summary = write_report(root, out, args.specs, seeds)
        print("Tabla 4 (MAML): " + " / ".join(f"{v:.2f}" for v in summary["tabla4"]["MAML"]))
        for method, means in summary["datos_publicados_medias"].items():
            print(f"Datos publicados {method:<7}: " + " / ".join(f"{v:.2f}" for v in means))
        for spec, runs in summary["corridas"].items():
            for run in runs:
                line = " / ".join(f"{m:.3f} ± {c:.3f}" for m, c in zip(run["media_por_paso"], run["ic95"]))
                print(f"{spec:<13} semilla {run['semilla']} ({run['modelo_evaluado']}): {line}")
                if spec.startswith("N1"):
                    other = " / ".join(f"{m:.3f}" for m in run["media_por_paso_otra_recompensa"])
                    print(f"{'':<13}   mismas trayectorias con -dist: {other}")
        missing = [s for s in args.specs if s not in summary["corridas"]]
        if missing:
            print("Sin corridas: " + ", ".join(missing))
        print(json.dumps({"salida": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
