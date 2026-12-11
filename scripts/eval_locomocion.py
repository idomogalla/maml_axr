"""Tables and figures of the locomotion experiments from the runs in results/06_locomocion/ (does not train or re-evaluate).

    uv run python scripts/eval_locomocion.py [--results DIR] [--smoke]

Output in figures/06_locomocion/ (smoke: figures/smoke/06_locomocion/): tab_l.{csv,tex}, l_resumen.json,
l_vs_tabla5.csv (R1), l_vs_datos_publicados.csv (R2), l_random_epigrafe.csv (R3), the R4 claims and
the P1/P3 variants inside l_resumen.json, fig_l1_retorno_pasos_pytorch, fig_l2_retorno_pasos_pytorch,
fig_l_retorno_pasos_datos_publicados, fig_l_meta_entrenamiento_pytorch and eval_locomocion.log.
"""

import argparse
from pathlib import Path

from maml.common import log_to_file
from maml.loco_report import write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, help="carpeta de las corridas (por defecto results/06_locomocion)")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = args.results or Path("results") / ("smoke" if args.smoke else "") / "06_locomocion"
    out = Path("figures") / ("smoke" if args.smoke else "") / "06_locomocion"
    out.mkdir(parents=True, exist_ok=True)
    with log_to_file(out / "eval_locomocion.log"):
        summary = write_report(root, out)
        print("Tabla 5 (MAML): " + " / ".join(f"{v:.2f}" for v in summary["tabla5"]["MAML"]))
        for row in summary["tabla"]:
            values = " / ".join(f"{v:.2f}" for v in row["valores"])
            print(f"  {row['fila']}: {values}")
        for spec, runs in sorted(summary["corridas"].items()):
            for run in runs:
                line = " / ".join(f"{m:.2f}" for m in run["media_por_paso"])
                print(f"{spec:<16} semilla {run['semilla']} ({run['modelo_evaluado']}): {line}")
        print(f"Salida: {out}")


if __name__ == "__main__":
    main()
