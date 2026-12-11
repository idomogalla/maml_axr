"""Run the authors' own code (Repositorio Paper/maml-master/, TensorFlow 1.15) for S1 and E8, unchanged, in Docker.

This is the reference run of the replication: the official code with only the
flags the paper fixes. Nothing in Repositorio Paper/maml-master/ is edited; it is mounted read-only.

    uv run python scripts/run_oficial_tf1.py --spec S1-MAML --corrida 0          # train + test K = 5, 10, 20
    uv run python scripts/run_oficial_tf1.py --spec S1-MAML --corrida 0 --smoke  # 1 000 iterations

Flags, with their source:
- Training: the commands of main.py:4 (MAML), :7 (oracle) and :8 (pretrained), plus --update_lr=0.01
  (paper Sec. 5.1: "a fixed step size alpha = 0.01"; the code's default is 1e-3, main.py:52).
  S1-FOMAML adds --stop_grad=True (main.py:60); the paper does not report it on sinusoids.
- Test: --train=False with --update_batch_size=K --train_update_batch_size=10 --train_update_lr=0.01
  (main.py:69-70, 302-305: they rebuild the folder name of the trained model) and --update_lr = the
  test step of configs/<spec>.yaml (alpha_by_k: pretrained 0.01/0.02 from the figure legends; MAML,
  FOMAML and the oracle 0.01, the training alpha, because main.py test() adapts every model with the
  same update_lr and the paper gives no other value).
  If a model was tested with an older alpha_by_k, re-test it with --solo-test (training is unchanged).
- Each run gets its own --logdir: the folder name (exp_string, main.py:307-324) does not depend on the
  iterations nor on pretraining, so with the README commands MAML and the pretrained model would share
  a folder and, with resume=True (main.py:65), one would resume from the other's checkpoint.
- The official training sets no seed: runs differ and are numbered (--corrida), not seeded.

Training alpha: --train-alpha, by default
configs/<spec>.yaml training.alpha (S1-MAML / S1-FOMAML: 0.01, paper Sec. 5.1; E8-MAML / E8-FOMAML: 0.001, the
literal sinusoid command main.py:4 with the default update_lr = 1e-3 of main.py:52). S1-PRE and S1-ORACLE have
training.alpha = 0 (pretraining does not use the inner step, maml.py:142); for them the default stays 0.01, the
--update_lr they were trained with in S1 (it only names their folder, exp_string). The same value goes to
--update_lr when training and to --train_update_lr when testing, so the checkpoint is always found.
E8-* runs go to results/03_experimentos/E8/oficial_tf1/<spec>/corrida<N>/ (smoke: results/smoke/03_experimentos/E8/...);
S1-* stay in results/01_sinusoides/oficial_tf1/[smoke/]<spec>/corrida<N>/.
    uv run python scripts/run_oficial_tf1.py --spec E8-MAML --corrida 0      # train 0.001 + native test 0.001
    uv run python scripts/run_oficial_tf1.py --spec E8-MAML --corrida 0 --solo-test --alpha-test 0.01 \
        --salida results/03_experimentos/E8/oficial_tf1/test_alpha_0.01

Other K or alpha in test (E4, E5), only flags of main.py:
    uv run python scripts/run_oficial_tf1.py --spec S1-MAML --corrida 0 --solo-test --k 1 2 40 --alpha-test 0.01 \
        --salida results/03_experimentos/E4/sinusoides/tf1
    uv run python scripts/run_oficial_tf1.py --spec S1-PRE --corrida 0 --solo-test --k-alpha 1:0.01 2:0.01 40:0.02 \
        --salida results/03_experimentos/E4/sinusoides/tf1
- --k: K to test (default: those of configs/<spec>.yaml); --alpha-test: one alpha for every K; --k-alpha K:alpha:
  one alpha per K. Without them, the alpha of configs/<spec>.yaml.
- --salida (with --solo-test): test() writes its .csv/.pkl next to the checkpoint, so it runs on a
  TemporaryDirectory mounted at /out with only `checkpoint` and the last checkpoint (model69999.*); the model
  folder is not touched and only mse_k<K>.npy, test_k<K>.log, metrics.json and env.json are kept in
  <salida>/<spec>/corrida<N>/ (metrics.json and env.json are merged with an earlier call, not overwritten).
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maml.common import environment, load_config, save_json  # noqa: E402

IMAGE = "tensorflow/tensorflow:1.15.5-py3"
OFFICIAL = Path("Repositorio Paper") / "maml-master"
COMMON = ["--datasource=sinusoid", "--logdir=/out/logs", "--norm=None"]
SPECS = {  # main.py:4, 7, 8 (+ main.py:60 for FOMAML); E8-* = S1-* with another training alpha
    "S1-MAML": ["--metatrain_iterations={it}"],
    "S1-FOMAML": ["--metatrain_iterations={it}", "--stop_grad=True"],
    "S1-PRE": ["--pretrain_iterations={it}", "--metatrain_iterations=0"],
    "S1-ORACLE": ["--pretrain_iterations={it}", "--metatrain_iterations=0", "--baseline=oracle"],
    "E8-MAML": ["--metatrain_iterations={it}"],
    "E8-FOMAML": ["--metatrain_iterations={it}", "--stop_grad=True"],
}
TRAIN_ALPHA = 0.01  # paper Sec. 5.1


def run_folder(spec, corrida, smoke=False, results_root=Path("results")):
    """S1-*: results/01_sinusoides/oficial_tf1/[smoke/]<spec>/corrida<N> (S1, E4, E5 and E7 read it there).
    E*: results/[smoke/]03_experimentos/<E*>/oficial_tf1/<spec>/corrida<N> (E8)."""
    results_root = Path(results_root)
    if spec.startswith("E"):
        return (results_root / ("smoke" if smoke else "") / "03_experimentos" / spec.split("-", 1)[0] / "oficial_tf1"
                / spec / f"corrida{corrida}")
    return results_root / "01_sinusoides" / "oficial_tf1" / ("smoke" if smoke else "") / spec / f"corrida{corrida}"


def train_alpha_for(config, override=None):
    """--train-alpha, else training.alpha of configs/<spec>.yaml; a pretrained model (alpha 0: no inner step while
    training) keeps TRAIN_ALPHA, the --update_lr it was trained with in S1 (only its folder name)."""
    if override is not None:
        return float(override)
    alpha = float(config["training"].get("alpha", TRAIN_ALPHA))
    return alpha if alpha > 0 else TRAIN_ALPHA


def train_args(spec_flags, train_alpha):
    """main.py training command (main.py:4, 7, 8) with --update_lr = the training alpha."""
    return ["main.py", *COMMON, *spec_flags, "--update_batch_size=10", f"--update_lr={train_alpha}"]


def test_args(spec_flags, k, alpha, train_alpha):
    """main.py test(): --update_lr = test alpha; --train_update_batch_size / --train_update_lr rebuild the folder
    name of the trained model (main.py:302-307)."""
    return ["main.py", *COMMON, *spec_flags, "--train=False", f"--update_batch_size={k}",
            "--train_update_batch_size=10", f"--update_lr={alpha}", f"--train_update_lr={train_alpha}"]


def docker(run_dir, args, log_path):
    """python <args> inside the container; output to the console and to log_path."""
    command = ["docker", "run", "--rm", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONUNBUFFERED=1",
               "-v", f"{OFFICIAL.resolve()}:/maml:ro", "-v", f"{run_dir.resolve()}:/out",
               "-w", "/maml", IMAGE, "python", *args]
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
        for line in process.stdout:
            log.write(line)
            if "Iteration" in line or "Restoring" in line or "Error" in line or "accuracy/loss" in line:
                print(line.rstrip().encode("ascii", "replace").decode())
        code = process.wait()
        log.write(f"# exit code {code}\n")
    if code:
        raise SystemExit(f"docker devolvio {code}; ver {log_path}")
    return command


def image_digest():
    out = subprocess.run(["docker", "image", "inspect", "--format", "{{index .RepoDigests 0}}", IMAGE],
                         capture_output=True, text=True)
    return out.stdout.strip() or None


def test_alphas(args, config):
    """{K: alpha} to test. Default: alpha_by_k of configs/<spec>.yaml. --k picks other K (with the
    config alpha, or --alpha-test for every K); --k-alpha K:alpha gives one alpha per K (S1-PRE in E4)."""
    if args.alpha_test is not None and args.k_alpha:
        raise SystemExit("--alpha-test y --k-alpha no se combinan")
    if args.k_alpha:
        pairs = {}
        for item in args.k_alpha:
            k, _, alpha = item.partition(":")
            pairs[int(k)] = float(alpha)
        if args.k and sorted(args.k) != sorted(pairs):
            raise SystemExit(f"--k {args.k} no coincide con los K de --k-alpha {sorted(pairs)}")
        return pairs
    ks = args.k or list(config["evaluation"]["alpha_by_k"])
    if args.alpha_test is not None:
        return {k: float(args.alpha_test) for k in ks}
    missing = [k for k in ks if k not in config["evaluation"]["alpha_by_k"]]
    if missing:
        raise SystemExit(f"K = {missing} no tienen alpha en configs/{args.spec}.yaml: usar --alpha-test o --k-alpha")
    return {k: float(config["evaluation"]["alpha_by_k"][k]) for k in ks}


def copy_last_checkpoint(run_dir, temp_dir):
    """Copy only `checkpoint` and the files of the checkpoint it points to (model69999.*) into temp_dir/logs/,
    with the same folder name: the `checkpoint` file stores /out/logs/<exp_string>/model69999."""
    [exp_dir] = [d for d in (run_dir / "logs").iterdir() if d.is_dir()]
    target = temp_dir / "logs" / exp_dir.name
    target.mkdir(parents=True)
    first = (exp_dir / "checkpoint").read_text(encoding="utf-8").splitlines()[0]
    name = first.split('"')[1].rsplit("/", 1)[-1]  # model_checkpoint_path: "/out/logs/<exp>/model69999"
    shutil.copy2(exp_dir / "checkpoint", target / "checkpoint")
    files = sorted(exp_dir.glob(f"{name}.*"))
    if not files:
        raise SystemExit(f"No están los archivos de {name} en {exp_dir}")
    for f in files:
        shutil.copy2(f, target / f.name)
    return f"{exp_dir.name}/{name}"


def run_tests(run_dir, out_dir, spec_flags, alphas, commands, train_alpha):
    """test() of main.py for each K with the model mounted at /out = run_dir. Logs and mse_k<K>.npy go to
    out_dir (= run_dir unless --salida)."""
    metrics = {}
    for k, alpha in alphas.items():
        log = out_dir / f"test_k{k}.log"
        commands[f"test_k{k}"] = docker(run_dir, test_args(spec_flags, k, alpha, train_alpha), log)
        [pkl] = (run_dir / "logs").glob(f"*/test_ubs{k}_stepsize{alpha}.pkl")
        npy = run_dir / f"mse_k{k}.npy"
        docker(run_dir, ["-c", "import pickle, numpy, sys; "
                               "numpy.save(sys.argv[2], numpy.array(pickle.load(open(sys.argv[1], 'rb'))['mses']))",
                         "/out/" + pkl.relative_to(run_dir).as_posix(), "/out/" + npy.name], log)
        mses = np.load(npy)  # 600 tasks x 11: step 0 on the support (total_loss1), steps 1-10 on new points
        if out_dir != run_dir:
            shutil.copy2(npy, out_dir / npy.name)
        metrics[k] = {"alpha_test": alpha, "alpha_train": train_alpha, "n_tasks": len(mses), "mean": mses.mean(0).tolist(),
                      "std": mses.std(0).tolist(), "ci95": (1.96 * mses.std(0) / np.sqrt(len(mses))).tolist()}
        print(f"K = {k}: MSE pasos 1, 5, 10 = {metrics[k]['mean'][1]:.3f}, {metrics[k]['mean'][5]:.3f}, "
              f"{metrics[k]['mean'][10]:.3f}")
    return metrics


def merge_outputs(out_dir, args, metrics, commands, iterations, run_dir, checkpoint, train_alpha):
    """--salida: metrics.json and env.json are merged with what is already there (several calls, one per spec
    and K list, may write to the same run folder), never overwritten."""
    metrics_path, env_path = out_dir / "metrics.json", out_dir / "env.json"
    previous = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    mse = {**previous.get("mse", {}), **{str(k): v for k, v in metrics.items()}}
    save_json(metrics_path, {"spec": args.spec, "corrida": args.corrida, "modelo": (run_dir / "logs").as_posix(),
                             "checkpoint": checkpoint, "alpha_train": train_alpha, "mse": dict(sorted(mse.items(), key=lambda kv: int(kv[0])))})
    old_env = json.loads(env_path.read_text(encoding="utf-8")) if env_path.is_file() else {}
    env = environment(torch.device("cpu"))
    env.update({"device": "docker, CPU", "docker_image": IMAGE, "docker_digest": image_digest(),
                "iterations": iterations, "modelo": (run_dir / "logs").as_posix(), "checkpoint": checkpoint,
                "commands": {**old_env.get("commands", {}), **commands},
                "sesiones_anteriores": old_env.get("sesiones_anteriores", []) + (
                    [{key: old_env.get(key) for key in ("git", "git_dirty", "date", "argv", "docker_digest")}]
                    if old_env else [])})
    save_json(env_path, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spec", required=True, choices=SPECS)
    parser.add_argument("--corrida", type=int, default=0, help="numero de repeticion (el oficial no fija semilla)")
    parser.add_argument("--smoke", action="store_true", help="1 000 iteraciones")
    parser.add_argument("--solo-test", action="store_true", help="no entrenar; testear el modelo ya guardado")
    parser.add_argument("--k", type=int, nargs="+", help="K a testear (por defecto los de configs/<spec>.yaml)")
    parser.add_argument("--alpha-test", type=float, help="alpha de test para todos los K")
    parser.add_argument("--k-alpha", nargs="+", metavar="K:ALPHA", help="un alpha por K, p. ej. 1:0.01 40:0.02")
    parser.add_argument("--train-alpha", type=float,
                        help="alpha de entrenamiento (--update_lr al entrenar, --train_update_lr al testear); por "
                             "defecto training.alpha de configs/<spec>.yaml (0.01 en S1-*, 0.001 en E8-*)")
    parser.add_argument("--salida", type=Path,
                        help="con --solo-test: testear una copia temporal del último checkpoint y guardar solo "
                             "mse_k<K>.npy, test_k<K>.log, metrics.json y env.json en <salida>/<spec>/corrida<N>/ "
                             "(fusiona con lo que ya haya)")
    args = parser.parse_args()
    if args.salida and not args.solo_test:
        raise SystemExit("--salida solo se usa con --solo-test")

    config = load_config(args.spec)
    alphas = test_alphas(args, config)
    train_alpha = train_alpha_for(config, args.train_alpha)
    iterations = 1000 if args.smoke else config["training"]["iterations"]
    run_dir = run_folder(args.spec, args.corrida, args.smoke)
    if (run_dir / "logs").exists() and not args.solo_test:
        raise SystemExit(f"{run_dir} ya tiene un modelo: usar otra --corrida, o --solo-test para testearlo")
    if args.salida and not (run_dir / "logs").exists():
        raise SystemExit(f"{run_dir} no tiene un modelo entrenado")

    spec_flags = [f.format(it=iterations) for f in SPECS[args.spec]]
    commands = {}
    if args.salida:
        # The model folder is never written: test() writes its .csv/.pkl next to the checkpoint, so it runs on a
        # temporary copy of the last checkpoint only (no copy of logs/ in results/).
        out_dir = args.salida / args.spec / f"corrida{args.corrida}"
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["docker", "pull", "-q", IMAGE], check=True)
        with tempfile.TemporaryDirectory(prefix="tf1_test_") as tmp:
            checkpoint = copy_last_checkpoint(run_dir, Path(tmp))
            metrics = run_tests(Path(tmp), out_dir, spec_flags, alphas, commands, train_alpha)
        merge_outputs(out_dir, args, metrics, commands, iterations, run_dir, checkpoint, train_alpha)
        print(json.dumps({k: [round(v, 3) for v in m["mean"]] for k, m in metrics.items()}))
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["docker", "pull", "-q", IMAGE], check=True)
    if not args.solo_test:
        commands["train"] = docker(run_dir, train_args(spec_flags, train_alpha), run_dir / "train.log")

    metrics = run_tests(run_dir, run_dir, spec_flags, alphas, commands, train_alpha)
    env = environment(torch.device("cpu"))  # host side: git state, uv.lock, command
    if args.solo_test and (run_dir / "env.json").is_file():
        # Keep the record of how the model was trained; the old test commands stay as history.
        previous = json.loads((run_dir / "env.json").read_text(encoding="utf-8"))
        commands = {**{f"anterior_{name}": c for name, c in previous.get("commands", {}).items()
                       if name != "train"}, **({"train": previous["commands"]["train"]}
                                               if "train" in previous.get("commands", {}) else {}), **commands}
        env["entrenamiento_env"] = {key: previous.get(key) for key in ("git", "git_dirty", "date", "docker_digest")}
    env.update({"device": "docker, CPU", "docker_image": IMAGE, "docker_digest": image_digest(), "iterations": iterations,
                "train_alpha": train_alpha, "commands": commands})
    save_json(run_dir / "env.json", env)
    save_json(run_dir / "metrics.json", {"spec": args.spec, "corrida": args.corrida, "alpha_train": train_alpha,
                                         "mse": metrics})
    print(json.dumps({k: [round(v, 3) for v in m["mean"]] for k, m in metrics.items()}))


if __name__ == "__main__":
    main()
