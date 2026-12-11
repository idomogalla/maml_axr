"""Experiment E1, H4: how large is the second-order term that FOMAML drops?

    uv run python scripts/medir_gradientes_e1.py [--device cpu|cuda] [--smoke]

On fixed meta-batches (CPU generator, E1_GRAD_SEED = 2020) and the same data for both variants, compares
the meta-gradient of MAML (first_order=False) with the one of FOMAML (first_order=True):
cos(g_MAML, g_FOMAML), ||g_MAML - g_FOMAML|| / ||g_MAML|| and ||g_FOMAML|| / ||g_MAML||.

- Sinusoids: random init (seed 0) + S1-MAML and S1-FOMAML ('last'), 20 batches of 25 tasks
  (10 + 10 points), alpha = 0.01, with 1 and 5 inner steps (training_loss of src/maml/sinusoid.py).
- Nav2D: random init (seed 0, -dist^2 and -dist) + N1-MAML, N1-FOMAML, N2-MAML, E9-N2-100IT, E1-N2-FOMAML,
  E1-N2-FOMAML-100IT (evaluated model, 'best'), 10 batches of 20 tasks x 20 trajectories, alpha = 0.1,
  1 inner step, with the same pre/post trajectories and old policy as maml_rl.train_maml. Metrics for the
  gradient of the TRPO surrogate and for the KL curvature TRPO uses: the finite-difference
  Hessian-vector product of the mean KL (as trpo.finite_difference_hvp, without the CG regularizer) in
  the direction of g_MAML, plus a direct symmetry check |u^T H v - v^T H u| / (||Hv|| + ||Hu||) against a
  fixed unit vector u (E1_GRAD_SEED + 1). The KL gradient itself is ~0 at theta (KL(old || new) is minimal
  there), so only its norm is logged as a check. Also: cg_min_pHp (finite < 0 and non-finite separately),
  dHd <= 0 / NaN and rejection rate of one TRPO step (_trpo) on the same batch with first_order False and
  True (direct test of H2); the step is discarded.

Checkpoints are only read. Output: results/03_experimentos/E1/gradientes/ (smoke:
results/smoke/03_experimentos/E1/gradientes/): gradientes.json, env.json, medir_gradientes.log.
"""

import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch

from maml import policy as pol
from maml.common import environment, get_device, load_config, log_to_file, save_json, set_seed
from maml.maml_rl import _trpo, adapt, new_policy, old_policy, prepare, sample, surrogate_and_kl, uniform_goals
from maml.sinusoid import build_model, sample_tasks, training_loss
from maml.trpo import finite_difference_hvp

E1_GRAD_SEED = 2020  # fixed in the experiment before running
INIT_SEED = 0
SINUSOID_SPECS = ["S1-MAML", "S1-FOMAML"]
SINUSOID_STEPS = [1, 5]
NAV2D_SPECS = ["N1-MAML", "N1-FOMAML", "N2-MAML", "E9-N2-100IT", "E1-N2-FOMAML", "E1-N2-FOMAML-100IT"]
SEEDS = [0, 1, 2]


def run_folder(spec, seed, smoke):
    """Same layout as run_sinusoid.py / run_nav2d.py (smoke folders included)."""
    if spec.startswith("S1"):
        root = Path("results") / "01_sinusoides" / ("smoke" if smoke else "")
    elif spec.startswith("E"):
        root = Path("results") / ("smoke" if smoke else "") / "03_experimentos" / spec.split("-", 1)[0]
    else:
        root = Path("results") / ("smoke" if smoke else "") / "02_nav2d"
    return root / spec / f"seed{seed}"


def compare(g_maml, g_fo):
    """The three metrics of the experiment on two flat vectors (float64)."""
    g_maml, g_fo = g_maml.double(), g_fo.double()
    n_maml, n_fo = float(g_maml.norm()), float(g_fo.norm())
    diff = float((g_maml - g_fo).norm())
    cos = float(g_maml.dot(g_fo)) / (n_maml * n_fo) if n_maml and n_fo else float("nan")
    return {"cos": cos, "dif_rel": diff / n_maml if n_maml else float("nan"),
            "norma_fo_sobre_maml": n_fo / n_maml if n_maml else float("nan"), "norma_dif": diff,
            "norma_maml": n_maml, "norma_fo": n_fo}


def symmetry_error(v, hv, u, hu):
    """Normalized symmetry violation |u^T H v - v^T H u| / (||Hv|| + ||Hu||) in [0, 1] (float64)."""
    v, hv, u, hu = v.double(), hv.double(), u.double(), hu.double()
    denom = float(hv.norm() + hu.norm())
    return abs(float(u.dot(hv) - v.dot(hu))) / denom if denom else float("nan")


def summarize(rows, keys=("cos", "dif_rel", "norma_fo_sobre_maml")):
    out = {}
    for key in keys:
        values = np.array([r[key] for r in rows], dtype=np.float64)
        out[key] = {"media": float(np.mean(values)), "mediana": float(np.median(values)),
                    "min": float(np.min(values)), "max": float(np.max(values))}
    return out


# ------------------------------------------------------------------------------------------- sinusoids


def sinusoid_models(smoke, device):
    config = load_config("S1-MAML")
    torch.manual_seed(INIT_SEED)
    models = [("inicializacion", None, build_model(config["model"]).to(device))]
    missing = []
    for spec in SINUSOID_SPECS:
        for seed in SEEDS:
            path = run_folder(spec, seed, smoke) / "model.pt"
            if not path.exists():
                missing.append(f"{spec}/seed{seed}")
                continue
            model = build_model(config["model"]).to(device)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["last"])
            models.append((spec, seed, model))
    return config, models, missing


def sinusoid_gradient(model, config, tasks, inner_steps, first_order):
    config = copy.deepcopy(config)
    config["training"].update(inner_steps=inner_steps, first_order=first_order)
    loss, _ = training_loss(model, config, tasks)
    grads = torch.autograd.grad(loss, list(model.parameters()))
    return torch.cat([g.reshape(-1) for g in grads]).detach()


def measure_sinusoids(batches, config, models, device):
    train = config["training"]
    generator = torch.Generator().manual_seed(E1_GRAD_SEED)  # CPU: the same tasks on every machine
    points = train["support_points"] + train["query_points"]
    tasks = [sample_tasks(config["task"], train["tasks"], points, generator).to(device) for _ in range(batches)]
    out = []
    for name, seed, model in models:
        for steps in SINUSOID_STEPS:
            rows = [compare(sinusoid_gradient(model, config, t, steps, False),
                            sinusoid_gradient(model, config, t, steps, True)) for t in tasks]
            entry = {"modelo": name, "semilla": seed, "pasos_internos": steps, "lotes": rows,
                     "resumen": summarize(rows), "control_dif_positiva": all(r["norma_dif"] > 0 for r in rows)}
            out.append(entry)
            s = entry["resumen"]
            print(f"[sinusoides] {name:<14} s{seed if seed is not None else '-'} | {steps} paso(s) | "
                  f"cos {s['cos']['media']:.4f} | |dg|/|g| {s['dif_rel']['media']:.4f} "
                  f"(mediana {s['dif_rel']['mediana']:.4f}) | |g_FO|/|g_MAML| {s['norma_fo_sobre_maml']['media']:.4f}",
                  flush=True)
    return out


# ----------------------------------------------------------------------------------------------- Nav2D


def nav2d_models(smoke, device):
    models, missing = [], []
    for spec, label in (("N1-MAML", "inicializacion (-dist2)"), ("N2-MAML", "inicializacion (-dist)")):
        config = load_config(spec)
        models.append((label, None, config, new_policy(config, torch.Generator().manual_seed(INIT_SEED), device)))
    for spec in NAV2D_SPECS:
        config = load_config(spec)
        for seed in SEEDS:
            path = run_folder(spec, seed, smoke) / "model.pt"
            if not path.exists():
                missing.append(f"{spec}/seed{seed}")
                continue
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            params = pol.to(checkpoint[config["training"]["evaluated_model"]], device)
            models.append((spec, seed, config, params))
    return models, missing


def flat_gradients(theta, objective, first_order):
    """Gradients of the surrogate and of the KL w.r.t. the flat parameters (as _trpo builds them)."""
    flat = pol.flatten(theta).detach()

    def grad(v, which):
        leaf = v.detach().clone().requires_grad_()
        with torch.enable_grad():
            surr, kl = objective(pol.unflatten(leaf, theta), True, first_order)
            g, = torch.autograd.grad(surr if which == 0 else kl, leaf)
        return g.detach()

    return flat, (lambda v: grad(v, 0)), (lambda v: grad(v, 1))


def nav2d_batch(theta, config, generator, device):
    """One meta-batch exactly as an iteration of maml_rl.train_maml builds it (Alg. 3, lines 3-8)."""
    env_cfg, algo, train = config["env"], config["algorithm"], config["training"]
    nonlin, alpha = config["policy"]["nonlinearity"], train["alpha"]
    goals = uniform_goals((train["tasks"],), env_cfg["goal_range"], generator)
    pre = sample(theta, goals, train["trajectories"], env_cfg, nonlin, generator, device)
    pre_data = prepare(pre, algo)
    adapted = pol.detach(adapt(theta, pre_data, alpha, nonlin))
    post = sample(adapted, goals, train["trajectories"], env_cfg, nonlin, generator, device)
    post_data = prepare(post, algo)
    old = old_policy(adapted, post_data, nonlin)

    def objective(params, differentiable, first_order):
        new = adapt(params, pre_data, alpha, nonlin, first_order, create_graph=differentiable)
        return surrogate_and_kl(new, post_data, old, nonlin)

    return objective


def measure_nav2d(batches, models, smoke, device):
    out = []
    for name, seed, config, theta in models:
        config = copy.deepcopy(config)
        if smoke:
            config["training"].update(tasks=3, trajectories=4)
        train = config["training"]
        generator = torch.Generator().manual_seed(E1_GRAD_SEED)  # sample() draws the same noise for any policy
        u_gen = torch.Generator().manual_seed(E1_GRAD_SEED + 1)  # independent unit direction for H symmetry check
        surr_rows, hvp_rows, trpo_rows, kl_grad = [], [], [], []
        for _ in range(batches):
            objective = nav2d_batch(theta, config, generator, device)
            flat, g_surr_maml, g_kl_maml = flat_gradients(theta, objective, False)
            _, g_surr_fo, g_kl_fo = flat_gradients(theta, objective, True)
            g_maml, g_fo = g_surr_maml(flat), g_surr_fo(flat)
            surr_rows.append(compare(g_maml, g_fo))
            kl_grad.append({"maml": float(g_kl_maml(flat).norm()), "fo": float(g_kl_fo(flat).norm())})
            g_norm = float(g_maml.norm())
            direction = g_maml / g_norm if g_norm > 0 else torch.zeros_like(g_maml)
            u = torch.randn(flat.shape, generator=u_gen, dtype=flat.dtype).to(device)
            u = u / u.norm()
            hvp_maml = finite_difference_hvp(g_kl_maml, flat, train["hvp_base_eps"], 0.0)
            hvp_fo = finite_difference_hvp(g_kl_fo, flat, train["hvp_base_eps"], 0.0)
            hv_maml, hu_maml = hvp_maml(direction), hvp_maml(u)
            hv_fo, hu_fo = hvp_fo(direction), hvp_fo(u)
            hvp_rows.append({**compare(hv_maml, hv_fo), "vHv_maml": float(direction.double().dot(hv_maml.double())),
                             "vHv_fo": float(direction.double().dot(hv_fo.double())),
                             "asimetria_maml": symmetry_error(direction, hv_maml, u, hu_maml),
                             "asimetria_fo": symmetry_error(direction, hv_fo, u, hu_fo)})
            row = {}
            for label, first_order in (("maml", False), ("fo", True)):
                _, info = _trpo(theta, lambda p, d, fo=first_order: objective(p, d, fo), train)
                row[label] = {"cg_min_pHp": info["cg_min_pHp"], "dHd": info["dHd"], "rechazado": info["rejected"],
                              "motivos": info["reasons"], "backtracks": info["backtracks"]}
            trpo_rows.append(row)
        # Aligned with eval_e1_fomaml.trpo_diagnostics: finite < 0 separated from None / NaN / inf.
        finite_neg = lambda x: x is not None and math.isfinite(x) and x < 0
        non_finite = lambda x: x is None or not math.isfinite(x)
        bad_dhd = lambda x: x is None or not math.isfinite(x) or x <= 0
        negative = {label: float(np.mean([finite_neg(r[label]["cg_min_pHp"]) for r in trpo_rows]))
                    for label in ("maml", "fo")}
        nonfinite = {label: float(np.mean([non_finite(r[label]["cg_min_pHp"]) for r in trpo_rows]))
                     for label in ("maml", "fo")}
        dhd_bad = {label: float(np.mean([bad_dhd(r[label]["dHd"]) for r in trpo_rows])) for label in ("maml", "fo")}
        rejected = {label: float(np.mean([bool(r[label]["rechazado"]) for r in trpo_rows])) for label in ("maml", "fo")}
        asim = {"maml": summarize(hvp_rows, ("asimetria_maml",))["asimetria_maml"],
                "fo": summarize(hvp_rows, ("asimetria_fo",))["asimetria_fo"]}
        entry = {"modelo": name, "semilla": seed, "recompensa": config["env"]["reward"],
                 "surr": {"lotes": surr_rows, "resumen": summarize(surr_rows)},
                 "hvp_kl": {"lotes": hvp_rows, "resumen": summarize(hvp_rows),
                            "asimetria": asim,
                            "fraccion_vHv_negativa": {
                                "maml": float(np.mean([r["vHv_maml"] < 0 for r in hvp_rows])),
                                "fo": float(np.mean([r["vHv_fo"] < 0 for r in hvp_rows]))}},
                 "norma_grad_kl": kl_grad, "trpo": trpo_rows,
                 "fraccion_cg_min_pHp_negativa": negative,
                 "fraccion_cg_min_pHp_no_finita": nonfinite,
                 "fraccion_dHd_no_positiva_o_nan": dhd_bad,
                 "fraccion_rechazado": rejected,
                 "control_dif_positiva": all(r["norma_dif"] > 0 for r in surr_rows)}
        out.append(entry)
        s, h = entry["surr"]["resumen"], entry["hvp_kl"]["resumen"]
        vhv = entry["hvp_kl"]["fraccion_vHv_negativa"]
        print(f"[nav2d] {name:<24} s{seed if seed is not None else '-'} | surr: cos {s['cos']['media']:.4f}, "
              f"|dg|/|g| {s['dif_rel']['media']:.4f} | HVP KL: cos {h['cos']['media']:.4f}, "
              f"|dHv|/|Hv| {h['dif_rel']['media']:.4f}, asim MAML {asim['maml']['media']:.4f} / "
              f"FO {asim['fo']['media']:.4f}, vHv<0 {vhv['maml']:.0%}/{vhv['fo']:.0%} | "
              f"cg_min_pHp<0: MAML {negative['maml']:.0%} (NaN {nonfinite['maml']:.0%}), "
              f"FO {negative['fo']:.0%} (NaN {nonfinite['fo']:.0%}) | "
              f"|grad KL| max {max(max(k.values()) for k in kl_grad):.1e}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = get_device("cpu" if args.smoke and args.device is None else args.device)
    out = Path("results") / ("smoke" if args.smoke else "") / "03_experimentos" / "E1" / "gradientes"
    out.mkdir(parents=True, exist_ok=True)
    sinusoid_batches, nav2d_batches = (2, 2) if args.smoke else (20, 10)
    with log_to_file(out / "medir_gradientes.log"):
        print(f"E1 gradientes (H4) | device {device} | E1_GRAD_SEED = {E1_GRAD_SEED} | lotes: sinusoides "
              f"{sinusoid_batches}, nav2d {nav2d_batches}", flush=True)
        set_seed(E1_GRAD_SEED)
        sin_cfg, sin_models, sin_missing = sinusoid_models(args.smoke, device)
        nav_models, nav_missing = nav2d_models(args.smoke, device)
        missing = sin_missing + nav_missing
        if missing:
            print(f"AVISO: faltan {len(missing)} checkpoint(s): {', '.join(missing)}", flush=True)
            if not args.smoke:
                raise SystemExit(f"Faltan checkpoints para la corrida completa de H4: {', '.join(missing)}")
        sinusoids = measure_sinusoids(sinusoid_batches, sin_cfg, sin_models, device)
        nav2d = measure_nav2d(nav2d_batches, nav_models, args.smoke, device)
        control = all(e["control_dif_positiva"] for e in sinusoids + nav2d)
        print(f"Control: ||g_MAML - g_FOMAML|| > 0 en todos los lotes: {'sí' if control else 'NO'}", flush=True)
        save_json(out / "gradientes.json", {
            "smoke": args.smoke, "device": str(device), "E1_GRAD_SEED": E1_GRAD_SEED,
            "lotes": {"sinusoides": sinusoid_batches, "nav2d": nav2d_batches},
            "faltantes": missing, "sinusoides": sinusoids, "nav2d": nav2d, "control_dif_positiva": control})
        save_json(out / "env.json", environment(device))
    if not control:
        raise SystemExit("Control fallido: algún lote con g_MAML == g_FOMAML (ver medir_gradientes.log)")
    print(out)


if __name__ == "__main__":
    main()
