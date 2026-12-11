"""TRPO step: conjugate gradient, finite-difference Hessian-vector product and backtracking line search.

Translation of sandbox/rocky/tf/optimizers/conjugate_gradient_optimizer.py and rllab/misc/krylov.py
(cbfinn/maml_rl@9c8e2eb). The same step serves MAML-TRPO (loss and KL evaluated
through the inner step) and plain TRPO (oracle). Works on a flat float32 parameter vector, like TF.
"""

import math

import torch


def conjugate_gradient(f_ax, b, cg_iters=10, residual_tol=1e-10):
    """krylov.cg (Demmel p. 312), literal: no extra safeguards."""
    p, r = b.clone(), b.clone()
    x = torch.zeros_like(b)
    rdotr = r.dot(r)
    curvature = []
    for _ in range(cg_iters):
        z = f_ax(p)
        pz = p.dot(z)
        curvature.append(float(pz))
        v = rdotr / pz
        x = x + v * p
        r = r - v * z
        newrdotr = r.dot(r)
        mu = newrdotr / rdotr
        p = r + mu * p
        rdotr = newrdotr
        if rdotr < residual_tol:
            break
    return x, curvature


def finite_difference_hvp(grad_fn, flat, base_eps=1.0, reg_coeff=1e-5):
    """FiniteDifferenceHvp(symmetric=True), conjugate_gradient_optimizer.py:81-98, 112.

    The official optimizer builds FiniteDifferenceHvp(num_slices) (:163), so num_slices = 1 lands in
    base_eps: eps = 1 / (||theta|| + 1e-8), cast to float32 (:86).
    """
    eps = torch.tensor(base_eps / (float(torch.linalg.vector_norm(flat.double())) + 1e-8), dtype=flat.dtype)

    def hx(x):
        plus = grad_fn(flat + eps * x)
        minus = grad_fn(flat - eps * x)
        return (plus - minus) / (2 * eps) + reg_coeff * x

    return hx


def trpo_step(flat, f_loss, f_loss_grad, f_kl_grad, f_loss_kl, max_kl=0.01, cg_iters=10, reg_coeff=1e-5,
              backtrack_ratio=0.8, max_backtracks=15, base_eps=1.0):
    """ConjugateGradientOptimizer.optimize (:237-305). Returns the new flat parameters and a log.

    f_loss(flat) -> float; f_loss_grad(flat) -> flat gradient of the loss; f_kl_grad(flat) -> flat gradient
    of the mean KL; f_loss_kl(flat) -> (loss, kl) floats.
    """
    prev = flat.detach().clone()
    loss_before = f_loss(prev)
    g = f_loss_grad(prev)
    hx = finite_difference_hvp(f_kl_grad, prev, base_eps, reg_coeff)
    direction, curvature = conjugate_gradient(hx, g, cg_iters)
    dhd = float(direction.dot(hx(direction)))
    initial = math.sqrt(2.0 * max_kl * (1. / (dhd + 1e-8))) if (dhd + 1e-8) > 0 else float("nan")
    if math.isnan(initial):
        initial = 1.
    step = initial * direction
    loss = kl = float("nan")
    n_iter = 0
    for n_iter in range(max_backtracks):
        ratio = backtrack_ratio ** n_iter
        candidate = prev - ratio * step
        loss, kl = f_loss_kl(candidate)
        if loss < loss_before and kl <= max_kl:
            break
    reasons = []
    if math.isnan(loss):
        reasons.append("loss NaN")
    if math.isnan(kl):
        reasons.append("KL NaN")
    if loss >= loss_before:
        reasons.append("loss no mejora")
    if kl >= max_kl:
        reasons.append("KL > max")
    rejected = bool(reasons)
    new = prev if rejected else candidate
    info = {"loss_before": loss_before, "loss_after": loss_before if rejected else loss,
            "kl_after": 0.0 if rejected else kl, "backtracks": n_iter, "rejected": rejected,
            "reasons": reasons, "dHd": dhd, "cg_min_pHp": min(curvature) if curvature else None,
            "grad_norm": float(torch.linalg.vector_norm(g))}
    return new.detach(), info
