"""Differentiable inner gradient step for MAML and its first-order variant."""

import torch


def inner_update(params, loss, alpha, first_order):
    """Eq. (1), Sec. 2.2. Keep the identity path to each original parameter."""
    grads = torch.autograd.grad(loss, tuple(params.values()), create_graph=not first_order)
    return {name: p - alpha * g for (name, p), g in zip(params.items(), grads, strict=True)}
