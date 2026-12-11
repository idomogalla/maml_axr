"""Gaussian MLP policy, written functionally so that MAML can differentiate through the inner step.

Translation of sandbox/rocky/tf/policies/maml_minimal_gauss_mlp_policy.py and
sandbox/rocky/tf/distributions/diagonal_gaussian.py (cbfinn/maml_rl@9c8e2eb):
- mean = MLP(obs) with Xavier-uniform weights, zero biases and a linear output layer (:41, :350-351);
- one learnable log-std per action dimension, independent of the state, init log(1.0) (:33-38, :104-115);
- log-std floored at log(1e-6) (:125-132, :265-266);
- all parameters, log-std included, are adapted by the inner step (:288-297).

Parameters are a dict of tensors. Shared parameters have their natural shape (W: (in, out)); per-task
parameters (after an inner step, one set per task) carry a leading task dimension (W: (T, in, out)).
"""

import math

import torch

NONLINEARITIES = {"relu": torch.relu, "tanh": torch.tanh}


def init_params(obs_dim, hidden, act_dim=2, init_std=1.0, generator=None, dtype=torch.float32):
    """Xavier uniform weights (TF's xavier_initializer: U(+-sqrt(6 / (fan_in + fan_out)))), zero biases."""
    sizes = [obs_dim, *hidden, act_dim]
    params = {}
    for i, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        limit = math.sqrt(6. / (fan_in + fan_out))
        weight = (torch.rand(fan_in, fan_out, generator=generator, dtype=torch.float64) * 2 - 1) * limit
        params[f"W{i}"] = weight.to(dtype)
        params[f"b{i}"] = torch.zeros(fan_out, dtype=dtype)
    params["log_std"] = torch.full((act_dim,), math.log(init_std), dtype=dtype)
    return params


def is_batched(params):
    return params["W0"].dim() == 3


def expand(params, tasks):
    """Shared -> per-task view (no copy); gradients flow back to the shared tensors."""
    return {k: v.unsqueeze(0).expand(tasks, *v.shape) for k, v in params.items()}


def forward(params, obs, nonlinearity="relu", min_std=1e-6):
    """obs: (T, M, obs_dim) for per-task params, or (..., obs_dim) for shared params.

    Returns mean (same leading shape, act_dim) and log_std broadcast to the mean.
    """
    act = NONLINEARITIES[nonlinearity]
    layers = sum(1 for k in params if k.startswith("W"))
    batched = is_batched(params)
    x = obs
    for i in range(layers):
        bias = params[f"b{i}"]
        x = torch.matmul(x, params[f"W{i}"]) + (bias.unsqueeze(-2) if batched else bias)
        if i < layers - 1:
            x = act(x)
    log_std = params["log_std"]
    log_std = torch.clamp_min(log_std, math.log(min_std))  # tf.maximum(std_param, min_std_param)
    log_std = (log_std.unsqueeze(-2) if batched else log_std).expand_as(x)
    return x, log_std


def log_likelihood(actions, mean, log_std):
    """diagonal_gaussian.py, log_likelihood_sym."""
    z = (actions - mean) / torch.exp(log_std)
    dim = mean.shape[-1]
    return -log_std.sum(-1) - 0.5 * z.square().sum(-1) - 0.5 * dim * math.log(2 * math.pi)


def kl(old_mean, old_log_std, new_mean, new_log_std):
    """KL(old || new), diagonal_gaussian.py:42-62 (with its + 1e-8 in the denominator)."""
    old_std, new_std = torch.exp(old_log_std), torch.exp(new_log_std)
    numerator = (old_mean - new_mean).square() + old_std.square() - new_std.square()
    denominator = 2 * new_std.square() + 1e-8
    return (numerator / denominator + new_log_std - old_log_std).sum(-1)


def flatten(params):
    return torch.cat([v.reshape(-1) for v in params.values()])


def unflatten(flat, like):
    out, i = {}, 0
    for k, v in like.items():
        out[k] = flat[i:i + v.numel()].view_as(v)
        i += v.numel()
    return out


def detach(params):
    return {k: v.detach().clone() for k, v in params.items()}


def to(params, device):
    return {k: v.to(device) for k, v in params.items()}
