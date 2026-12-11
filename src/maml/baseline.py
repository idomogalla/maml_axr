"""Linear feature baseline and advantage processing, batched over groups of trajectories.

Translation of rllab/baselines/linear_feature_baseline.py and rllab/sampler/base.py:48-94
(cbfinn/maml_rl@9c8e2eb). A *group* is the set of trajectories that the official
code processes together: one task in MAML (batch_maml_polopt.py:174-176), the whole batch in plain
TRPO/VPG. The baseline is fitted in-sample on the group and then evaluated on the same trajectories.

Tensors have shape (G, N, H, ...) = (groups, trajectories, time) with a boolean mask of valid steps
(a trajectory ends at termination or at the horizon). Everything is float64, as in numpy.
"""

import numpy as np
import torch


def features(obs, mask):
    """linear_feature_baseline.py:19-23: [o, o^2, t, t^2, t^3, 1], o clipped to [-10, 10], t = index / 100."""
    o = obs.clamp(-10, 10)
    horizon = obs.shape[-2]
    t = (torch.arange(horizon, dtype=obs.dtype, device=obs.device) / 100.0).expand(*obs.shape[:-1])[..., None]
    feats = torch.cat([o, o ** 2, t, t ** 2, t ** 3, torch.ones_like(t)], -1)
    return feats * mask[..., None]


def fit(feats, returns, mask, reg_coeff=1e-5):
    """linear_feature_baseline.py:25-37, one coefficient vector per group.

    Solves (F^T F + reg I) c = F^T R; if the result has NaN, reg x 10, up to 5 times. The official code
    calls np.linalg.lstsq on this square system; for a nonsingular matrix it is the same solution.
    solve_ex instead of solve: a singular system (e.g. the 254 ant
    features with very short episodes) is marked as NaN and goes to the retry with reg x 10 instead of
    raising LinAlgError.
    """
    groups, nfeat = feats.shape[0], feats.shape[-1]
    f = feats.reshape(groups, -1, nfeat)
    r = (returns * mask).reshape(groups, -1, 1)
    gram, target = f.transpose(1, 2) @ f, f.transpose(1, 2) @ r
    eye = torch.eye(nfeat, dtype=f.dtype, device=f.device)
    coeffs = torch.full((groups, nfeat), float("nan"), dtype=f.dtype, device=f.device)
    reg = torch.full((groups,), reg_coeff, dtype=f.dtype, device=f.device)
    for _ in range(5):
        todo = torch.isnan(coeffs).any(-1)
        if not todo.any():
            break
        solved, info = torch.linalg.solve_ex(gram[todo] + reg[todo, None, None] * eye, target[todo])
        solved = solved.squeeze(-1)
        solved[info != 0] = float("nan")
        coeffs[todo] = solved
        reg = torch.where(torch.isnan(coeffs).any(-1), reg * 10, reg)
    return coeffs


def predict(feats, coeffs):
    return torch.einsum("g...f,gf->g...", feats, coeffs)


def discount_cumsum(x, discount, mask):
    """Sum_k discount^k x_{t+k} within each trajectory (rllab special.discount_cumsum); 0 after the end."""
    out = torch.zeros_like(x)
    running = torch.zeros_like(x[..., 0])
    for t in range(x.shape[-1] - 1, -1, -1):
        running = (x[..., t] + discount * running) * mask[..., t]
        out[..., t] = running
    return out


def process(obs, rewards, mask, discount=0.99, gae_lambda=1.0, reg_coeff=1e-5, center=True):
    """rllab/sampler/base.py:48-94 for each group.

    returns  = discounted return from each step;
    baseline = linear fit, in-sample;
    advantage = discount_cumsum(r_t + discount * b_{t+1} - b_t, discount * lambda), with b = 0 after the
                last step (base.py:70, np.append(baselines, 0)); with lambda = 1 this is return - baseline;
    center   = (A - mean) / (std + 1e-8) over all valid steps of the group (rllab/algos/util.py:7-8).
    """
    maskf = mask.to(rewards.dtype)
    rewards = rewards * maskf
    returns = discount_cumsum(rewards, discount, maskf)
    feats = features(obs, maskf)
    coeffs = fit(feats, returns, maskf, reg_coeff)
    base = predict(feats, coeffs) * maskf
    next_base = torch.cat([base[..., 1:], torch.zeros_like(base[..., :1])], -1) * torch.cat(
        [maskf[..., 1:], torch.zeros_like(maskf[..., :1])], -1)
    deltas = (rewards + discount * next_base - base) * maskf
    advantages = discount_cumsum(deltas, discount * gae_lambda, maskf)
    if center:
        groups = advantages.shape[0]
        n = maskf.reshape(groups, -1).sum(-1)
        flat = advantages.reshape(groups, -1)
        mean = flat.sum(-1) / n
        var = ((flat - mean[:, None]) ** 2 * maskf.reshape(groups, -1)).sum(-1) / n  # np.std: ddof = 0
        shape = (groups,) + (1,) * (advantages.dim() - 1)
        advantages = (advantages - mean.view(shape)) / (var.sqrt().view(shape) + 1e-8) * maskf
    return {"returns": returns, "baselines": base, "advantages": advantages, "coeffs": coeffs}


# ------------------------------------------------------------------ paths of different lengths


def discount_cumsum_path(x, discount):
    """rllab/misc/special.py discount_cumsum: scipy.signal.lfilter([1], [1, -discount], x[::-1])[::-1]."""
    import scipy.signal

    return scipy.signal.lfilter([1], [1, float(-discount)], x[::-1], axis=0)[::-1]


def path_features(obs, time):
    """features() for the flat steps of one group: obs (M, D), time (M,) = step index inside its path."""
    o = np.clip(obs, -10, 10)
    t = (time / 100.0)[:, None]
    return np.concatenate([o, o ** 2, t, t ** 2, t ** 3, np.ones_like(t)], 1)


def process_paths(groups, discount=0.99, gae_lambda=1.0, reg_coeff=1e-5, center=True, device="cpu"):
    """rllab/sampler/base.py:48-94 on groups of whole paths stored back to back, without padding.

    groups: list of dicts with obs (M, D), rewards (M,) and lengths (paths,) (sum = M), numpy float64.
    One baseline per group, fitted in-sample (the fit runs in torch on `device`, float64). Returns, per
    group, numpy arrays advantages (M,), returns (M,) and baselines (M,).
    """
    out = []
    for group in groups:
        lengths = np.asarray(group["lengths"], dtype=np.int64)
        ends = np.cumsum(lengths)
        starts = ends - lengths
        rewards = np.asarray(group["rewards"], dtype=np.float64)
        returns = np.concatenate([discount_cumsum_path(rewards[s:e], discount) for s, e in zip(starts, ends)])
        time = np.concatenate([np.arange(n, dtype=np.float64) for n in lengths])
        feats = torch.from_numpy(path_features(np.asarray(group["obs"], dtype=np.float64), time)).to(device)
        target = torch.from_numpy(returns).to(device)
        ones = torch.ones(1, feats.shape[0], dtype=feats.dtype, device=device)
        coeffs = fit(feats[None], target[None], ones, reg_coeff)[0]
        baselines = (feats @ coeffs).cpu().numpy()
        advantages = []
        for s, e in zip(starts, ends):
            path_baselines = np.append(baselines[s:e], 0)
            deltas = rewards[s:e] + discount * path_baselines[1:] - path_baselines[:-1]
            advantages.append(discount_cumsum_path(deltas, discount * gae_lambda))
        advantages = np.concatenate(advantages)
        if center:  # rllab/algos/util.py:7-8, np.std (ddof = 0)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        out.append({"advantages": advantages, "returns": returns, "baselines": baselines})
    return out
