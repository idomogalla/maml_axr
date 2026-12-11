"""Omniglot few-shot classification (Sec. 5.2, Table 1, App. A.1), translated from cbfinn/maml.

Fidelity notes (Repositorio Paper/):
- Network: 4 x [3x3 conv, stride 2, TF 'SAME' padding, batch norm, ReLU], spatial mean, linear
  (maml.py forward_conv, utils.py conv_block), or the non-convolutional 256-128-64-64 MLP.
- Batch norm is tf.contrib.layers.batch_norm with its defaults: batch statistics always (also at test
  time), epsilon 1e-3, only a learned offset (beta), no scale. Beta is not one of the adapted
  "weights", so the inner loop does not change it; the outer loop (Adam) does.
- Inner loss: softmax cross-entropy per example / K (utils.py xent); tf.gradients differentiates the
  sum over the N·K examples. The step sizes of App. A.1 (0.4, 0.1) are on that scale.
- Tasks: N characters, 2K instances each (first K adapt, last K measure), one random 90° rotation per
  class and task, also at test time (data_generator.py make_data_tensor).
"""

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import vmap

from maml.meta import inner_update

IMAGE = 28
BN_EPSILON = 1e-3  # tf.contrib.layers.batch_norm default
TRAIN_TASK_LIST = 200_000  # data_generator.py: num_total_batches for training
VAL_TASK_LIST = 600  # data_generator.py: num_total_batches for validation/test
TEST_TASKS = 600  # main.py: NUM_TEST_POINTS


# ----------------------------------------------------------------------------------------------- data

def load_images(path):
    """omniglot28.npz from scripts/prep_omniglot.py: pixels (1623, 20, 28, 28) uint8 as decode_png gives them."""
    with np.load(path) as data:
        return data["pixels"], [str(n) for n in data["characters"]]


def split_characters(characters, split):
    """data_generator.py: shuffle the character folders with random.seed(1); 1100 train, 100 val, rest test.

    os.listdir order is not specified, so the folders are sorted first (no evidence).
    Returns index arrays into the sorted list.
    """
    order = sorted(range(len(characters)), key=lambda i: characters[i])
    random.Random(split["seed"]).shuffle(order)
    train, val = split["train"], split["val"]
    return {"train": np.array(order[:train]), "val": np.array(order[train:train + val]),
            "test": np.array(order[train + val:])}


def rotated_dataset(pixels, device):
    """(4, characters, instances, 28, 28) float32: image = 1 - pixel/255 (inverted), rotated k·90°."""
    images = 1.0 - torch.from_numpy(pixels).float() / 255.0
    return torch.stack([torch.rot90(images, k, dims=(-2, -1)) for k in range(4)]).to(device)


def task_indices(seed, stream, index, pool, n_way, per_class, instances=20):
    """One task, fully determined by (seed, stream, index): characters, instances and rotations.

    stream 0: training list, 1: validation list, 2: test tasks (rotations included). The rotations of the
    training and validation lists are drawn again on every read, from stream 3 + list stream (TaskStream).
    """
    rng = np.random.default_rng([seed, stream, index])
    chars = pool[rng.choice(len(pool), n_way, replace=False)]
    inst = rng.random((n_way, instances)).argsort(axis=1)[:, :per_class]  # per_class distinct drawings
    rot = rng.integers(0, 4, n_way)
    return chars, inst, rot


def make_batch(dataset, chars, inst, rot, k):
    """(T, N) chars and rotations, (T, N, 2K) instances -> support/query images and labels.

    Labels are the class position 0..N-1; the first K instances of each class adapt, the last K measure.
    """
    device = dataset.device
    chars, inst, rot = (torch.as_tensor(a, device=device) for a in (chars, inst, rot))
    images = dataset[rot[:, :, None], chars[:, :, None], inst]  # (T, N, 2K, 28, 28)
    t, n = chars.shape
    labels = torch.arange(n, device=device).view(1, n, 1).expand(t, n, 2 * k)

    def part(sl):
        return (images[:, :, sl].reshape(t, n * k, 1, IMAGE, IMAGE), labels[:, :, sl].reshape(t, n * k))

    xs, ys = part(slice(0, k))
    xq, yq = part(slice(k, 2 * k))
    return xs, ys, xq, yq


class TaskStream:
    """Training/validation tasks as the official queue serves them: a fixed list read in a cycle.

    Task j of the list always has the same characters and instances; rotations are drawn again each
    time the task is read (tf.multinomial runs in the graph), here from (seed, draw number).
    """

    def __init__(self, pool, config, stream, length):
        self.pool, self.stream, self.length = pool, stream, length
        self.seed = config["training"]["task_seed"]
        self.n, self.k = config["task"]["n_way"], config["task"]["k_shot"]

    def batch(self, dataset, start, count):
        chars, inst = zip(*(task_indices(self.seed, self.stream, draw % self.length, self.pool, self.n,
                                         2 * self.k)[:2] for draw in range(start, start + count)))
        # One generator per batch for the rotations, keyed by the first draw: still a function of the
        # position in the stream, so a resumed run draws the same rotations.
        rot = np.random.default_rng([self.seed, 3 + self.stream, start]).integers(0, 4, (count, self.n))
        return make_batch(dataset, np.stack(chars), np.stack(inst), rot, self.k)


def test_batch(dataset, pool, config, start, count):
    """Test tasks: characters, instances and rotations fixed by (evaluation seed, task number)."""
    n, k, seed = config["task"]["n_way"], config["task"]["k_shot"], config["evaluation"]["seed"]
    parts = [task_indices(seed, 2, j, pool, n, 2 * k) for j in range(start, start + count)]
    return make_batch(dataset, *(np.stack(p) for p in zip(*parts)), k)


# ---------------------------------------------------------------------------------------------- model

def _truncated_normal(shape, std, generator):
    out = torch.empty(shape)
    torch.nn.init.trunc_normal_(out, std=std, a=-2 * std, b=2 * std, generator=generator)
    return out


def init_parameters(config, generator=None):
    """Weights as in maml.py; beta<i> are the batch-norm offsets (zeros, not adapted in the inner loop)."""
    model, n_way = config["model"], config["task"]["n_way"]
    params = {}
    if model["type"] == "conv":
        f = model["filters"]
        channels = [1, f, f, f, f]
        for i in range(4):
            w = torch.empty(f, channels[i], 3, 3)
            # xavier_initializer_conv2d (uniform): fan_in = 9·in, fan_out = 9·out, as torch computes it.
            torch.nn.init.xavier_uniform_(w, generator=generator)
            params[f"conv{i + 1}"] = w
            params[f"b{i + 1}"] = torch.zeros(f)
            params[f"beta{i}"] = torch.zeros(f)
        # Omniglot: tf.random_normal([dim_hidden, dim_output]) (stddev 1).
        params["w5"] = torch.randn(f, n_way, generator=generator)
        params["b5"] = torch.zeros(n_way)
    elif model["type"] == "fc":
        sizes = [IMAGE * IMAGE, *model["hidden"], n_way]
        for i in range(len(sizes) - 1):
            params[f"w{i + 1}"] = _truncated_normal((sizes[i], sizes[i + 1]), 0.01, generator)
            params[f"b{i + 1}"] = torch.zeros(sizes[i + 1])
            if i < len(sizes) - 2:
                params[f"beta{i}"] = torch.zeros(sizes[i + 1])
    else:
        raise ValueError(f"Unknown model type: {model['type']}")
    return torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in params.items()})


def is_adapted(name):
    """The inner loop adapts the official 'weights'; the batch-norm offsets are outside them."""
    return not name.startswith("beta")


def _same_pad(x, stride=2, kernel=3):
    """TensorFlow 'SAME' padding: the extra row/column goes to the bottom/right."""
    size = x.shape[-1]
    out = math.ceil(size / stride)
    total = max((out - 1) * stride + kernel - size, 0)
    return F.pad(x, (total // 2, total - total // 2, total // 2, total - total // 2))


def _batch_norm(h, beta, dims):
    mean = h.mean(dims, keepdim=True)
    var = h.var(dims, unbiased=False, keepdim=True)
    shape = [1] * h.dim()
    shape[1] = -1
    return (h - mean) / torch.sqrt(var + BN_EPSILON) + beta.view(shape)


def forward(params, x, model_type):
    """Logits for one task: x is (M, 1, 28, 28)."""
    if model_type == "conv":
        h = x
        for i in range(4):
            h = F.conv2d(_same_pad(h), params[f"conv{i + 1}"], params[f"b{i + 1}"], stride=2)
            h = F.relu(_batch_norm(h, params[f"beta{i}"], (0, 2, 3)))
        return h.mean((2, 3)) @ params["w5"] + params["b5"]
    h = x.flatten(1)
    layers = sum(1 for name in params if name.startswith("w"))
    for i in range(layers - 1):
        h = F.relu(_batch_norm(h @ params[f"w{i + 1}"] + params[f"b{i + 1}"], params[f"beta{i}"], (0,)))
    return h @ params[f"w{layers}"] + params[f"b{layers}"]


def task_loss(logits, labels, k):
    """utils.py xent: softmax cross-entropy / K, summed over the N·K examples (tf.gradients sums)."""
    return F.cross_entropy(logits, labels, reduction="sum") / k


# ------------------------------------------------------------------------------- task-parallel MAML

def _split(params, tasks):
    adapted = {n: p.expand(tasks, *p.shape) for n, p in params.items() if is_adapted(n)}
    shared = {n: p for n, p in params.items() if not is_adapted(n)}
    return adapted, shared


def _logits(adapted, shared, x, model_type):
    return vmap(lambda p, xi: forward({**p, **shared}, xi, model_type))(adapted, x)


def _per_task_loss(logits, labels, k):
    return vmap(lambda lg, lb: task_loss(lg, lb, k))(logits, labels)


def _accuracy(logits, labels):
    return (logits.argmax(-1) == labels).float().mean(-1)


def meta_objective(params, config, batch, first_order=None):
    """total_losses2[num_updates-1] (mean over tasks) plus the official training summaries.

    Returns (loss, {pre_loss, post_loss, pre_accuracy, post_accuracy}); pre_* on the support set
    before adapting (total_loss1, total_accuracy1), post_* on the query set after num_updates steps.
    """
    train, model_type, k = config["training"], config["model"]["type"], config["task"]["k_shot"]
    first_order = train["first_order"] if first_order is None else first_order
    xs, ys, xq, yq = batch
    adapted, shared = _split(params, len(xs))
    logits = _logits(adapted, shared, xs, model_type)
    pre_losses = _per_task_loss(logits, ys, k)
    pre_accuracy = _accuracy(logits, ys).mean()
    losses = pre_losses
    for step in range(train["inner_steps"]):
        if step:
            losses = _per_task_loss(_logits(adapted, shared, xs, model_type), ys, k)
        adapted = inner_update(adapted, losses.sum(), train["alpha"], first_order)
    query = _logits(adapted, shared, xq, model_type)
    loss = _per_task_loss(query, yq, k).mean()
    return loss, {"pre_loss": pre_losses.detach().mean(), "post_loss": loss.detach(),
                  "pre_accuracy": pre_accuracy.detach(), "post_accuracy": _accuracy(query, yq).mean().detach()}


def adaptation_accuracy(params, config, batch, steps, alpha):
    """main.py test(): accuracy on the support set before adapting (step 0), then on the query set after
    1..steps updates of size alpha on the same support set. Returns (tasks, steps + 1) on the CPU."""
    model_type, k = config["model"]["type"], config["task"]["k_shot"]
    xs, ys, xq, yq = batch
    detached = {n: p.detach() for n, p in params.items()}
    adapted, shared = _split(detached, len(xs))
    adapted = {n: p.clone().requires_grad_() for n, p in adapted.items()}
    with torch.no_grad():
        columns = [_accuracy(_logits(adapted, shared, xs, model_type), ys)]
    for _ in range(steps):
        losses = _per_task_loss(_logits(adapted, shared, xs, model_type), ys, k)
        adapted = inner_update(adapted, losses.sum(), alpha, first_order=True)
        adapted = {n: p.detach().requires_grad_() for n, p in adapted.items()}
        with torch.no_grad():
            columns.append(_accuracy(_logits(adapted, shared, xq, model_type), yq))
    return torch.stack(columns, dim=1).cpu().numpy()


def evaluate(params, config, dataset, pool, batch_tasks=50):
    """600 test tasks (main.py NUM_TEST_POINTS), steps 0..evaluation.steps; accuracy per task and step."""
    settings = config["evaluation"]
    rows = []
    for start in range(0, settings["tasks"], batch_tasks):
        count = min(batch_tasks, settings["tasks"] - start)
        batch = test_batch(dataset, pool, config, start, count)
        rows.append(adaptation_accuracy(params, config, batch, settings["steps"], settings["alpha"]))
    return np.concatenate(rows)


def official_interval(accuracies):
    """main.py test(): mean, std (ddof = 0) and ci95 = 1.96·std/sqrt(n), per step."""
    a = np.asarray(accuracies, dtype=np.float64)
    mean, std = a.mean(0), a.std(0)
    return {"mean": mean.tolist(), "std": std.tolist(), "ci95": (1.96 * std / np.sqrt(len(a))).tolist(),
            "n": len(a)}
