"""Task sampling and task-parallel regression for Sec. 5.1."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.func import functional_call, vmap

from maml.meta import inner_update


@dataclass
class Tasks:
    amplitude: torch.Tensor
    phase: torch.Tensor
    x: torch.Tensor

    def targets(self, x):
        return self.amplitude * torch.sin(x - self.phase)

    def features(self, x, oracle):
        if oracle:
            return torch.cat((x, self.amplitude.expand_as(x), self.phase.expand_as(x)), dim=-1)
        return x

    def subset(self, index, device):
        return Tasks(*(t[index].to(device) for t in (self.amplitude, self.phase, self.x)))

    def to(self, device):
        return Tasks(self.amplitude.to(device), self.phase.to(device), self.x.to(device))


def sample_tasks(task, count, points, generator, *, x_range=None):
    """A ~ U[amplitude], phase ~ U[phase], x ~ U[x] (cbfinn/maml data_generator.py, lines 165-173).

    Draws on the generator's device. Training and evaluation use CPU generators, so a seed gives the
    same tasks on every machine.
    """
    def uniform(bounds, shape):
        return torch.empty(shape, device=generator.device).uniform_(*bounds, generator=generator)

    shape = (count, 1, 1)
    return Tasks(uniform(task["amplitude"], shape), uniform(task["phase"], shape),
                 uniform(x_range or task["x"], (count, points, 1)))


def build_model(config):
    layers = []
    inputs = config["inputs"]
    for width in config["hidden"]:
        layers.extend((nn.Linear(inputs, width), nn.ReLU()))
        inputs = width
    model = nn.Sequential(*layers, nn.Linear(inputs, 1))
    init = config.get("init", "pytorch")
    if init == "official":
        # cbfinn/maml construct_fc_weights: tf.truncated_normal(stddev=0.01), zero biases.
        # TensorFlow redraws values beyond two standard deviations.
        for layer in model:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=.01, a=-.02, b=.02)
                nn.init.zeros_(layer.bias)
    elif init != "pytorch":
        raise ValueError(f"Unknown initialization: {init}")
    return model


def task_parameters(model, count):
    # Separate task axis for autograd; outer gradients still flow to shared weights.
    return {name: p.expand(count, *p.shape) for name, p in model.named_parameters()}


def predict(model, params, x):
    return vmap(lambda p, inputs: functional_call(model, p, (inputs,)))(params, x)


def adapt(model, params, inputs, y, alpha, first_order):
    """One inner step per task. Returns the new parameters and the mean support loss before it."""
    # Sum the per-task MSEs: each task takes a step of size alpha, independent of batch size.
    per_task = (predict(model, params, inputs) - y).square().mean(dim=(1, 2))
    return inner_update(params, per_task.sum(), alpha, first_order), per_task.detach().mean()


def training_loss(model, config, tasks):
    """Return (loss to minimize, pre-update support loss), as total_losses2 / total_loss1 in cbfinn/maml."""
    train = config["training"]
    k = train["support_points"]
    x = tasks.x[:, :k]
    y = tasks.targets(x)
    if not train["inner_steps"]:  # pretrained and oracle: plain regression on the K points
        loss = (model(tasks.features(x, config["model"].get("oracle", False))) - y).square().mean()
        return loss, loss.detach()
    params = task_parameters(model, len(x))
    pre_update = None
    for _ in range(train["inner_steps"]):
        params, support_loss = adapt(model, params, x, y, train["alpha"], train["first_order"])
        pre_update = support_loss if pre_update is None else pre_update
    query = tasks.x[:, k:]
    return (predict(model, params, query) - tasks.targets(query)).square().mean(), pre_update


def adaptation_curve(model, tasks, grid, k, alpha, steps, oracle=False):
    """Predict the same grid after 0..steps updates of size alpha on one fixed support per task.

    oracle: the model also receives (A, phase) and is adapted like the others, as main.py test() does
    with --baseline=oracle. alpha = 0 means no adaptation (only for experiments): the prediction is
    the same at every step.
    """
    grid = grid.expand(len(tasks.x), -1, -1)
    if alpha == 0:
        with torch.no_grad():
            output = model(tasks.features(grid, oracle))
        for _ in range(steps + 1):
            yield output
        return
    params = task_parameters(model, len(tasks.x))
    x = tasks.x[:, :k]
    y = tasks.targets(x)
    support, grid_inputs = tasks.features(x, oracle), tasks.features(grid, oracle)
    for step in range(steps + 1):
        with torch.no_grad():
            yield_value = predict(model, params, grid_inputs)
        yield yield_value
        if step < steps:
            params, _ = adapt(model, params, support, y, alpha, first_order=True)
            params = {name: p.detach().requires_grad_() for name, p in params.items()}
