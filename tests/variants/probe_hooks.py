import torch
from torch import nn
from torch.nn import functional

from eegconformer_repro.config import ModelConfig
from eegconformer_repro.data import Split
from eegconformer_repro.model import build_model

LEARNING_RATE_SCALE = 0.5
LOSS_SCALE = 2.0
SCHEDULER_GAMMA = 0.5
BATCH_SIZE = 6

NAME = "probe_hooks"
STATUS = "active"
CONFIGS = {
    "default": {
        "batch_size": BATCH_SIZE,
        "hooks": {
            "optimizer": {"scale": LEARNING_RATE_SCALE},
            "loss": {"scale": LOSS_SCALE},
            "scheduler": {"gamma": SCHEDULER_GAMMA},
        },
    }
}
HOOKS = ("optimizer", "loss", "scheduler", "augment")
LEDGER = {"parameters": 789572, "flops": 62031680, "memory_bytes": 268435456, "seconds": 564.0}

CALLS: dict = {"optimizer": None, "augment": 0, "learning_rates": []}


class RecordingStep(torch.optim.lr_scheduler.StepLR):
    def step(self, *args, **kwargs):
        result = super().step(*args, **kwargs)
        CALLS["learning_rates"].append(self.get_last_lr()[0])
        return result


def reset() -> None:
    CALLS["optimizer"] = None
    CALLS["augment"] = 0
    CALLS["learning_rates"] = []


def build(config: ModelConfig) -> nn.Module:
    return build_model(config)


def optimizer(named_parameters, config):
    named = list(named_parameters)
    CALLS["optimizer"] = [name for name, _ in named]
    return torch.optim.Adam(
        [parameter for _, parameter in named],
        lr=config.learning_rate * LEARNING_RATE_SCALE,
        betas=config.betas,
        weight_decay=config.weight_decay,
    )


def loss(logits, target, config):
    return functional.cross_entropy(logits, target) * LOSS_SCALE


def scheduler(optimizer, config):
    return RecordingStep(optimizer, step_size=1, gamma=SCHEDULER_GAMMA)


def augment(split, rng, n_augmented, config):
    CALLS["augment"] += 1
    return Split(x=split.x[:n_augmented], y=split.y[:n_augmented])
