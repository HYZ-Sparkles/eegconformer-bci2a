from torch import nn
from torch.nn import functional

from eegconformer_repro.config import ModelConfig
from eegconformer_repro.model import build_model

LOSS_SCALE = 2.0

NAME = "loss_only"
STATUS = "active"
CONFIGS = {"default": {"hooks": {"loss": {"scale": LOSS_SCALE}}}}
HOOKS = ("loss",)


def build(config: ModelConfig) -> nn.Module:
    return build_model(config)


def loss(logits, target, config):
    return functional.cross_entropy(logits, target) * LOSS_SCALE
