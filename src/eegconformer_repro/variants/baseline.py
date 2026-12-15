from torch import nn

from eegconformer_repro.config import ModelConfig
from eegconformer_repro.model import build_model

NAME = "baseline"
STATUS = "active"
CONFIGS = {"default": {}}


def build(config: ModelConfig) -> nn.Module:
    return build_model(config)
