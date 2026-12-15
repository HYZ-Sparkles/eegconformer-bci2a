import torch
from torch import nn

from eegconformer_repro.config import ModelConfig
from eegconformer_repro.model import build_model

NAME = "batch_leak"
STATUS = "negative"
CONFIGS = {"default": {}}


class _BatchCentered(nn.Module):
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x - x.mean(dim=0, keepdim=True))


def build(config: ModelConfig) -> nn.Module:
    return _BatchCentered(build_model(config))
