import torch
from torch import nn
from typing import cast

from eegconformer_repro.config import ModelConfig
from eegconformer_repro.model import build_model

NAME = "gap_head"
STATUS = "active"
CONFIGS = {"default": {"n_filters_time": 8, "num_heads": 2}}


class _GapHead(nn.Module):
    def __init__(self, n_filters_time: int, hidden: int):
        super().__init__()
        self.projection = nn.Linear(n_filters_time, hidden)
        self.activation = nn.ELU()
        self.drop = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=1)
        return self.drop(self.activation(self.projection(pooled)))


def build(config: ModelConfig) -> nn.Module:
    model = build_model(config)
    final_layer = cast(nn.Linear, model.final_layer)
    setattr(model, "fc", _GapHead(config.n_filters_time, final_layer.in_features))
    return model
