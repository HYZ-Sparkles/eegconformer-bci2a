from dataclasses import dataclass
from math import pi

import torch
from torch import Tensor

from eegconformer_repro.config import ModelConfig


@dataclass(frozen=True)
class Split:
    x: Tensor
    y: Tensor


@dataclass(frozen=True)
class Windows:
    train: Split
    test: Split


def toy_windows(
    model: ModelConfig,
    seed: int,
    n_train: int = 288,
    n_test: int = 288,
) -> Windows:
    generator = torch.Generator().manual_seed(seed)
    return Windows(
        train=_toy_session(model, n_train, generator),
        test=_toy_session(model, n_test, generator),
    )


def _toy_session(model: ModelConfig, n_trials: int, generator: torch.Generator) -> Split:
    labels = torch.arange(n_trials) % model.n_outputs
    labels = labels[torch.randperm(n_trials, generator=generator)]
    x = torch.randn(n_trials, model.n_chans, model.n_times, generator=generator)
    time = torch.linspace(0.0, 1.0, model.n_times)
    phase = torch.rand(n_trials, 1, generator=generator) * 2 * pi
    for category in range(model.n_outputs):
        mask = labels == category
        rhythm = torch.sin(2 * pi * (category + 1) * 3.0 * time + phase[mask]).unsqueeze(1)
        x[mask] += 0.4 * rhythm
    return Split(x=x, y=labels)
