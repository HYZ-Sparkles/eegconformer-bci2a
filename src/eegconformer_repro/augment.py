import numpy as np
import torch
from torch import Tensor

from eegconformer_repro.data import Split

METHOD = "segment-and-recombination"


def trials_per_class(n_augmented: int, n_classes: int) -> int:
    per_class = n_augmented // n_classes
    if per_class < 1:
        raise ValueError(f"{n_augmented} 个增强试次不足以让 {n_classes} 个类别各取一份")
    return per_class


def segment_and_recombine(
    split: Split,
    n_augmented: int,
    n_classes: int,
    segments: int,
    rng: np.random.RandomState,
) -> Split:
    n_times = split.x.shape[-1]
    if n_times % segments:
        raise ValueError(f"{segments} 段无法均分 {n_times} 个采样点")
    segment_length = n_times // segments
    per_class = trials_per_class(n_augmented, n_classes)

    data = torch.empty((per_class * n_classes, *split.x.shape[1:]), dtype=split.x.dtype)
    labels = torch.empty(per_class * n_classes, dtype=split.y.dtype)
    for category in range(n_classes):
        sources = torch.nonzero(split.y == category).flatten()
        if len(sources) == 0:
            raise ValueError(f"类别 {category} 在训练集中没有试次，无法做 S&R 增强")
        for index in range(per_class):
            row = category * per_class + index
            for segment in range(segments):
                source = sources[int(rng.randint(len(sources)))]
                window = slice(segment * segment_length, (segment + 1) * segment_length)
                data[row, ..., window] = split.x[source, ..., window]
            labels[row] = category

    order = torch.as_tensor(rng.permutation(len(data)))
    return Split(x=data[order], y=labels[order])
