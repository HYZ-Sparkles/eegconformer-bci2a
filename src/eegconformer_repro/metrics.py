from dataclasses import asdict, dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Reading:
    epoch: int
    test_accuracy: float
    test_loss: float
    kappa: float
    confusion: list[list[int]]
    per_class_accuracy: list[float]


def confusion_matrix(labels: Tensor, predictions: Tensor, n_classes: int) -> list[list[int]]:
    cells = torch.bincount(labels * n_classes + predictions, minlength=n_classes * n_classes)
    return cells.reshape(n_classes, n_classes).tolist()


def per_class_accuracy(confusion: list[list[int]]) -> list[float]:
    accuracies = []
    for index, row in enumerate(confusion):
        total = sum(row)
        accuracies.append(row[index] / total if total else 0.0)
    return accuracies


def kappa(accuracy: float, n_classes: int) -> float:
    chance = 1.0 / n_classes
    return (accuracy - chance) / (1.0 - chance)


def summarize(
    accuracies: list[float],
    losses: list[float],
    confusions: list[list[list[int]]],
    n_classes: int,
) -> dict:
    readings = [
        Reading(
            epoch=index + 1,
            test_accuracy=accuracy,
            test_loss=losses[index],
            kappa=kappa(accuracy, n_classes),
            confusion=confusions[index],
            per_class_accuracy=per_class_accuracy(confusions[index]),
        )
        for index, accuracy in enumerate(accuracies)
    ]
    best = max(readings, key=lambda reading: (reading.test_accuracy, -reading.epoch))
    return {
        "best": asdict(best),
        "last": asdict(readings[-1]),
        "mean_test_accuracy": sum(accuracies) / len(accuracies),
    }
