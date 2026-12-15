from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from eegconformer_repro.bciciv2a import SUBJECTS

MEAN_ACCURACY_RANGE_PERCENT = (75.5, 81.0)
SUBJECT_TOLERANCE_POINTS = 10.0
MIN_SUBJECTS_WITHIN_TOLERANCE = 7
FINAL_SEEDS = 3
REPORTED_DECIMALS = 2

Stage = Literal["preliminary", "final"]
Verdict = Literal["passed", "failed", "incomplete"]


@dataclass(frozen=True)
class SubjectReading:
    subject: str
    best_accuracy: list[float]
    paper_accuracy_percent: float

    @property
    def mean_best_accuracy(self) -> float:
        return float(np.mean(self.best_accuracy))

    @property
    def mean_best_accuracy_percent(self) -> float:
        return round(
            float(np.mean([to_percent(value) for value in self.best_accuracy])),
            REPORTED_DECIMALS,
        )

    @property
    def deviation_points(self) -> float:
        return round(self.mean_best_accuracy_percent - self.paper_accuracy_percent, REPORTED_DECIMALS)

    @property
    def within_tolerance(self) -> bool:
        return abs(self.deviation_points) <= SUBJECT_TOLERANCE_POINTS


@dataclass(frozen=True)
class Judgement:
    stage: Stage
    verdict: Verdict
    missing_subjects: tuple[str, ...]
    mean_accuracy_percent: float | None
    mean_in_range: bool
    subjects_within_tolerance: int
    tolerance_met: bool


def to_percent(accuracy: float) -> float:
    return round(accuracy * 100, REPORTED_DECIMALS)


def judge(readings: Sequence[SubjectReading]) -> Judgement:
    by_subject = {reading.subject: reading for reading in readings}
    present = [by_subject[subject] for subject in SUBJECTS if subject in by_subject]
    missing = tuple(subject for subject in SUBJECTS if subject not in by_subject)

    if present:
        mean_percent = round(
            float(np.mean([reading.mean_best_accuracy_percent for reading in present])),
            REPORTED_DECIMALS,
        )
    else:
        mean_percent = None
    mean_in_range = (
        mean_percent is not None
        and MEAN_ACCURACY_RANGE_PERCENT[0] <= mean_percent <= MEAN_ACCURACY_RANGE_PERCENT[1]
    )
    within = sum(reading.within_tolerance for reading in present)
    tolerance_met = within >= MIN_SUBJECTS_WITHIN_TOLERANCE

    if missing:
        verdict: Verdict = "incomplete"
    elif mean_in_range and tolerance_met:
        verdict = "passed"
    else:
        verdict = "failed"
    stage: Stage = (
        "final"
        if not missing and all(len(reading.best_accuracy) >= FINAL_SEEDS for reading in present)
        else "preliminary"
    )
    return Judgement(
        stage=stage,
        verdict=verdict,
        missing_subjects=missing,
        mean_accuracy_percent=mean_percent,
        mean_in_range=mean_in_range,
        subjects_within_tolerance=within,
        tolerance_met=tolerance_met,
    )
