import pytest

from eegconformer_repro.verdict import (
    FINAL_SEEDS,
    MEAN_ACCURACY_RANGE_PERCENT,
    MIN_SUBJECTS_WITHIN_TOLERANCE,
    SUBJECT_TOLERANCE_POINTS,
    SubjectReading,
    judge,
)

PAPER_PERCENT = {
    "S01": 88.19,
    "S02": 61.46,
    "S03": 93.40,
    "S04": 78.13,
    "S05": 52.08,
    "S06": 65.28,
    "S07": 92.36,
    "S08": 88.19,
    "S09": 88.89,
}


def reading(subject: str, best_accuracy: list[float]) -> SubjectReading:
    return SubjectReading(
        subject=subject,
        best_accuracy=best_accuracy,
        paper_accuracy_percent=PAPER_PERCENT[subject],
    )


def at_paper_accuracy(deviations: dict[str, float], seeds: int = 1) -> list[SubjectReading]:
    return [
        reading(subject, [(PAPER_PERCENT[subject] + deviations.get(subject, 0.0)) / 100] * seeds)
        for subject in PAPER_PERCENT
    ]


def flat(accuracy: float, seeds: int = 1) -> list[SubjectReading]:
    return [reading(subject, [accuracy] * seeds) for subject in PAPER_PERCENT]


def paper_mean_percent(excluding: tuple[str, ...] = ()) -> float:
    kept = [value for subject, value in PAPER_PERCENT.items() if subject not in excluding]
    return sum(kept) / len(kept)


def test_criteria_are_the_spec_numbers():
    assert MEAN_ACCURACY_RANGE_PERCENT == (75.5, 81.0)
    assert SUBJECT_TOLERANCE_POINTS == 10.0
    assert MIN_SUBJECTS_WITHIN_TOLERANCE == 7
    assert FINAL_SEEDS == 3


def test_mean_accuracy_on_either_boundary_is_in_range():
    assert judge(flat(0.755)).mean_in_range is True
    assert judge(flat(0.81)).mean_in_range is True


def test_mean_accuracy_outside_the_range_is_not_in_range():
    assert judge(flat(0.7549)).mean_in_range is False
    assert judge(flat(0.8101)).mean_in_range is False


def test_deviation_of_exactly_ten_points_counts_as_within_tolerance():
    deviations = {"S01": 10.0, "S02": -10.0, "S04": 10.0, "S05": -10.0}
    judgement = judge(at_paper_accuracy(deviations))
    assert judgement.subjects_within_tolerance == 9
    assert judgement.tolerance_met is True


def test_deviation_just_over_ten_points_is_outside_tolerance():
    deviations = {"S01": 10.01, "S02": -10.01, "S04": 10.01, "S05": -10.01}
    judgement = judge(at_paper_accuracy(deviations))
    assert judgement.subjects_within_tolerance == 5
    assert judgement.tolerance_met is False


def test_seven_of_nine_within_tolerance_is_enough():
    deviations = {"S01": -12.0, "S02": 15.0}
    judgement = judge(at_paper_accuracy(deviations))
    assert judgement.subjects_within_tolerance == 7
    assert judgement.tolerance_met is True


def test_six_of_nine_within_tolerance_is_not_enough():
    deviations = {"S01": -12.0, "S02": 15.0, "S03": -11.0}
    judgement = judge(at_paper_accuracy(deviations))
    assert judgement.subjects_within_tolerance == 6
    assert judgement.tolerance_met is False


def test_pass_requires_both_criteria_on_all_nine_subjects():
    assert judge(at_paper_accuracy({"S05": -20.0, "S06": 20.0, "S07": -20.0})).verdict == "failed"
    assert judge(flat(0.70)).verdict == "failed"
    assert judge(flat(0.85)).verdict == "failed"
    assert judge(at_paper_accuracy({})).verdict == "passed"


def test_missing_subjects_make_the_verdict_incomplete_regardless_of_numbers():
    readings = [item for item in at_paper_accuracy({}) if item.subject != "S03"]

    judgement = judge(readings)

    assert judgement.verdict == "incomplete"
    assert judgement.stage == "preliminary"
    assert judgement.missing_subjects == ("S03",)
    assert judgement.mean_accuracy_percent == pytest.approx(paper_mean_percent(("S03",)), abs=0.01)
    assert judgement.mean_in_range is True
    assert judgement.tolerance_met is True


def test_no_results_at_all_is_incomplete_not_an_error():
    judgement = judge([])
    assert judgement.verdict == "incomplete"
    assert judgement.missing_subjects == tuple(PAPER_PERCENT)
    assert judgement.mean_accuracy_percent is None
    assert judgement.mean_in_range is False
    assert judgement.subjects_within_tolerance == 0
    assert judgement.tolerance_met is False


def test_single_seed_readings_are_preliminary_and_three_seeds_are_final():
    assert judge(flat(0.78)).stage == "preliminary"
    assert judge(flat(0.78, seeds=2)).stage == "preliminary"
    assert judge(flat(0.78, seeds=FINAL_SEEDS)).stage == "final"
    assert judge(flat(0.78, seeds=4)).stage == "final"

    mixed = [
        reading(subject, [0.78] * (FINAL_SEEDS if subject == "S01" else 1))
        for subject in PAPER_PERCENT
    ]
    assert judge(mixed).stage == "preliminary"


def test_final_verdict_needs_all_nine_subjects_even_with_three_seeds_each():
    readings = [item for item in flat(0.78, seeds=FINAL_SEEDS) if item.subject != "S09"]
    assert judge(readings).stage == "preliminary"


def test_multi_seed_readings_are_judged_on_the_seed_mean():
    readings = at_paper_accuracy({})
    readings[3] = reading("S04", [0.60, 0.85, 0.725])

    judgement = judge(readings)

    assert judgement.subjects_within_tolerance == 9
    expected = (paper_mean_percent(("S04",)) * 8 + 72.5) / 9
    assert judgement.mean_accuracy_percent == pytest.approx(expected, abs=0.01)


def test_subject_reading_reports_deviation_in_percentage_points():
    assert reading("S04", [0.6813]).deviation_points == -10.0
    assert reading("S04", [0.6813]).within_tolerance is True
    assert reading("S04", [0.68, 0.70]).mean_best_accuracy == pytest.approx(0.69)
    assert reading("S04", [0.68, 0.70]).deviation_points == pytest.approx(-9.13)


def test_subject_reading_reports_the_deviation_of_the_displayed_mean():
    target = reading("S05", [156 / 288, 148 / 288, 155 / 288])

    assert target.mean_best_accuracy_percent == 53.13
    assert target.deviation_points == pytest.approx(1.05)
