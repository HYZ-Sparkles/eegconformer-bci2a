import csv
from pathlib import Path

import pytest

from eegconformer_repro.metrics import kappa
from eegconformer_repro.paper import read_reference

TABLE2 = Path(__file__).resolve().parents[1] / "docs" / "paper" / "bci-iv-2a-table2.csv"
SUBJECTS = [f"S{index:02d}" for index in range(1, 10)]
AVERAGES_NOT_DERIVED_FROM_SUBJECTS = {"DRDA"}
PAPER_PAGE = "715"


def read_table2() -> dict[str, dict[str, str]]:
    with TABLE2.open(newline="", encoding="utf-8") as stream:
        return {row["method"]: row for row in csv.DictReader(stream)}


def subject_mean(row: dict[str, str]) -> float:
    return sum(float(row[subject]) for subject in SUBJECTS) / len(SUBJECTS)


def test_table2_averages_equal_subject_means():
    for method, row in read_table2().items():
        if method in AVERAGES_NOT_DERIVED_FROM_SUBJECTS:
            continue
        assert float(row["average"]) == pytest.approx(subject_mean(row), abs=0.01), method


def test_drda_average_disagrees_with_its_own_subject_mean():
    row = read_table2()["DRDA"]
    assert float(row["average"]) == pytest.approx(74.74, abs=0.01)
    assert subject_mean(row) == pytest.approx(74.6967, abs=1e-4)


def test_table2_kappas_follow_paper_formula():
    for method, row in read_table2().items():
        assert float(row["kappa"]) == pytest.approx(kappa(float(row["average"]) / 100, 4), abs=5e-4), method


def test_table2_conformer_row_is_the_reproduction_target():
    conformer = read_table2()["Conformer"]
    assert [conformer[subject] for subject in SUBJECTS] == [
        "88.19",
        "61.46",
        "93.40",
        "78.13",
        "52.08",
        "65.28",
        "92.36",
        "88.19",
        "88.89",
    ]
    assert conformer["average"] == "78.66"
    assert conformer["kappa"] == "0.7155"


def test_every_table2_row_cites_the_table_and_page_it_was_read_from():
    rows = read_table2()
    assert rows
    for method, row in rows.items():
        assert row["table"] == "II", method
        assert row["page"] == PAPER_PAGE, method


def test_conformer_reference_carries_subject_accuracies_average_kappa_and_page():
    reference = read_reference(TABLE2)
    assert reference.method == "Conformer"
    assert reference.location == "Table II，p.715，Conformer 行"
    assert reference.accuracy_percent == {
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
    assert reference.average_percent == 78.66
    assert reference.kappa == 0.7155


def test_reference_names_the_method_it_was_asked_for():
    with pytest.raises(ValueError, match="EEGNet"):
        read_reference(TABLE2, method="No such method")
    assert read_reference(TABLE2, method="EEGNet").average_percent == 74.50
