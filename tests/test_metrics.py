import pytest

from eegconformer_repro.metrics import kappa


def test_kappa_reaches_paper_value_for_paper_accuracy():
    assert kappa(0.7866, 4) == pytest.approx(0.7155, abs=1e-4)


def test_kappa_is_zero_at_random_level():
    assert kappa(0.25, 4) == pytest.approx(0.0)


def test_kappa_is_one_at_perfect_accuracy():
    assert kappa(1.0, 4) == pytest.approx(1.0)
