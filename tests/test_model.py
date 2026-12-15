import pytest

from eegconformer_repro.config import ModelConfig
from eegconformer_repro.model import (
    HEAD_FIRST_LAYER,
    PAPER_HEAD_FIRST_LAYER_PARAMETERS,
    PAPER_PARAMETER_TOTAL,
    build_model,
    count_flops_per_window,
    parameter_breakdown,
    parameter_notes,
)


def test_model_config_defaults_are_paper_hyperparameters():
    config = ModelConfig()
    assert config.n_chans == 22
    assert config.n_times == 1000
    assert config.n_outputs == 4
    assert config.n_filters_time == 40
    assert config.filter_time_length == 25
    assert config.pool_time_length == 75
    assert config.pool_time_stride == 15
    assert config.drop_prob == 0.5
    assert config.num_layers == 6
    assert config.num_heads == 10
    assert config.att_drop_prob == 0.5


def test_paper_model_matches_paper_parameter_count():
    breakdown = parameter_breakdown(build_model(ModelConfig()))
    assert breakdown["total"] == PAPER_PARAMETER_TOTAL
    assert breakdown["head_first_layer"] == PAPER_HEAD_FIRST_LAYER_PARAMETERS
    assert breakdown["by_module"][HEAD_FIRST_LAYER.split(".")[0]] == 633_120
    assert parameter_notes(breakdown["total"]) == []


def test_parameter_breakdown_modules_sum_to_total():
    breakdown = parameter_breakdown(build_model(ModelConfig()))
    assert sum(breakdown["by_module"].values()) == breakdown["total"]


def test_parameter_notes_flag_non_paper_configuration():
    breakdown = parameter_breakdown(build_model(ModelConfig(n_filters_time=20, num_heads=2)))
    assert breakdown["total"] != PAPER_PARAMETER_TOTAL
    assert parameter_notes(breakdown["total"]) != []


def test_flops_are_counted_per_window():
    config = ModelConfig()
    flops = count_flops_per_window(build_model(config), config)
    assert flops > 0
