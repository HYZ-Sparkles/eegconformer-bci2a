import csv
import io
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional

from eegconformer_repro.augment import METHOD, segment_and_recombine
from eegconformer_repro.cli import main
from eegconformer_repro.config import ModelConfig, TrainingConfig
from eegconformer_repro.data import toy_windows
from eegconformer_repro.metrics import kappa
from eegconformer_repro.model import build_model
from eegconformer_repro.train import CURVE_COLUMNS, run_training, tiny_model_config


def tiny_config(**overrides) -> TrainingConfig:
    base = TrainingConfig(
        subject="S01",
        seed=0,
        epochs=2,
        batch_size=72,
        device="cpu",
        model=tiny_model_config(ModelConfig()),
    )
    return replace(base, **overrides)


def read_curve(output_dir: Path) -> list[dict[str, str]]:
    with (output_dir / "curve.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_metrics(output_dir: Path) -> dict:
    return json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))


def test_training_config_defaults_are_paper_settings():
    config = TrainingConfig(subject="S01", seed=0)
    assert config.epochs == 2000
    assert config.batch_size == 72
    assert config.learning_rate == 2e-4
    assert config.betas == (0.5, 0.999)
    assert config.weight_decay == 0.0
    assert config.sr_segments == 8
    assert config.model == ModelConfig()


def test_one_training_step_with_augmentation_keeps_shapes_and_finite_loss():
    model_config = tiny_model_config(ModelConfig())
    model = build_model(model_config)
    windows = toy_windows(model_config, 0, n_train=72, n_test=72)
    real = windows.train
    augmented = segment_and_recombine(
        real,
        n_augmented=72,
        n_classes=model_config.n_outputs,
        segments=8,
        rng=np.random.RandomState(0),
    )

    logits = model(torch.cat((real.x, augmented.x)))
    loss = functional.cross_entropy(logits, torch.cat((real.y, augmented.y)))
    loss.backward()

    assert logits.shape == (144, model_config.n_outputs)
    assert torch.isfinite(loss)
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_training_entry_writes_curve_and_metrics(tmp_path):
    config = tiny_config()
    run_training(config, toy_windows(config.model, config.seed, n_train=72, n_test=72), tmp_path)

    rows = read_curve(tmp_path)
    metrics = read_metrics(tmp_path)

    assert list(rows[0]) == list(CURVE_COLUMNS)
    assert [int(row["epoch"]) for row in rows] == [1, 2]
    accuracies = [float(row["test_accuracy"]) for row in rows]
    assert metrics["best"]["test_accuracy"] == max(accuracies)
    assert metrics["best"]["test_accuracy"] >= accuracies[-1]
    assert metrics["best"]["epoch"] == accuracies.index(max(accuracies)) + 1
    assert metrics["best"]["kappa"] == pytest.approx(kappa(metrics["best"]["test_accuracy"], 4))
    assert metrics["last"]["test_accuracy"] == accuracies[-1]
    assert metrics["last"]["kappa"] == pytest.approx(kappa(accuracies[-1], 4))
    assert metrics["mean_test_accuracy"] == pytest.approx(sum(accuracies) / len(accuracies))
    assert metrics["epochs_completed"] == config.epochs
    assert metrics["subject"] == "S01"
    assert metrics["seed"] == 0
    assert metrics["config"]["learning_rate"] == 2e-4
    assert metrics["parameters"]["total"] > 0
    assert metrics["parameters"]["head_first_layer"] > 0
    assert metrics["parameters"]["notes"] != []
    assert metrics["flops"]["per_window"] > 0
    assert metrics["flops"]["device"] == metrics["memory"]["device"]
    assert metrics["flops"]["scope"]
    assert metrics["timing"]["epoch_seconds"] == pytest.approx(
        [float(row["epoch_seconds"]) for row in rows]
    )
    assert metrics["timing"]["total_seconds"] > 0
    assert metrics["memory"]["device"] == "cpu"
    assert metrics["memory"]["max_gpu_bytes"] is None
    assert metrics["augmentation"]["method"] == METHOD
    assert metrics["augmentation"]["segments"] == 8
    assert metrics["augmentation"]["segment_samples"] == 125
    assert metrics["augmentation"]["trials_per_step"] == 72
    assert metrics["environment"]["torch"]


def test_training_metrics_record_data_provenance(tmp_path):
    config = tiny_config()
    provenance = {"source": "bciciv2a", "subject": "S01"}
    run_training(
        config,
        toy_windows(config.model, config.seed, n_train=72, n_test=72),
        tmp_path,
        provenance,
    )
    assert read_metrics(tmp_path)["data"] == provenance


def test_training_metrics_mark_unspecified_provenance(tmp_path):
    config = tiny_config()
    run_training(config, toy_windows(config.model, config.seed, n_train=72, n_test=72), tmp_path)
    assert read_metrics(tmp_path)["data"] == {"source": "unspecified"}


def test_curve_losses_are_finite_and_positive(tmp_path):
    config = tiny_config()
    run_training(config, toy_windows(config.model, config.seed, n_train=72, n_test=72), tmp_path)
    for row in read_curve(tmp_path):
        assert float(row["train_loss"]) > 0
        assert float(row["test_loss"]) > 0
        assert 0.0 <= float(row["train_accuracy"]) <= 1.0
        assert 0.0 <= float(row["test_accuracy"]) <= 1.0


def test_training_metrics_record_confusion_matrices_for_best_and_last_epoch(tmp_path):
    config = tiny_config(epochs=2)
    n_test = 72
    run_training(config, toy_windows(config.model, config.seed, n_train=72, n_test=n_test), tmp_path)

    metrics = read_metrics(tmp_path)
    for reading in (metrics["best"], metrics["last"]):
        confusion = reading["confusion"]
        assert len(confusion) == 4
        assert all(len(row) == 4 for row in confusion)
        assert sum(sum(row) for row in confusion) == n_test
        assert reading["test_accuracy"] == pytest.approx(
            sum(confusion[i][i] for i in range(4)) / n_test
        )
        per_class = reading["per_class_accuracy"]
        assert len(per_class) == 4
        assert all(0.0 <= value <= 1.0 for value in per_class)
        assert sum(per_class) / 4 == pytest.approx(reading["test_accuracy"])


def test_same_seed_reproduces_curve_on_cpu(tmp_path):
    config = tiny_config(epochs=3)
    windows = toy_windows(config.model, config.seed, n_train=72, n_test=72)
    run_training(config, windows, tmp_path / "first")
    run_training(config, windows, tmp_path / "second")

    def deterministic_columns(output_dir: Path) -> list[tuple]:
        return [
            (
                row["epoch"],
                row["train_loss"],
                row["train_accuracy"],
                row["test_loss"],
                row["test_accuracy"],
            )
            for row in read_curve(output_dir)
        ]

    assert deterministic_columns(tmp_path / "first") == deterministic_columns(tmp_path / "second")
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_train_command_runs_training_and_reports_best(tmp_path):
    output = io.StringIO()
    assert main(
        [
            "train",
            "--subject",
            "S01",
            "--seed",
            "0",
            "--epochs",
            "1",
            "--tiny-model",
            "--toy-data",
            "--output",
            str(tmp_path),
        ],
        output,
    ) == 0

    output_dir = tmp_path / "S01" / "seed-0"
    assert len(read_curve(output_dir)) == 1
    metrics = read_metrics(output_dir)
    assert metrics["config"]["epochs"] == 1
    assert metrics["data"]["source"] == "toy"
    assert "S01" in output.getvalue()
    assert "seed 0" in output.getvalue()


def test_exclusive_timing_records_exclusive_window_and_compare_recognizes_it(tmp_path):
    from eegconformer_repro.compare import Measured, _sampling
    from eegconformer_repro.train import METRICS_FILE

    config = TrainingConfig(
        subject="S01",
        seed=0,
        epochs=1,
        device="cpu",
        model=tiny_model_config(ModelConfig()),
    )
    windows = toy_windows(config.model, config.seed)

    default_dir = tmp_path / "default"
    run_training(config, windows, default_dir)
    default_metrics = json.loads((default_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert default_metrics["timing"]["gpu_slots"] is None
    assert default_metrics["timing"]["exclusive_window"] is None

    exclusive_dir = tmp_path / "exclusive"
    run_training(config, windows, exclusive_dir, exclusive_timing=True)
    exclusive_metrics = json.loads((exclusive_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert exclusive_metrics["timing"]["gpu_slots"] == 1
    assert exclusive_metrics["timing"]["exclusive_window"] is True

    measured = Measured(
        parameters=None,
        flops=None,
        gpu_bytes=None,
        total_seconds=10.0,
        epochs=1,
        gpu_slots=exclusive_metrics["timing"]["gpu_slots"],
        exclusive_window=exclusive_metrics["timing"]["exclusive_window"],
        ledger=None,
        spec_version=None,
        spec_commit=None,
        epoch_seconds=(),
        anchor_epochs=(),
        anchor_seconds=(),
        anchor_total_seconds=None,
        anchor_config=None,
    )
    assert _sampling(measured) == "exclusive_window"


def test_cli_parses_exclusive_timing_flag():
    from eegconformer_repro.cli import build_parser

    parser = build_parser()
    assert parser.parse_args(["train", "--subject", "S01", "--seed", "0"]).exclusive_timing is False
    assert (
        parser.parse_args(
            ["train", "--subject", "S01", "--seed", "0", "--exclusive-timing"]
        ).exclusive_timing
        is True
    )
    assert parser.parse_args(["batch", "--exclusive-timing"]).exclusive_timing is True
