import csv
import io
import json
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import eegconformer_repro.train as train_module
from eegconformer_repro.cli import main
from eegconformer_repro.config import ModelConfig, TrainingConfig
from eegconformer_repro.data import toy_windows
from eegconformer_repro.train import (
    CHECKPOINT_FILE,
    CURVE_FILE,
    DEFAULT_ANCHOR_INTERVAL,
    INTERRUPTED,
    METRICS_FILE,
    anchor_training_config,
    run_training,
    tiny_model_config,
)

DETERMINISTIC_COLUMNS = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "test_loss",
    "test_accuracy",
)
ANCHOR_FIELDS = ("anchor_epochs", "anchor_seconds", "anchor_total_seconds", "anchor_config")


def anchor_config(**overrides) -> TrainingConfig:
    base = TrainingConfig(
        subject="S01",
        seed=0,
        epochs=4,
        batch_size=72,
        checkpoint_interval=2,
        device="cpu",
        model=tiny_model_config(ModelConfig()),
    )
    return replace(base, **overrides)


def toy(config: TrainingConfig):
    return toy_windows(config.model, config.seed, n_train=72, n_test=72)


def read_metrics(output_dir: Path) -> dict:
    return json.loads((output_dir / METRICS_FILE).read_text(encoding="utf-8"))


def deterministic_columns(output_dir: Path) -> list[tuple[str, ...]]:
    with (output_dir / CURVE_FILE).open(newline="", encoding="utf-8") as stream:
        return [
            tuple(row[column] for column in DETERMINISTIC_COLUMNS) for row in csv.DictReader(stream)
        ]


def test_default_anchor_interval_is_fifty_epochs():
    assert DEFAULT_ANCHOR_INTERVAL == 50


def test_cli_rejects_a_negative_anchor_interval(tmp_path):
    output = io.StringIO()
    exit_code = main(
        [
            "train",
            "--subject",
            "S01",
            "--seed",
            "0",
            "--anchor-interval",
            "-1",
            "--output",
            str(tmp_path / "out"),
        ],
        output,
    )

    assert exit_code == 1
    assert "锚点间隔不能为负，当前是 -1；0 表示关闭锚点" in output.getvalue()
    assert not (tmp_path / "out").exists()


def test_anchor_training_config_is_the_frozen_baseline():
    config = anchor_config(learning_rate=1e-3, sr_segments=4, model=tiny_model_config(ModelConfig()))

    anchor = anchor_training_config(config)

    assert anchor.model == ModelConfig()
    assert anchor.batch_size == TrainingConfig(subject="S01", seed=0).batch_size
    assert anchor.learning_rate == TrainingConfig(subject="S01", seed=0).learning_rate
    assert anchor.sr_segments == TrainingConfig(subject="S01", seed=0).sr_segments


def test_anchor_interval_records_one_anchor_per_interval(tmp_path):
    config = anchor_config()
    started = time.perf_counter()
    run_training(config, toy(config), tmp_path, anchor_interval=2)
    wall = time.perf_counter() - started

    timing = read_metrics(tmp_path)["timing"]
    assert timing["anchor_epochs"] == [2, 4]
    assert len(timing["anchor_seconds"]) == 2
    assert all(seconds > 0.0 for seconds in timing["anchor_seconds"])
    assert timing["anchor_total_seconds"] == pytest.approx(sum(timing["anchor_seconds"]))
    assert timing["anchor_config"]["interval"] == 2
    assert timing["anchor_config"]["model"] == {
        **json.loads(json.dumps(anchor_training_config(config).model.__dict__))
    }
    assert timing["anchor_config"]["seed"] == config.seed
    assert "冻结基准模型" in timing["anchor_config"]["source"]
    assert sum(timing["epoch_seconds"]) <= timing["total_seconds"]
    assert timing["total_seconds"] + timing["anchor_total_seconds"] <= wall


def test_anchor_interval_zero_writes_no_anchor_fields(tmp_path):
    config = anchor_config()
    started = time.perf_counter()
    run_training(config, toy(config), tmp_path, anchor_interval=0)
    wall = time.perf_counter() - started

    metrics = read_metrics(tmp_path)
    assert not set(ANCHOR_FIELDS) & set(metrics["timing"])
    assert not {"anchor_gpu_bytes", "anchor_peak_bytes", "variant_peak_bytes"} & set(
        metrics["memory"]
    )
    assert sum(metrics["timing"]["epoch_seconds"]) <= metrics["timing"]["total_seconds"]
    assert metrics["timing"]["total_seconds"] <= wall


def test_memory_peaks_are_sampled_per_epoch_and_the_anchor_epoch_is_recorded_separately(
    tmp_path, monkeypatch
):
    config = anchor_config()
    samples = iter([100, 120, 500, 130, 110, 300])
    resets = []
    monkeypatch.setattr(train_module, "_peak_memory", lambda device: next(samples))
    monkeypatch.setattr(train_module, "_reset_peak_memory", lambda device: resets.append(device))

    run_training(config, toy(config), tmp_path, anchor_interval=2)

    memory = read_metrics(tmp_path)["memory"]
    assert memory["variant_peak_bytes"] == 130
    assert memory["anchor_peak_bytes"] == 500
    assert memory["max_gpu_bytes"] == 500
    assert len(resets) == 6


def test_anchors_do_not_change_the_training_curve(tmp_path):
    config = anchor_config()

    run_training(config, toy(config), tmp_path / "with-anchors", anchor_interval=2)
    run_training(config, toy(config), tmp_path / "without-anchors", anchor_interval=0)

    assert deterministic_columns(tmp_path / "with-anchors") == deterministic_columns(
        tmp_path / "without-anchors"
    )


def test_anchors_from_the_first_half_survive_a_resume(tmp_path):
    config = anchor_config()

    interrupted = run_training(
        config, toy(config), tmp_path, anchor_interval=2, should_stop=lambda epoch: epoch >= 2
    )
    assert interrupted.status == INTERRUPTED
    checkpoint = torch.load(tmp_path / CHECKPOINT_FILE, map_location="cpu", weights_only=True)
    assert [record["epoch"] for record in checkpoint["anchors"]] == [2]

    resumed = run_training(config, toy(config), tmp_path, resume=True, anchor_interval=2)

    timing = read_metrics(tmp_path)["timing"]
    assert resumed.status == "completed"
    assert timing["anchor_epochs"] == [2, 4]
    assert len(timing["anchor_seconds"]) == 2
    assert not (tmp_path / CHECKPOINT_FILE).exists()
