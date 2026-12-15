import csv
import io
import json
from dataclasses import replace
from pathlib import Path

from eegconformer_repro.cli import main
from eegconformer_repro.config import ModelConfig, TrainingConfig
from eegconformer_repro.data import toy_windows
from eegconformer_repro.train import (
    CHECKPOINT_FILE,
    COMPLETED,
    CURVE_FILE,
    METRICS_FILE,
    RESUMABLE,
    run_training,
    tiny_model_config,
    training_status,
)


def batch_config(epochs: int = 4) -> TrainingConfig:
    return TrainingConfig(
        subject="S01",
        seed=0,
        epochs=epochs,
        checkpoint_interval=2,
        device="cpu",
        model=tiny_model_config(ModelConfig()),
    )


def batch_command(tmp_path: Path, subjects: list[str], epochs: int) -> list[str]:
    return [
        "batch",
        "--subjects",
        *subjects,
        "--seeds",
        "0",
        "--epochs",
        str(epochs),
        "--checkpoint-interval",
        "2",
        "--tiny-model",
        "--toy-data",
        "--device",
        "cpu",
        "--output",
        str(tmp_path / "results"),
    ]


def read_curve(output_dir: Path) -> list[dict[str, str]]:
    with (output_dir / CURVE_FILE).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_batch_resumes_checkpointed_subjects_and_starts_the_rest_from_scratch(tmp_path):
    epochs = 4
    config = batch_config(epochs)
    interrupted = tmp_path / "results" / "S01" / "seed-0"
    run_training(
        config,
        toy_windows(config.model, config.seed, n_train=72, n_test=72),
        interrupted,
        should_stop=lambda epoch: epoch >= 2,
    )
    assert training_status(interrupted, config) == RESUMABLE

    output = io.StringIO()
    assert main(batch_command(tmp_path, ["S01", "S02"], epochs), output) == 0
    text = output.getvalue()

    assert "S01 seed 0：续跑" in text
    assert "S02 seed 0：从头开始" in text
    for subject in ("S01", "S02"):
        output_dir = tmp_path / "results" / subject / "seed-0"
        assert [int(row["epoch"]) for row in read_curve(output_dir)] == [1, 2, 3, 4]
        metrics = json.loads((output_dir / METRICS_FILE).read_text(encoding="utf-8"))
        assert metrics["epochs_completed"] == epochs
        assert not (output_dir / CHECKPOINT_FILE).exists()
        assert training_status(output_dir, replace(config, subject=subject)) == COMPLETED


def test_batch_is_idempotent_when_every_task_is_finished(tmp_path):
    epochs = 2
    assert main(batch_command(tmp_path, ["S01", "S02"], epochs), io.StringIO()) == 0

    output = io.StringIO()
    assert main(batch_command(tmp_path, ["S01", "S02"], epochs), output) == 0

    text = output.getvalue()
    assert text.count("跳过") == 2
    for subject in ("S01", "S02"):
        output_dir = tmp_path / "results" / subject / "seed-0"
        assert [int(row["epoch"]) for row in read_curve(output_dir)] == [1, 2]


def test_batch_rejects_unknown_subjects(tmp_path):
    output = io.StringIO()
    assert main(batch_command(tmp_path, ["S10"], 1), output) == 1
    assert "S10" in output.getvalue()
