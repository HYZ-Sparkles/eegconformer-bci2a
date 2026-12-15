import csv
import io
import json
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import FrameType
from typing import cast

import pytest
import torch

from eegconformer_repro.cli import INTERRUPTED_EXIT_CODE, main
from eegconformer_repro.config import ModelConfig, TrainingConfig
from eegconformer_repro.data import toy_windows
from eegconformer_repro.train import (
    CHECKPOINT_FILE,
    COMPLETED,
    CURVE_FILE,
    INTERRUPTED,
    METRICS_FILE,
    RESUMABLE,
    StopSignal,
    run_training,
    tiny_model_config,
    training_status,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DETERMINISTIC_COLUMNS = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "test_loss",
    "test_accuracy",
)


def resume_config(**overrides) -> TrainingConfig:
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


def read_curve(output_dir: Path) -> list[dict[str, str]]:
    with (output_dir / CURVE_FILE).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def deterministic_columns(output_dir: Path) -> list[tuple[str, ...]]:
    return [tuple(row[column] for column in DETERMINISTIC_COLUMNS) for row in read_curve(output_dir)]


def load_checkpoint(output_dir: Path) -> dict:
    return torch.load(output_dir / CHECKPOINT_FILE, map_location="cpu", weights_only=True)


def test_default_checkpoint_interval_is_at_most_fifty_epochs():
    assert TrainingConfig(subject="S01", seed=0).checkpoint_interval <= 50
    with pytest.raises(ValueError):
        TrainingConfig(subject="S01", seed=0, checkpoint_interval=0)


def test_resumed_run_reproduces_the_uninterrupted_curve(tmp_path):
    config = resume_config()
    windows = toy(config)

    straight = run_training(config, windows, tmp_path / "straight")
    interrupted = run_training(
        config, windows, tmp_path / "interrupted", should_stop=lambda epoch: epoch >= 2
    )
    assert interrupted.status == INTERRUPTED
    assert interrupted.epochs == 2
    assert training_status(tmp_path / "interrupted", config) == RESUMABLE

    resumed = run_training(config, windows, tmp_path / "interrupted", resume=True)

    assert resumed.status == COMPLETED
    assert resumed.epochs == config.epochs
    assert [int(row["epoch"]) for row in read_curve(tmp_path / "straight")] == [1, 2, 3, 4]
    assert [int(row["epoch"]) for row in read_curve(tmp_path / "interrupted")] == [1, 2, 3, 4]
    assert deterministic_columns(tmp_path / "straight") == deterministic_columns(tmp_path / "interrupted")
    straight_metrics = json.loads((tmp_path / "straight" / METRICS_FILE).read_text(encoding="utf-8"))
    resumed_metrics = json.loads((tmp_path / "interrupted" / METRICS_FILE).read_text(encoding="utf-8"))
    assert resumed_metrics["best"] == straight_metrics["best"]
    assert resumed_metrics["last"] == straight_metrics["last"]
    assert (tmp_path / "interrupted" / METRICS_FILE).exists()
    assert training_status(tmp_path / "interrupted", config) == COMPLETED
    assert not (tmp_path / "interrupted" / CHECKPOINT_FILE).exists()


def test_interrupt_signal_saves_a_checkpoint_and_reports_interrupted(tmp_path):
    config = resume_config()
    windows = toy(config)

    with StopSignal() as stop:
        handler = cast(Callable[[int, FrameType | None], None], signal.getsignal(signal.SIGINT))

        def stop_at_second_epoch(epoch: int) -> bool:
            if epoch == 2:
                handler(signal.SIGINT, None)
            return stop.requested()

        report = run_training(config, windows, tmp_path, should_stop=stop_at_second_epoch)

    assert report.status == INTERRUPTED
    assert report.epochs == 2
    assert report.checkpoint_epoch == 2
    assert [int(row["epoch"]) for row in read_curve(tmp_path)] == [1, 2]
    assert load_checkpoint(tmp_path)["epoch"] == 2
    assert not (tmp_path / METRICS_FILE).exists()

    with StopSignal() as stop:
        resumed = run_training(config, windows, tmp_path, resume=True, should_stop=stop.after_epoch)
    assert resumed.status == COMPLETED
    assert [int(row["epoch"]) for row in read_curve(tmp_path)] == [1, 2, 3, 4]


def test_keyboard_interrupt_saves_a_checkpoint(tmp_path):
    config = resume_config()
    windows = toy(config)

    def interrupt_at_second_epoch(epoch: int) -> bool:
        if epoch == 2:
            raise KeyboardInterrupt
        return False

    report = run_training(config, windows, tmp_path, should_stop=interrupt_at_second_epoch)

    assert report.status == INTERRUPTED
    assert report.epochs == 2
    assert report.checkpoint_epoch == 2
    assert load_checkpoint(tmp_path)["epoch"] == 2
    assert [int(row["epoch"]) for row in read_curve(tmp_path)] == [1, 2]


def test_a_stop_request_on_the_last_epoch_still_finishes(tmp_path):
    config = resume_config(epochs=2, checkpoint_interval=1)

    report = run_training(config, toy(config), tmp_path, should_stop=lambda epoch: epoch >= 2)

    assert report.status == COMPLETED
    assert report.epochs == 2
    assert (tmp_path / METRICS_FILE).exists()
    assert not (tmp_path / CHECKPOINT_FILE).exists()


def test_interrupt_in_the_middle_of_an_epoch_keeps_the_previous_checkpoint(tmp_path, monkeypatch):
    config = resume_config(epochs=4, checkpoint_interval=1)
    run_training(config, toy(config), tmp_path, should_stop=lambda epoch: epoch >= 2)
    assert load_checkpoint(tmp_path)["epoch"] == 2

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("eegconformer_repro.train._evaluate", interrupted)
    report = run_training(config, toy(config), tmp_path, resume=True)

    assert report.status == INTERRUPTED
    assert report.checkpoint_epoch is None
    assert load_checkpoint(tmp_path)["epoch"] == 2
    assert [int(row["epoch"]) for row in read_curve(tmp_path)] == [1, 2]


def test_resume_refuses_a_checkpoint_from_another_config(tmp_path):
    config = resume_config()
    run_training(config, toy(config), tmp_path, should_stop=lambda epoch: epoch >= 2)

    with pytest.raises(ValueError, match="batch_size"):
        run_training(replace(config, batch_size=36), toy(config), tmp_path, resume=True)


def test_resume_refuses_fewer_epochs_than_the_checkpoint(tmp_path):
    config = resume_config()
    run_training(config, toy(config), tmp_path, should_stop=lambda epoch: epoch >= 3)

    with pytest.raises(ValueError, match="第 3 轮"):
        run_training(replace(config, epochs=2), toy(config), tmp_path, resume=True)


def test_checkpoint_holds_the_state_needed_to_continue(tmp_path):
    config = resume_config(epochs=2, checkpoint_interval=1)
    run_training(config, toy(config), tmp_path, should_stop=lambda epoch: epoch >= 1)

    checkpoint = load_checkpoint(tmp_path)
    assert {"epoch", "model", "optimizer", "random", "curve", "confusions", "elapsed_seconds"} <= set(checkpoint)
    assert set(checkpoint["random"]) == {
        "python",
        "numpy",
        "torch",
        "cuda",
        "batch_order",
        "augmentation",
    }
    assert checkpoint["epoch"] == 1
    assert [row["epoch"] for row in checkpoint["curve"]] == [1]
    assert len(checkpoint["confusions"]) == len(checkpoint["curve"])
    assert sum(map(sum, checkpoint["confusions"][0])) == 72
    assert checkpoint["elapsed_seconds"] > 0


def test_resume_refuses_a_checkpoint_written_in_another_format(tmp_path):
    config = resume_config()
    run_training(config, toy(config), tmp_path, should_stop=lambda epoch: epoch >= 2)
    checkpoint = load_checkpoint(tmp_path)
    checkpoint["format"] = 1
    checkpoint.pop("confusions")
    torch.save(checkpoint, tmp_path / CHECKPOINT_FILE)

    with pytest.raises(ValueError, match="格式 1"):
        run_training(config, toy(config), tmp_path, resume=True)


def test_only_the_latest_checkpoint_is_kept_in_a_gitignored_place(tmp_path):
    config = resume_config(epochs=6, checkpoint_interval=1)
    run_training(config, toy(config), tmp_path, should_stop=lambda epoch: epoch >= 3)

    checkpoints = sorted(path.name for path in tmp_path.glob("*.pt"))
    assert checkpoints == [CHECKPOINT_FILE]
    assert load_checkpoint(tmp_path)["epoch"] == 3

    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "results/S01/seed-0/checkpoint.pt"],
        cwd=REPO_ROOT,
        capture_output=True,
    )
    if ignored.returncode == 128:
        pytest.skip("当前环境没有可用的 git")
    assert ignored.returncode == 0


def test_train_command_resumes_from_the_checkpoint(tmp_path):
    config = resume_config()
    run_training(config, toy(config), tmp_path / "S01" / "seed-0", should_stop=lambda epoch: epoch >= 2)

    output = io.StringIO()
    assert main(
        [
            "train",
            "--subject",
            "S01",
            "--seed",
            "0",
            "--epochs",
            "4",
            "--checkpoint-interval",
            "2",
            "--tiny-model",
            "--toy-data",
            "--device",
            "cpu",
            "--output",
            str(tmp_path),
            "--resume",
        ],
        output,
    ) == 0

    output_dir = tmp_path / "S01" / "seed-0"
    assert [int(row["epoch"]) for row in read_curve(output_dir)] == [1, 2, 3, 4]
    metrics = json.loads((output_dir / METRICS_FILE).read_text(encoding="utf-8"))
    assert metrics["epochs_completed"] == 4
    assert "S01 seed 0" in output.getvalue()


def test_forced_kill_keeps_every_finished_epoch_on_disk(tmp_path):
    output_dir = tmp_path / "results" / "S01" / "seed-0"
    curve_path = output_dir / CURVE_FILE
    command = [
        sys.executable,
        "-c",
        "from eegconformer_repro.cli import main; raise SystemExit(main())",
        "train",
        "--subject",
        "S01",
        "--seed",
        "0",
        "--epochs",
        "100000",
        "--tiny-model",
        "--toy-data",
        "--device",
        "cpu",
        "--output",
        str(tmp_path / "results"),
    ]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if curve_path.exists() and len(curve_path.read_text(encoding="utf-8").splitlines()) >= 3:
                break
            if process.poll() is not None:
                error = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
                pytest.fail(f"训练进程提前退出：{error}")
            time.sleep(0.05)
        else:
            pytest.fail("训练进程 180 秒内没有写出逐轮曲线")
    finally:
        process.kill()
        process.wait(timeout=60)

    rows = read_curve(output_dir)
    assert len(rows) >= 2
    assert [int(row["epoch"]) for row in rows] == list(range(1, len(rows) + 1))
    assert all(float(row["test_accuracy"]) >= 0.0 for row in rows)


def test_resume_after_a_forced_kill_reproduces_the_straight_curve(tmp_path):
    epochs = 8
    config = resume_config(epochs=epochs, checkpoint_interval=2)
    windows = toy_windows(config.model, config.seed)
    straight = run_training(config, windows, tmp_path / "straight")
    assert straight.status == COMPLETED

    killed_root = tmp_path / "killed"
    output_dir = killed_root / "S01" / "seed-0"
    curve_path = output_dir / CURVE_FILE
    command = [
        sys.executable,
        "-c",
        "from eegconformer_repro.cli import main; raise SystemExit(main())",
        "train",
        "--subject",
        "S01",
        "--seed",
        "0",
        "--epochs",
        "200",
        "--checkpoint-interval",
        "2",
        "--tiny-model",
        "--toy-data",
        "--device",
        "cpu",
        "--output",
        str(killed_root),
    ]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if curve_path.exists() and len(curve_path.read_text(encoding="utf-8").splitlines()) >= 6:
                break
            if process.poll() is not None:
                error = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
                pytest.fail(f"训练进程提前退出：{error}")
            time.sleep(0.02)
        else:
            pytest.fail("训练进程 180 秒内没有写出逐轮曲线")
    finally:
        process.kill()
        process.wait(timeout=60)

    assert len(read_curve(output_dir)) > load_checkpoint(output_dir)["epoch"]
    resumed = run_training(config, windows, output_dir, resume=True)

    assert resumed.status == COMPLETED
    assert [int(row["epoch"]) for row in read_curve(output_dir)] == list(range(1, epochs + 1))
    assert deterministic_columns(output_dir) == deterministic_columns(tmp_path / "straight")


def test_interrupted_run_returns_a_distinct_exit_code(tmp_path, monkeypatch):
    config = resume_config(epochs=1000)
    run_training(config, toy(config), tmp_path / "S01" / "seed-0", should_stop=lambda epoch: epoch >= 1)
    monkeypatch.setattr("eegconformer_repro.train.StopSignal.after_epoch", lambda self, epoch: True)

    output = io.StringIO()
    exit_code = main(
        [
            "train",
            "--subject",
            "S01",
            "--seed",
            "0",
            "--epochs",
            "1000",
            "--tiny-model",
            "--toy-data",
            "--device",
            "cpu",
            "--output",
            str(tmp_path),
            "--resume",
        ],
        output,
    )

    assert exit_code == INTERRUPTED_EXIT_CODE
    assert "中断" in output.getvalue()
