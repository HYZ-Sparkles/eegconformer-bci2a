import csv
import io
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import eegconformer_repro.frozen as frozen
from eegconformer_repro import cli
from eegconformer_repro.cli import INTERRUPTED_EXIT_CODE, main
from eegconformer_repro.spec import repo_root
from eegconformer_repro.config import ModelConfig, TrainingConfig
from eegconformer_repro.data import toy_windows
from eegconformer_repro.train import (
    CHECKPOINT_FILE,
    COMPLETED,
    CURVE_FILE,
    METRICS_FILE,
    RESUMABLE,
    TrainingReport,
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


def strict_batch_command(tmp_path: Path, subjects: list[str]) -> list[str]:
    return [
        "batch",
        "--subjects",
        *subjects,
        "--seeds",
        "0",
        "--epochs",
        "2",
        "--device",
        "cpu",
        "--data-root",
        str(tmp_path / "data"),
        "--output",
        str(tmp_path / "out"),
    ]


def fake_run_training(config, windows, output_dir, data=None, **rest):
    return TrainingReport(
        output_dir=output_dir,
        status=COMPLETED,
        epochs=config.epochs,
        checkpoint_epoch=None,
        best_epoch=1,
        best_test_accuracy=0.5,
        best_kappa=0.0,
    )


def test_batch_computes_the_dataset_digest_once_for_every_task(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        frozen, "verified_dataset_digest", lambda root: calls.append(root) or "digest"
    )
    monkeypatch.setattr(frozen, "missing_dataset_files", lambda root: [])
    monkeypatch.setattr(cli, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(cli, "_verify_frozen", lambda *arguments: True)
    monkeypatch.setattr(cli, "_verify_probe", lambda *arguments: True)
    monkeypatch.setattr(
        cli,
        "_windows",
        lambda *arguments: (toy_windows(ModelConfig(), 0, n_train=8, n_test=8), {"source": "toy"}),
    )
    monkeypatch.setattr(cli, "run_training", fake_run_training)

    assert main(strict_batch_command(tmp_path, ["S01", "S02"]), io.StringIO()) == 0
    assert len(calls) == 1


DATA_ROOT = (repo_root() or Path(__file__).resolve().parents[1]) / "data"
DETERMINISTIC_COLUMNS = ("epoch", "train_loss", "train_accuracy", "test_loss", "test_accuracy")
BATCH_SUBJECTS = ("S01", "S02", "S03")


def deterministic_columns(output_dir: Path) -> list[tuple[str, ...]]:
    return [tuple(row[column] for column in DETERMINISTIC_COLUMNS) for row in read_curve(output_dir)]


def night_batch_command(output: Path, epochs: int) -> list[str]:
    return [
        sys.executable,
        "-c",
        "from eegconformer_repro.cli import main; raise SystemExit(main())",
        "batch",
        "--subjects",
        *BATCH_SUBJECTS,
        "--seeds",
        "0",
        "--epochs",
        str(epochs),
        "--checkpoint-interval",
        "2",
        "--tiny-model",
        "--device",
        "cpu",
        "--data-root",
        str(DATA_ROOT),
        "--output",
        str(output),
        "--stage",
        "semi",
    ]


def night_environment() -> dict[str, str]:
    source = str(Path(__file__).resolve().parents[1] / "src")
    environment = dict(os.environ)
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = source if not existing else os.pathsep.join([source, existing])
    return environment


def group_flags() -> int:
    return subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0


def stop_batch(process: subprocess.Popen) -> None:
    if os.name != "nt":
        process.send_signal(signal.SIGINT)
        return
    try:
        process.send_signal(signal.CTRL_BREAK_EVENT)
    except OSError as error:
        pytest.skip(f"当前控制台不支持 CTRL_BREAK_EVENT（{error}），夜批停续无法在此环境验证")


def wait_until_second_subject_is_running(output: Path, process: subprocess.Popen, seconds: float) -> None:
    curve = output / "S02" / "seed-0" / CURVE_FILE
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if curve.exists() and len(curve.read_text(encoding="utf-8").splitlines()) > 2:
            return
        if process.poll() is not None:
            pytest.fail(f"夜批提前退出（退出码 {process.returncode}）")
        time.sleep(0.02)
    pytest.fail(f"夜批 {seconds:.0f} s 内没有跑到第 2 个受试者的第 2 轮")


@pytest.mark.skipif(not DATA_ROOT.is_dir(), reason="仓库下没有 data/，跳过真数据夜批停续验证")
def test_a_stopped_night_batch_resumes_to_a_bit_identical_result(tmp_path):
    epochs = 4
    environment = night_environment()
    output = tmp_path / "out"
    process = subprocess.Popen(
        night_batch_command(output, epochs),
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        creationflags=group_flags(),
    )
    try:
        wait_until_second_subject_is_running(output, process, 900.0)
        stop_batch(process)
        stdout, stderr = process.communicate(timeout=600)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=60)

    assert process.returncode == INTERRUPTED_EXIT_CODE, stdout + stderr
    first = output / "S01" / "seed-0"
    assert json.loads((first / METRICS_FILE).read_text(encoding="utf-8"))["epochs_completed"] == epochs
    assert not (first / CHECKPOINT_FILE).exists()
    second = output / "S02" / "seed-0"
    assert not (second / METRICS_FILE).exists()
    checkpoint = torch.load(second / CHECKPOINT_FILE, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] >= 2
    assert not (output / "S03").exists()

    rerun = subprocess.run(
        night_batch_command(output, epochs),
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=1800,
    )
    assert rerun.returncode == 0, rerun.stdout + rerun.stderr
    assert "S01 seed 0：跳过" in rerun.stdout
    assert "S02 seed 0：续跑" in rerun.stdout
    assert "S03 seed 0：从头开始" in rerun.stdout

    straight = tmp_path / "straight"
    straight_run = subprocess.run(
        night_batch_command(straight, epochs),
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=1800,
    )
    assert straight_run.returncode == 0, straight_run.stdout + straight_run.stderr
    for subject in BATCH_SUBJECTS:
        stopped = output / subject / "seed-0"
        reference = straight / subject / "seed-0"
        assert [int(row["epoch"]) for row in read_curve(stopped)] == list(range(1, epochs + 1))
        assert deterministic_columns(stopped) == deterministic_columns(reference)
        metrics = json.loads((stopped / METRICS_FILE).read_text(encoding="utf-8"))
        assert metrics["epochs_completed"] == epochs
        assert not (stopped / CHECKPOINT_FILE).exists()
