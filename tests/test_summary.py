import csv
import io
import json
from pathlib import Path

import pytest

from eegconformer_repro.cli import main
from eegconformer_repro.config import ModelConfig, TrainingConfig
from eegconformer_repro.data import toy_windows
from eegconformer_repro.metrics import kappa
from eegconformer_repro.paper import read_reference
from eegconformer_repro.train import CURVE_COLUMNS, run_training, tiny_model_config

TABLE2 = Path(__file__).resolve().parents[1] / "docs" / "paper" / "bci-iv-2a-table2.csv"
SUBJECTS = [f"S{index:02d}" for index in range(1, 10)]
N_TEST = 288
PER_CLASS = N_TEST // 4


def paper_percent(subject: str) -> float:
    return read_reference(TABLE2).accuracy_percent[subject]


def confusion_for(accuracy: float) -> list[list[int]]:
    correct = round(accuracy * PER_CLASS)
    return [
        [correct if row == column else (PER_CLASS - correct if column == (row + 1) % 4 else 0) for column in range(4)]
        for row in range(4)
    ]


def write_run(
    root: Path,
    subject: str,
    seed: int,
    best_percent: float,
    last_percent: float | None = None,
    epochs: int = 3,
    seconds: float = 100.0,
    gpu_bytes: int | None = 268_000_000,
) -> Path:
    last_percent = best_percent if last_percent is None else last_percent
    run_dir = root / subject / f"seed-{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    readings = {}
    for key, percent, epoch in (("best", best_percent, 2), ("last", last_percent, epochs)):
        accuracy = percent / 100
        confusion = confusion_for(accuracy)
        readings[key] = {
            "epoch": epoch,
            "test_accuracy": accuracy,
            "test_loss": 0.9,
            "kappa": kappa(accuracy, 4),
            "confusion": confusion,
            "per_class_accuracy": [row[index] / PER_CLASS for index, row in enumerate(confusion)],
        }
    metrics = {
        "subject": subject,
        "seed": seed,
        "epochs_completed": epochs,
        "data": {"source": "bciciv2a", "subject": subject},
        **readings,
        "timing": {"total_seconds": seconds},
        "memory": {"max_gpu_bytes": gpu_bytes},
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    with (run_dir / "curve.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CURVE_COLUMNS)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            accuracy = {
                2: readings["best"]["test_accuracy"],
                epochs: readings["last"]["test_accuracy"],
            }.get(epoch, 0.25)
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": 1.4 - 0.1 * epoch,
                    "train_accuracy": 0.25 + 0.1 * epoch,
                    "test_loss": 1.3 - 0.05 * epoch,
                    "test_accuracy": accuracy,
                    "epoch_seconds": seconds / epochs,
                }
            )
    return run_dir


def write_stage_one(root: Path, deviation: float = -1.0) -> None:
    for subject in SUBJECTS:
        write_run(root, subject, 0, paper_percent(subject) + deviation)


def read_summary(root: Path) -> dict:
    return json.loads((root / "summary.json").read_text(encoding="utf-8"))


def read_markdown(root: Path) -> str:
    return (root / "summary.md").read_text(encoding="utf-8")


def summarize(root: Path) -> tuple[int, str]:
    output = io.StringIO()
    code = main(["summarize", "--output", str(root), "--paper-table", str(TABLE2)], output)
    return code, output.getvalue()


def test_summarize_on_an_empty_results_dir_is_incomplete_not_an_error(tmp_path):
    code, text = summarize(tmp_path)

    assert code == 0
    summary = read_summary(tmp_path)
    assert summary["verdict"] == "incomplete"
    assert summary["missing_subjects"] == SUBJECTS
    assert summary["subjects"] == []
    assert "不完整" in text
    assert "不完整" in read_markdown(tmp_path)


def test_summarize_compares_each_subject_with_the_paper_row_by_row(tmp_path):
    write_stage_one(tmp_path, deviation=-1.0)

    code, text = summarize(tmp_path)

    assert code == 0
    summary = read_summary(tmp_path)
    assert summary["verdict"] == "passed"
    assert summary["stage"] == "preliminary"
    assert summary["missing_subjects"] == []
    assert summary["subjects_within_tolerance"] == 9
    assert summary["mean_accuracy_percent"] == pytest.approx(77.66, abs=0.01)
    assert summary["mean_kappa"] == pytest.approx(kappa(0.7766, 4), abs=1e-4)
    assert summary["paper"] == {
        "method": "Conformer",
        "table": "II",
        "page": 715,
        "average_percent": 78.66,
        "kappa": 0.7155,
    }
    assert [item["subject"] for item in summary["subjects"]] == SUBJECTS
    s01 = summary["subjects"][0]
    assert s01["paper_accuracy_percent"] == 88.19
    assert s01["across_seeds"]["best_accuracy_percent"] == {"mean": 87.19, "std": 0.0, "range": 0.0}
    assert s01["across_seeds"]["best_kappa"] == {"mean": kappa(0.8719, 4), "std": 0.0, "range": 0.0}
    assert s01["deviation_points"] == -1.0
    assert s01["within_tolerance"] is True
    assert s01["seeds"] == [0]
    assert s01["max_gpu_bytes"] == 268_000_000
    assert s01["across_seeds"]["total_seconds"] == {"mean": 100.0, "std": 0.0, "range": 0.0}
    assert s01["runs"][0]["metrics_file"] == "S01/seed-0/metrics.json"
    assert s01["runs"][0]["data_source"] == "bciciv2a"
    assert "通过" in text
    assert "初步判定" in text
    assert not (tmp_path / "diagnostics.md").exists()

    markdown = read_markdown(tmp_path)
    assert "Table II，p.715，Conformer 行" in markdown
    assert "| S01 | 88.19 | 87.19 | -1.00 | — | 0.8292 | 87.19 | 0 | ✓ |" in markdown
    assert "| S05 | 52.08 | 51.08 | -1.00 |" in markdown
    assert "| 平均 | 78.66 | 77.66 | -1.00 | 0.7155 | 0.7021 |" in markdown


def test_summarize_aggregates_seeds_into_mean_std_and_range(tmp_path):
    write_run(tmp_path, "S01", 0, 70.0, seconds=600.0, gpu_bytes=200 * 2**20)
    write_run(tmp_path, "S01", 1, 80.0, seconds=700.0, gpu_bytes=300 * 2**20)
    write_run(tmp_path, "S01", 2, 90.0, seconds=800.0, gpu_bytes=None)

    code, _ = summarize(tmp_path)

    assert code == 0
    summary = read_summary(tmp_path)
    assert summary["verdict"] == "incomplete"
    assert summary["stage"] == "preliminary"
    assert summary["missing_subjects"] == [s for s in SUBJECTS if s != "S01"]
    s01 = summary["subjects"][0]
    assert s01["seeds"] == [0, 1, 2]
    assert s01["across_seeds"]["best_accuracy_percent"] == {
        "mean": 80.0,
        "std": pytest.approx(8.16496580927726),
        "range": 20.0,
    }
    assert s01["across_seeds"]["last_accuracy_percent"]["range"] == 20.0
    assert s01["across_seeds"]["best_kappa"]["mean"] == pytest.approx(kappa(0.80, 4))
    assert s01["across_seeds"]["total_seconds"] == {
        "mean": 700.0,
        "std": pytest.approx(81.6496580927726),
        "range": 200.0,
    }
    assert s01["max_gpu_bytes"] == 300 * 2**20
    assert [run["best_accuracy_percent"] for run in s01["runs"]] == [70.0, 80.0, 90.0]
    assert s01["runs"][2]["max_gpu_bytes"] is None

    markdown = read_markdown(tmp_path)
    assert "| S01 | 88.19 | 80.00 ± 8.16 | -8.19 | — | 0.7333 ± 0.1089 | 80.00 ± 8.16 | 0, 1, 2 | ✓ |" in markdown
    assert "| S01 | 70.00, 80.00, 90.00 | 20.00 | 70.00, 80.00, 90.00 | 20.00 |" in markdown
    assert "| S01 | 700.00 ± 81.65 | 300.0 |" in markdown
    assert "平均单次训练耗时 700.00 s" in markdown
    assert "| 平均 |" not in markdown
    assert "80.00%（1/9 人）" in markdown


def test_failed_verdict_writes_a_diagnostic_appendix_with_curves_and_confusion_matrices(tmp_path):
    write_stage_one(tmp_path, deviation=-20.0)

    code, text = summarize(tmp_path)

    assert code == 0
    assert read_summary(tmp_path)["verdict"] == "failed"
    assert "未通过" in text
    assert "诊断附录" in text
    appendix = (tmp_path / "diagnostics.md").read_text(encoding="utf-8")
    assert "不重新训练" in appendix
    for subject in SUBJECTS:
        figure = tmp_path / "diagnostics" / f"{subject}.png"
        assert figure.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert f"## {subject}" in appendix
        assert f"![{subject} 逐轮曲线](diagnostics/{subject}.png)" in appendix

    s01 = appendix.split("## S01")[1].split("## S02")[0]
    assert "种子 0" in s01
    assert "### 混淆矩阵（最高点，第 2 轮，种子 0）" in s01
    assert "### 混淆矩阵（最后一轮，第 3 轮，种子 0）" in s01
    assert "| 真实 ＼ 预测 | 左手 | 右手 | 双脚 | 舌 | 逐类准确率 % |" in s01
    assert "| 左手 | 49 | 23 | 0 | 0 | 68.1 |" in s01
    assert "| 舌 | 23 | 0 | 0 | 49 | 68.1 |" in s01


def test_passing_verdict_removes_a_stale_diagnostic_appendix(tmp_path):
    write_stage_one(tmp_path, deviation=-20.0)
    summarize(tmp_path)
    assert (tmp_path / "diagnostics.md").exists()
    assert (tmp_path / "diagnostics" / "S01.png").exists()

    write_stage_one(tmp_path, deviation=-1.0)
    summarize(tmp_path)

    assert read_summary(tmp_path)["verdict"] == "passed"
    assert not (tmp_path / "diagnostics.md").exists()
    assert not (tmp_path / "diagnostics").exists()


def test_incomplete_verdict_leaves_the_existing_diagnostic_appendix_alone(tmp_path):
    write_stage_one(tmp_path, deviation=-20.0)
    summarize(tmp_path)
    assert (tmp_path / "diagnostics.md").exists()

    for subject in SUBJECTS[1:]:
        (tmp_path / subject / "seed-0" / "metrics.json").unlink()
    code, text = summarize(tmp_path)

    assert code == 0
    assert read_summary(tmp_path)["verdict"] == "incomplete"
    assert "诊断附录" not in text
    assert (tmp_path / "diagnostics.md").exists()
    assert (tmp_path / "diagnostics" / "S01.png").exists()


def test_summarize_reads_what_training_writes(tmp_path):
    config = TrainingConfig(
        subject="S01", seed=0, epochs=1, device="cpu", model=tiny_model_config(ModelConfig())
    )
    run_training(
        config,
        toy_windows(config.model, config.seed, n_train=72, n_test=72),
        tmp_path / "S01" / "seed-0",
        {"source": "toy"},
    )

    code, text = summarize(tmp_path)

    assert code == 0
    assert "1 次训练、1 个受试者" in text
    summary = read_summary(tmp_path)
    assert summary["verdict"] == "incomplete"
    assert summary["missing_subjects"] == SUBJECTS[1:]
    metrics = json.loads((tmp_path / "S01" / "seed-0" / "metrics.json").read_text(encoding="utf-8"))
    run = summary["subjects"][0]["runs"][0]
    assert run["best_accuracy_percent"] == pytest.approx(metrics["best"]["test_accuracy"] * 100, abs=0.01)
    assert run["last_accuracy_percent"] == pytest.approx(metrics["last"]["test_accuracy"] * 100, abs=0.01)
    assert run["best_kappa"] == metrics["best"]["kappa"]
    assert run["epochs_completed"] == 1
    assert run["data_source"] == "toy"
    assert run["max_gpu_bytes"] is None
    assert summary["subjects"][0]["max_gpu_bytes"] is None


def test_summarize_ignores_seed_dirs_without_a_metrics_file_and_malformed_names(tmp_path):
    write_run(tmp_path, "S01", 0, 80.0)
    interrupted = tmp_path / "S01" / "seed-1"
    interrupted.mkdir(parents=True)
    (interrupted / "checkpoint.pt").write_bytes(b"")
    (interrupted / "curve.csv").write_text("epoch\n", encoding="utf-8")
    (tmp_path / "S01" / "seed-x").mkdir(parents=True)
    (tmp_path / "S01" / "notes.txt").write_text("x", encoding="utf-8")

    code, text = summarize(tmp_path)

    assert code == 0
    assert "1 次训练、1 个受试者" in text
    assert read_summary(tmp_path)["subjects"][0]["seeds"] == [0]
