import io
import json
import shutil
from pathlib import Path

import pytest

from eegconformer_repro.cli import main

from test_summary import SUBJECTS, TABLE2, paper_percent, write_run

HYPERPARAMETERS = Path(__file__).resolve().parents[1] / "docs" / "reproduction" / "hyperparameters.md"
SECTIONS = [
    "# EEG-Conformer on BCI IV-2a 复现报告",
    "## 1. 判定",
    "## 2. 从原始 GDF 到最终数字",
    "## 3. 逐受试者对照与曲线",
    "## 4. 基准模型画像",
    "## 5. 「2000 轮取最高点」这条评估规则",
    "## 6. 超参来源等级",
    "## 7. 软件与硬件环境",
    "## 8. 数字溯源",
    "## 9. 重跑",
]
PROFILE: dict[str, dict] = {
    "parameters": {
        "total": 789572,
        "by_module": {
            "patch_embedding": 38000,
            "transformer": 118320,
            "fc": 633120,
            "final_layer": 132,
        },
        "head_first_layer": 624896,
        "paper_reference": {"total": 789572, "head_first_layer": 624896, "tolerance": 0.01},
        "notes": [],
    },
    "flops": {
        "per_window": 62031680,
        "device": "cuda",
        "scope": "单个时间窗、batch 1、eval 模式、仅前向，不计反向",
        "method": "torch.utils.flop_counter.FlopCounterMode",
    },
    "environment": {
        "python": "3.11.18",
        "torch": "2.11.0+cu126",
        "cuda_build": "12.6",
        "gpus": ["NVIDIA GeForce RTX 3050 Laptop GPU"],
        "braindecode": "2.1.0",
        "mne": "1.13.2",
        "cpu": "Intel64 Family 6 Model 186 Stepping 2",
    },
    "config": {
        "epochs": 2000,
        "batch_size": 72,
        "learning_rate": 0.0002,
        "betas": [0.5, 0.999],
        "weight_decay": 0.0,
        "sr_segments": 8,
        "model": {
            "n_chans": 22,
            "n_times": 1000,
            "n_outputs": 4,
            "n_filters_time": 40,
            "filter_time_length": 25,
            "pool_time_length": 75,
            "pool_time_stride": 15,
            "num_layers": 6,
            "num_heads": 10,
        },
    },
    "data": {
        "source": "bciciv2a",
        "bandpass": {
            "passband_hz": [4.0, 40.0],
            "type": "cheby2",
            "order": 6,
            "stopband_db": 60,
            "phase": "zero",
        },
        "standardization": {
            "mean": -4.77e-09,
            "std": 5.31e-06,
            "source": "会话 1 全部试次、全部通道、全部采样点",
        },
    },
    "augmentation": {
        "method": "segment-and-recombination",
        "segments": 8,
        "segment_samples": 125,
        "trials_per_step": 72,
    },
}


def write_full_run(
    root: Path,
    subject: str,
    seed: int,
    best_percent: float,
    last_percent: float | None = None,
    epoch_mean_percent: float | None = None,
    epochs: int = 2000,
) -> Path:
    run_dir = write_run(root, subject, seed, best_percent, last_percent, epochs=epochs)
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics.update(PROFILE)
    metrics["config"] = {**PROFILE["config"], "epochs": epochs}
    epoch_mean = best_percent if epoch_mean_percent is None else epoch_mean_percent
    metrics["mean_test_accuracy"] = epoch_mean / 100
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    return run_dir


def write_stage_one(results: Path, deviation: float = -1.0) -> None:
    for subject in SUBJECTS:
        best = paper_percent(subject) + deviation
        write_full_run(results, subject, 0, best, last_percent=best - 10, epoch_mean_percent=best - 12)


def write_stage_two(results: Path) -> None:
    for subject in SUBJECTS:
        best = paper_percent(subject) - 1.0
        for seed in range(3):
            write_full_run(
                results,
                subject,
                seed,
                best + seed,
                last_percent=best - 10,
                epoch_mean_percent=best - 12,
            )


def report(root: Path) -> tuple[int, str, Path]:
    path = root / "docs" / "report.md"
    output = io.StringIO()
    code = main(
        [
            "report",
            "--output",
            str(root / "results"),
            "--report",
            str(path),
            "--hyperparameters",
            str(HYPERPARAMETERS),
            "--paper-table",
            str(TABLE2),
        ],
        output,
    )
    return code, output.getvalue(), path


def read_report(root: Path) -> str:
    return (root / "docs" / "report.md").read_text(encoding="utf-8")


def test_report_writes_every_section_and_one_figure_per_subject(tmp_path):
    write_stage_one(tmp_path / "results")

    code, text, path = report(tmp_path)

    assert code == 0
    assert "9 个受试者" in text
    body = path.read_text(encoding="utf-8")
    for section in SECTIONS:
        assert section in body, section
    figures = sorted((path.parent / "figures").glob("*.png"))
    assert [figure.stem for figure in figures] == SUBJECTS
    for subject in SUBJECTS:
        assert f"figures/{subject}.png" in body


def test_report_verdict_and_comparison_match_the_landed_results(tmp_path):
    write_stage_one(tmp_path / "results", deviation=-1.0)

    code, _, path = report(tmp_path)

    assert code == 0
    body = path.read_text(encoding="utf-8")
    assert "**通过**" in body
    assert "初步判定" in body
    assert "77.66" in body
    assert "78.66" in body
    assert "p.715" in body
    assert "Table II" in body
    assert "9/9" in body
    for subject in SUBJECTS:
        assert f"| {subject} | {paper_percent(subject):.2f} |" in body


def test_report_uses_the_seed_mean_when_three_seeds_are_present(tmp_path):
    write_stage_two(tmp_path / "results")

    code, _, path = report(tmp_path)

    assert code == 0
    body = path.read_text(encoding="utf-8")
    assert "最终判定" in body
    for subject in SUBJECTS:
        assert f"| {subject} | {paper_percent(subject):.2f} | {paper_percent(subject):.2f} ± 0.82 |" in body


def test_report_embeds_the_hyperparameter_source_table(tmp_path):
    write_stage_one(tmp_path / "results")

    _, _, path = report(tmp_path)

    body = path.read_text(encoding="utf-8")
    for field in (
        "`TrainingConfig.epochs`",
        "`TrainingConfig.batch_size`",
        "`ModelConfig.n_filters_time`",
        "`ModelConfig.num_heads`",
        "分类头 dropout",
        "作者代码与我们的差异",
    ):
        assert field in body, field
    assert "braindecode 默认" in body
    assert "论文与作者代码的差异" in body


def test_report_profiles_the_model_from_the_landed_metrics(tmp_path):
    write_stage_one(tmp_path / "results")

    _, _, path = report(tmp_path)

    body = path.read_text(encoding="utf-8")
    assert "789,572" in body
    assert "624,896" in body
    assert "62,031,680" in body
    assert "torch.utils.flop_counter.FlopCounterMode" in body
    assert "NVIDIA GeForce RTX 3050 Laptop GPU" in body
    assert "braindecode 2.1.0" in body


def test_report_explains_the_best_reading_rule_with_landed_numbers(tmp_path):
    write_stage_one(tmp_path / "results", deviation=-1.0)

    _, _, path = report(tmp_path)

    body = path.read_text(encoding="utf-8")
    assert "77.66" in body
    assert "67.66" in body
    assert "65.66" in body
    assert "最高点" in body
    assert "最后一轮" in body
    assert "逐轮平均" in body
    assert "curve.csv" in body
    assert "「2000 轮取最高点」" in body


def test_report_traces_every_number_to_a_landed_file(tmp_path):
    write_stage_one(tmp_path / "results")

    _, _, path = report(tmp_path)

    body = path.read_text(encoding="utf-8")
    for source in ("summary.json", "metrics.json", "curve.csv", "bci-iv-2a-table2.csv"):
        assert source in body, source
    assert "best.test_accuracy" in body
    assert "timing.total_seconds" in body
    assert "memory.max_gpu_bytes" in body
    assert "mean_test_accuracy" in body


def test_report_without_results_is_incomplete_and_writes_no_figures(tmp_path):
    code, text, path = report(tmp_path)

    assert code == 0
    body = path.read_text(encoding="utf-8")
    assert "不完整" in body
    assert "不完整" in text
    assert not (path.parent / "figures").exists()
    for section in SECTIONS:
        assert section in body, section


def test_report_regenerates_the_summary_it_reads(tmp_path):
    write_stage_one(tmp_path / "results")

    report(tmp_path)

    summary = json.loads((tmp_path / "results" / "summary.json").read_text(encoding="utf-8"))
    assert summary["verdict"] == "passed"
    assert (tmp_path / "results" / "summary.md").exists()


def test_report_prints_parameter_notes_when_they_deviate_from_the_hand_computation(tmp_path):
    results = tmp_path / "results"
    write_stage_one(results)
    metrics_path = results / "S01" / "seed-0" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["parameters"] = {
        "total": 3000,
        "by_module": {"tiny": 3000},
        "head_first_layer": 1000,
        "paper_reference": {"total": 789572, "head_first_layer": 624896, "tolerance": 0.01},
        "notes": ["参数量与论文报告值差异超过 1%：当前是极小模型，仅用于快速验证。"],
    }
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    _, _, path = report(tmp_path)

    body = path.read_text(encoding="utf-8")
    assert "极小模型" in body
    assert "在容差内" not in body


def test_report_does_not_pass_a_partial_run_off_as_the_nine_subject_average(tmp_path):
    results = tmp_path / "results"
    for subject in SUBJECTS[:5]:
        write_full_run(results, subject, 0, paper_percent(subject) - 1)

    _, _, path = report(tmp_path)

    body = path.read_text(encoding="utf-8")
    assert "已到位的 5 个受试者平均最高点准确率" in body
    assert "9 受试者平均最高点准确率" in body
    assert "缺少结果的受试者：S06, S07, S08, S09" in body


def test_report_uses_the_configured_epoch_count_in_the_reading_rule(tmp_path):
    results = tmp_path / "results"
    for subject in SUBJECTS:
        write_full_run(results, subject, 0, paper_percent(subject) - 1, epochs=100)

    _, _, path = report(tmp_path)

    body = path.read_text(encoding="utf-8")
    assert "## 5. 「100 轮取最高点」这条评估规则" in body
    assert "「100 轮里测试准确率最高的那一轮」" in body
    assert "## 5. 「2000 轮" not in body


def test_report_without_the_hyperparameter_table_still_writes_the_report(tmp_path):
    write_stage_one(tmp_path / "results")
    path = tmp_path / "docs" / "report.md"
    output = io.StringIO()
    code = main(
        [
            "report",
            "--output",
            str(tmp_path / "results"),
            "--report",
            str(path),
            "--hyperparameters",
            str(tmp_path / "missing.md"),
            "--paper-table",
            str(TABLE2),
        ],
        output,
    )

    assert code == 0
    assert "超参来源等级表待补" in path.read_text(encoding="utf-8")


def test_report_is_idempotent(tmp_path):
    write_stage_one(tmp_path / "results")

    report(tmp_path)
    first = read_report(tmp_path)
    report(tmp_path)

    assert read_report(tmp_path) == first


def test_report_removes_figures_of_subjects_without_results(tmp_path):
    results = tmp_path / "results"
    write_stage_one(results)
    report(tmp_path)
    figures = tmp_path / "docs" / "figures"
    assert (figures / "S09.png").exists()

    shutil.rmtree(results / "S09")
    report(tmp_path)

    assert not (figures / "S09.png").exists()
    assert sorted(figure.stem for figure in figures.glob("*.png")) == SUBJECTS[:-1]


def _patch_metrics(root: Path, subject: str, seed: int, changes: dict) -> None:
    metrics_path = root / "results" / subject / f"seed-{seed}" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics.update(changes)
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")


def test_report_reads_the_model_shape_from_the_landed_config(tmp_path):
    write_stage_one(tmp_path / "results")
    _patch_metrics(
        tmp_path,
        "S01",
        0,
        {
            "config": {
                **PROFILE["config"],
                "model": {
                    **PROFILE["config"]["model"],
                    "n_filters_time": 4,
                    "num_layers": 1,
                    "num_heads": 2,
                    "filter_time_length": 20,
                    "pool_time_length": 50,
                    "pool_time_stride": 10,
                },
            }
        },
    )

    _, _, path = report(tmp_path)

    body = path.read_text(encoding="utf-8")
    assert "时间卷积 4 个卷积核" in body
    assert "1 层自注意力、2 头" in body
    assert "94 个词元" in body
    assert "时间卷积 40 个卷积核" not in body
    assert "61 个词元" not in body


def test_report_marks_parameters_beyond_tolerance_without_notes(tmp_path):
    write_stage_one(tmp_path / "results")
    _patch_metrics(
        tmp_path,
        "S01",
        0,
        {
            "parameters": {
                "total": 3000,
                "by_module": {"tiny": 3000},
                "head_first_layer": 1000,
                "paper_reference": {"total": 789572, "head_first_layer": 624896, "tolerance": 0.01},
                "notes": [],
            }
        },
    )

    _, _, path = report(tmp_path)

    body = path.read_text(encoding="utf-8")
    assert "超过容差" in body
    assert "在容差内" not in body


def test_report_says_the_seed_spread_cannot_be_compared_with_one_seed(tmp_path):
    write_stage_one(tmp_path / "results")

    _, _, path = report(tmp_path)

    body = path.read_text(encoding="utf-8")
    assert "种子间波动无从比较" in body
    assert "对种子更敏感" not in body


def test_report_names_the_actual_data_source_when_it_is_not_bci_iv_2a(tmp_path):
    write_stage_one(tmp_path / "results")
    _patch_metrics(tmp_path, "S01", 0, {"data": {"source": "toy"}})

    _, _, path = report(tmp_path)

    body = path.read_text(encoding="utf-8")
    assert "不是 BCI IV-2a" in body
    assert "数据是 BCI IV-2a" not in body
