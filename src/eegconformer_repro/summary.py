import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from eegconformer_repro.bciciv2a import CUE_CLASSES, SUBJECTS
from eegconformer_repro.diagnostics import remove_appendix, write_appendix
from eegconformer_repro.metrics import kappa
from eegconformer_repro.paper import PaperReference
from eegconformer_repro.results import Run, collect_runs
from eegconformer_repro.verdict import (
    FINAL_SEEDS,
    MEAN_ACCURACY_RANGE_PERCENT,
    MIN_SUBJECTS_WITHIN_TOLERANCE,
    SUBJECT_TOLERANCE_POINTS,
    Judgement,
    SubjectReading,
    judge,
    to_percent,
)

SUMMARY_FILE = "summary.json"
SUMMARY_MARKDOWN = "summary.md"
READING = "best.test_accuracy"
VERDICT_LABELS = {"passed": "通过", "failed": "未通过", "incomplete": "不完整"}
STAGE_LABELS = {"preliminary": "初步判定", "final": "最终判定"}
PERCENT_DECIMALS = 2
KAPPA_DECIMALS = 4


@dataclass(frozen=True)
class Summary:
    root: Path
    judgement: Judgement
    markdown: Path
    document: Path
    diagnostics: Path | None
    runs: int
    subjects: int


@dataclass(frozen=True)
class Criterion:
    name: str
    requirement: str
    actual: str
    met: bool


def write_summary(root: Path, reference: PaperReference) -> Summary:
    runs = collect_runs(root)
    by_subject = {subject: [run for run in runs if run.subject == subject] for subject in SUBJECTS}
    readings = [
        SubjectReading(
            subject=subject,
            best_accuracy=[run.best.test_accuracy for run in subject_runs],
            paper_accuracy_percent=reference.accuracy_percent[subject],
        )
        for subject, subject_runs in by_subject.items()
        if subject_runs
    ]
    judgement = judge(readings)
    document = _document(by_subject, readings, judgement, reference, root)

    root.mkdir(parents=True, exist_ok=True)
    document_path = root / SUMMARY_FILE
    document_path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path = root / SUMMARY_MARKDOWN
    markdown_path.write_text(_markdown(root, document, judgement, reference), encoding="utf-8")
    if judgement.verdict == "failed":
        diagnostics: Path | None = write_appendix(root, by_subject, reference.accuracy_percent)
    else:
        if judgement.verdict == "passed":
            remove_appendix(root)
        diagnostics = None
    return Summary(
        root=root,
        judgement=judgement,
        markdown=markdown_path,
        document=document_path,
        diagnostics=diagnostics,
        runs=len(runs),
        subjects=len(document["subjects"]),
    )


def criteria(judgement: Judgement) -> list[Criterion]:
    present = len(SUBJECTS) - len(judgement.missing_subjects)
    mean = "—" if judgement.mean_accuracy_percent is None else f"{judgement.mean_accuracy_percent:.2f}%"
    if judgement.missing_subjects and judgement.mean_accuracy_percent is not None:
        mean += f"（{present}/9 人）"
    low, high = MEAN_ACCURACY_RANGE_PERCENT
    return [
        Criterion(
            name="9 受试者平均最高点准确率",
            requirement=f"{low:.1f}%–{high:.1f}%",
            actual=mean,
            met=judgement.mean_in_range,
        ),
        Criterion(
            name=f"与论文偏差不超过 {SUBJECT_TOLERANCE_POINTS:g} 个点的受试者",
            requirement=f"至少 {MIN_SUBJECTS_WITHIN_TOLERANCE}/9",
            actual=f"{judgement.subjects_within_tolerance}/9",
            met=judgement.tolerance_met,
        ),
    ]


def aggregate(values: list[float]) -> dict:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "range": float(np.ptp(values)),
    }


def _document(
    by_subject: dict[str, list[Run]],
    readings: list[SubjectReading],
    judgement: Judgement,
    reference: PaperReference,
    root: Path,
) -> dict:
    reading_by_subject = {reading.subject: reading for reading in readings}
    mean_kappa = (
        kappa(judgement.mean_accuracy_percent / 100, len(CUE_CLASSES))
        if judgement.mean_accuracy_percent is not None
        else None
    )
    return {
        "reading": READING,
        "paper": {
            "method": reference.method,
            "table": reference.table,
            "page": reference.page,
            "average_percent": reference.average_percent,
            "kappa": reference.kappa,
        },
        "criteria": {
            "mean_accuracy_range_percent": list(MEAN_ACCURACY_RANGE_PERCENT),
            "subject_tolerance_points": SUBJECT_TOLERANCE_POINTS,
            "min_subjects_within_tolerance": MIN_SUBJECTS_WITHIN_TOLERANCE,
            "final_seeds": FINAL_SEEDS,
        },
        **asdict(judgement),
        "mean_kappa": mean_kappa,
        "subjects": [
            _subject_document(subject_runs, reading_by_subject[subject], root)
            for subject, subject_runs in by_subject.items()
            if subject_runs
        ],
    }


def _subject_document(runs: list[Run], reading: SubjectReading, root: Path) -> dict:
    gpu_bytes = [run.max_gpu_bytes for run in runs if run.max_gpu_bytes is not None]
    return {
        "subject": reading.subject,
        "seeds": [run.seed for run in runs],
        "paper_accuracy_percent": reading.paper_accuracy_percent,
        "across_seeds": {
            "best_accuracy_percent": aggregate([to_percent(run.best.test_accuracy) for run in runs]),
            "best_kappa": aggregate([run.best.kappa for run in runs]),
            "last_accuracy_percent": aggregate([to_percent(run.last.test_accuracy) for run in runs]),
            "last_kappa": aggregate([run.last.kappa for run in runs]),
            "total_seconds": aggregate([run.total_seconds for run in runs]),
        },
        "max_gpu_bytes": max(gpu_bytes) if gpu_bytes else None,
        "deviation_points": reading.deviation_points,
        "within_tolerance": reading.within_tolerance,
        "runs": [
            {
                "seed": run.seed,
                "metrics_file": run.metrics_file.relative_to(root).as_posix(),
                "best_accuracy_percent": to_percent(run.best.test_accuracy),
                "best_kappa": run.best.kappa,
                "last_accuracy_percent": to_percent(run.last.test_accuracy),
                "last_kappa": run.last.kappa,
                "epochs_completed": run.epochs_completed,
                "data_source": run.data_source,
                "total_seconds": run.total_seconds,
                "max_gpu_bytes": run.max_gpu_bytes,
            }
            for run in runs
        ],
    }


def _markdown(
    root: Path, document: dict, judgement: Judgement, reference: PaperReference
) -> str:
    lines = [
        "# 复现汇总",
        "",
        f"读数取 `metrics.json` 的 `{READING}`（最高点）；论文数字取 {reference.location}。"
        f"共 {sum(len(item['runs']) for item in document['subjects'])} 次训练、"
        f"{len(document['subjects'])} 个受试者，结果根目录 `{root}`。",
        "",
        *_verdict_section(judgement),
        "",
        *_comparison_section(document, reference),
        "",
        *_seed_section(document),
        "",
        *_timing_section(document),
        "",
    ]
    return "\n".join(lines)


def _verdict_section(judgement: Judgement) -> list[str]:
    lines = [
        "## 判定",
        "",
        f"**{VERDICT_LABELS[judgement.verdict]}**（{STAGE_LABELS[judgement.stage]}）",
        "",
        "| 判据 | 要求 | 实际 | 结果 |",
        "| --- | --- | --- | --- |",
        *[
            f"| {criterion.name} | {criterion.requirement} | {criterion.actual} | {_met(criterion.met)} |"
            for criterion in criteria(judgement)
        ],
    ]
    if judgement.missing_subjects:
        lines += ["", f"缺少结果的受试者：{', '.join(judgement.missing_subjects)}。补齐后重新运行汇总命令。"]
    if judgement.verdict == "failed":
        lines += ["", "诊断附录见 `diagnostics.md`。"]
    return lines


COMPARISON_PROSE = (
    "论文数字是 Table II 的逐受试者准确率；我们的数字是各种子读数的均值，多种子时附 ± 标准差"
    "（总体标准差，分母为种子数）。"
    "κ 按论文公式 κ = (准确率 − 0.25) / 0.75 计算，论文只给平均 κ。"
    "κ 是准确率的仿射函数，所以平均行的 κ 与逐受试者 κ 的算术平均相等。"
)


def _comparison_section(document: dict, reference: PaperReference) -> list[str]:
    return [
        "## 逐受试者对照",
        "",
        COMPARISON_PROSE,
        "",
        *comparison_table(document, reference),
    ]


def comparison_table(document: dict, reference: PaperReference) -> list[str]:
    lines = [
        f"| 受试者 | 论文 % | 我们 % | 偏差 | 论文 κ | 我们 κ（最高点） | 最后一轮 % | 种子 | 偏差 ≤ {SUBJECT_TOLERANCE_POINTS:g} 点 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in document["subjects"]:
        across = item["across_seeds"]
        n = len(item["runs"])
        lines.append(
            f"| {item['subject']}"
            f" | {item['paper_accuracy_percent']:.2f}"
            f" | {_mean_std(across['best_accuracy_percent'], n, PERCENT_DECIMALS)}"
            f" | {item['deviation_points']:.2f}"
            f" | —"
            f" | {_mean_std(across['best_kappa'], n, KAPPA_DECIMALS)}"
            f" | {_mean_std(across['last_accuracy_percent'], n, PERCENT_DECIMALS)}"
            f" | {', '.join(str(seed) for seed in item['seeds'])}"
            f" | {_mark(item['within_tolerance'])} |"
        )
    mean = document["mean_accuracy_percent"]
    if mean is not None and not document["missing_subjects"]:
        subjects = document["subjects"]
        last_mean = float(np.mean([item["across_seeds"]["last_accuracy_percent"]["mean"] for item in subjects]))
        lines.append(
            f"| 平均 | {reference.average_percent:.2f}"
            f" | {mean:.2f}"
            f" | {mean - reference.average_percent:.2f}"
            f" | {reference.kappa:.4f}"
            f" | {document['mean_kappa']:.4f}"
            f" | {last_mean:.2f}"
            f" | {len(subjects)} 个受试者"
            f" | {document['subjects_within_tolerance']}/{len(subjects)} |"
        )
    return lines


def _seed_section(document: dict) -> list[str]:
    single = any(len(item["runs"]) == 1 for item in document["subjects"])
    lines = [
        "## 种子间差异",
        "",
        "各种子的读数与极差（最高 − 最低），供讨论种子间波动"
        + ("；单种子的受试者极差为 0。" if single else "。"),
        "",
        "| 受试者 | 各种子最高点 % | 极差 | 各种子最后一轮 % | 极差 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in document["subjects"]:
        best = [run["best_accuracy_percent"] for run in item["runs"]]
        last = [run["last_accuracy_percent"] for run in item["runs"]]
        across = item["across_seeds"]
        lines.append(
            f"| {item['subject']}"
            f" | {_listed(best)}"
            f" | {across['best_accuracy_percent']['range']:.2f}"
            f" | {_listed(last)}"
            f" | {across['last_accuracy_percent']['range']:.2f} |"
        )
    return lines


def _timing_section(document: dict) -> list[str]:
    lines = [
        "## 耗时与显存",
        "",
        "单次训练耗时取 `timing.total_seconds`，显存峰值取 `memory.max_gpu_bytes`（CPU 上为空）。",
        "",
        "| 受试者 | 单次训练耗时 s | 显存峰值 MiB |",
        "| --- | --- | --- |",
    ]
    for item in document["subjects"]:
        gpu = "—" if item["max_gpu_bytes"] is None else f"{item['max_gpu_bytes'] / 2**20:.1f}"
        lines.append(
            f"| {item['subject']}"
            f" | {_mean_std(item['across_seeds']['total_seconds'], len(item['runs']), PERCENT_DECIMALS)}"
            f" | {gpu} |"
        )
    seconds = [run["total_seconds"] for item in document["subjects"] for run in item["runs"]]
    if seconds:
        lines += ["", f"平均单次训练耗时 {np.mean(seconds):.2f} s（{len(seconds)} 次）"]
    return lines


def _mean_std(stat: dict, n: int, decimals: int) -> str:
    if n < 2:
        return f"{stat['mean']:.{decimals}f}"
    return f"{stat['mean']:.{decimals}f} ± {stat['std']:.{decimals}f}"


def _listed(values: list[float]) -> str:
    return ", ".join(f"{value:.2f}" for value in values)


def _met(met: bool) -> str:
    return "满足" if met else "未满足"


def _mark(flag: bool) -> str:
    return "✓" if flag else "✗"
