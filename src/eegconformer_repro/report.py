import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eegconformer_repro.bciciv2a import CUE_CLASSES, N_TRIALS, SUBJECTS, TRIALS_PER_CLASS
from eegconformer_repro.diagnostics import plot_curves
from eegconformer_repro.paper import PaperReference
from eegconformer_repro.results import Run, collect_runs, read_curve
from eegconformer_repro.summary import (
    COMPARISON_PROSE,
    STAGE_LABELS,
    VERDICT_LABELS,
    comparison_table,
    criteria,
    write_summary,
)
from eegconformer_repro.train import CURVE_FILE, METRICS_FILE
from eegconformer_repro.verdict import to_percent

FILTER_NAMES = {
    "cheby2": "Chebyshev II",
    "cheby1": "Chebyshev I",
    "butter": "Butterworth",
    "ellip": "椭圆",
}
REPORT_FILE = "report.md"
FIGURES_DIR = "figures"
HYPERPARAMETERS_FILE = "hyperparameters.md"


@dataclass(frozen=True)
class Detail:
    parameters: dict
    flops: dict
    memory: dict
    environment: dict
    config: dict
    data: dict
    augmentation: dict
    mean_test_accuracy: float | None


@dataclass(frozen=True)
class Report:
    path: Path
    figures: tuple[Path, ...]
    runs: int
    subjects: int
    verdict: str
    stage: str


def write_report(
    output_root: Path,
    reference: PaperReference,
    hyperparameters: Path,
    report_path: Path,
) -> Report:
    summary = write_summary(output_root, reference)
    document = json.loads(summary.document.read_text(encoding="utf-8"))
    runs = collect_runs(output_root)
    by_subject = {subject: [run for run in runs if run.subject == subject] for subject in SUBJECTS}
    details = {_key(run): read_detail(run) for run in runs}
    epochs = _epochs(details)
    figures = _figures(report_path.parent / FIGURES_DIR, by_subject, reference.accuracy_percent)
    lines = [
        "# EEG-Conformer on BCI IV-2a 复现报告",
        "",
        _intro(output_root, document, summary.runs, reference),
        "",
        *_verdict_section(document, summary.judgement, reference),
        "",
        *_pipeline_section(details),
        "",
        *_comparison_section(document, reference, by_subject, figures),
        "",
        *_profile_section(runs, details),
        "",
        *_reading_rule_section(document, runs, details, epochs),
        "",
        *_hyperparameter_section(hyperparameters),
        "",
        *_environment_section(details),
        "",
        *_trace_section(output_root),
        "",
        *_rerun_section(),
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return Report(
        path=report_path,
        figures=figures,
        runs=len(runs),
        subjects=len(document["subjects"]),
        verdict=summary.judgement.verdict,
        stage=summary.judgement.stage,
    )


def read_detail(run: Run) -> Detail:
    metrics = json.loads(run.metrics_file.read_text(encoding="utf-8"))
    epoch_mean = metrics.get("mean_test_accuracy")
    return Detail(
        parameters=metrics.get("parameters", {}),
        flops=metrics.get("flops", {}),
        memory=metrics.get("memory", {}),
        environment=metrics.get("environment", {}),
        config=metrics.get("config", {}),
        data=metrics.get("data", {}),
        augmentation=metrics.get("augmentation", {}),
        mean_test_accuracy=None if epoch_mean is None else float(epoch_mean),
    )


def _key(run: Run) -> tuple[str, int]:
    return run.subject, run.seed


def _epochs(details: dict[tuple[str, int], Detail]) -> int:
    first = next(iter(details.values()), None)
    if first is None:
        return 2000
    return int(first.config.get("epochs", 2000))


def _figures(
    directory: Path,
    by_subject: dict[str, list[Run]],
    paper_accuracy_percent: dict[str, float],
) -> tuple[Path, ...]:
    subjects = [subject for subject in SUBJECTS if by_subject[subject]]
    if not subjects:
        shutil.rmtree(directory, ignore_errors=True)
        return ()
    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.glob("*.png"):
        stale.unlink()
    written = []
    for subject in subjects:
        runs = by_subject[subject]
        curves = {run.seed: read_curve(run.curve_file) for run in runs}
        path = directory / f"{subject}.png"
        plot_curves(path, subject, curves, paper_accuracy_percent[subject])
        written.append(path)
    return tuple(written)


def _intro(output_root: Path, document: dict, runs: int, reference: PaperReference) -> str:
    return (
        f"本报告由 `eegconformer-repro report` 从已落盘的结果生成，不重新训练："
        f"共 {runs} 次训练、{len(document['subjects'])} 个受试者，结果根目录 `{output_root}`。"
        f"论文数字取 {reference.location}，录入在 `docs/paper/bci-iv-2a-table2.csv` 并自带页码。"
        "报告里的数字都能在第 8 节指到的文件里找到，流程常量（采样率、时间窗起止、词元数）"
        "来自 spec 与术语表。"
    )


def _verdict_section(document: dict, judgement, reference: PaperReference) -> list[str]:
    lines = [
        "## 1. 判定",
        "",
        f"**{VERDICT_LABELS[judgement.verdict]}**（{STAGE_LABELS[judgement.stage]}）",
        "",
        "| 判据 | 要求 | 实际 | 结果 |",
        "| --- | --- | --- | --- |",
        *[
            f"| {criterion.name} | {criterion.requirement} | {criterion.actual} | {'满足' if criterion.met else '未满足'} |"
            for criterion in criteria(judgement)
        ],
        "",
    ]
    mean = document["mean_accuracy_percent"]
    if mean is not None and not judgement.missing_subjects:
        lines.append(
            f"9 受试者平均最高点准确率 {mean:.2f}%，论文 {reference.average_percent:.2f}%，"
            f"差 {mean - reference.average_percent:+.2f} 个百分点；"
            f"平均 Kappa {document['mean_kappa']:.4f}，论文 {reference.kappa:.4f}。"
            "逐受试者对照见第 3 节。"
        )
    elif mean is not None:
        lines.append(
            f"已到位的 {len(document['subjects'])} 个受试者平均最高点准确率 {mean:.2f}%；"
            f"缺 {len(judgement.missing_subjects)} 个受试者，所以暂不与论文的 "
            f"{reference.average_percent:.2f}% 并排。"
        )
    if judgement.missing_subjects:
        lines += ["", f"缺少结果的受试者：{', '.join(judgement.missing_subjects)}。补齐后重跑汇总与报告命令。"]
    if judgement.verdict == "failed":
        lines += ["", "判定未通过，诊断附录见 `diagnostics.md`；不进入改进，先定位问题。"]
    return lines


def _pipeline_section(details: dict[tuple[str, int], Detail]) -> list[str]:
    first = next(iter(details.values()), None)
    config = first.config if first else {}
    data = first.data if first else {}
    augmentation = first.augmentation if first else {}
    environment = first.environment if first else {}
    model = config.get("model", {})
    channels = model.get("n_chans", 22)
    samples = model.get("n_times", 1000)
    outputs = model.get("n_outputs", 4)
    filters = model.get("n_filters_time", 40)
    kernel = model.get("filter_time_length", 25)
    pool = model.get("pool_time_length", 75)
    stride = model.get("pool_time_stride", 15)
    layers = model.get("num_layers", 6)
    heads = model.get("num_heads", 10)
    epochs = _epochs(details)
    batch = config.get("batch_size", 72)
    segments = config.get("sr_segments", augmentation.get("segments", 8))
    segment_samples = augmentation.get("segment_samples", samples // segments)
    learning_rate = config.get("learning_rate", 2e-4)
    betas = config.get("betas", [0.5, 0.999])
    weight_decay = config.get("weight_decay", 0.0)
    bandpass = data.get("bandpass", {})
    low, high = list(bandpass.get("passband_hz") or [4.0, 40.0])[:2]
    order = bandpass.get("order", 6)
    stopband = bandpass.get("stopband_db", 60)
    filter_type = str(bandpass.get("type", "cheby2"))
    filter_name = FILTER_NAMES.get(filter_type, filter_type)
    phase = bandpass.get("phase")
    phase_text = "零相位实现" if phase == "zero" else (f"{phase} 相位" if phase else "相位未记录")
    tokens = (samples - kernel + 1 - pool) // stride + 1
    standardization = data.get("standardization", {})
    source = str(data.get("source", "unspecified"))
    if source == "bciciv2a":
        dataset = "BCI IV-2a"
        dataset_note = ""
    else:
        dataset = f"数据源 `{source}`"
        dataset_note = "这次的数据源不是 BCI IV-2a，下面按 BCI IV-2a 的配置描述，仅供管道验证。"
    classes = " / ".join(CUE_CLASSES)
    return [
        "## 2. 从原始 GDF 到最终数字",
        "",
        "### 2.1 数据与评估协议",
        "",
        f"数据是 {dataset}：9 个受试者 × 2 个会话 × 每个会话 {N_TRIALS} 个试次，"
        f"{channels} 通道，250 Hz。{dataset_note}评估协议是受试者内跨会话：会话 1 的全部 {N_TRIALS} 个试次训练，"
        f"会话 2 的全部 {N_TRIALS} 个试次测试，不划验证集。会话 2 的类别标签不在 GDF 里"
        "（cue 事件全是 783），取自官方单独发布的 true_labels。四类是"
        f"{classes}，每个会话每类各 {TRIALS_PER_CLASS} 个试次。"
        f"被标记为伪迹（事件 1023）的试次不剔除，每个会话仍是全部 {N_TRIALS} 个。",
        "",
        "### 2.2 时间窗与预处理",
        "",
        f"时间窗以试次起始事件（768）为 0 点，取其后第 500–1499 个采样点，即 [2, 6] 秒、"
        f"{samples} 个采样点，所以一个时间窗是 {channels} 通道 × {samples} 采样点。"
        f"只保留 {channels} 路 EEG，丢弃 EOG，不重采样。"
        f"带通 {low:g}–{high:g} Hz，{order} 阶 {filter_name}（`{filter_type}`），"
        f"阻带 {stopband:g} dB，{phase_text}。"
        "标准化是全局 Z-score：只用会话 1 全部试次、全部通道、全部采样点算单一均值与标准差，"
        "原样套用到两个会话，避免测试集信息进入训练"
        + _standardization_note(standardization)
        + "。时间窗内的 NaN 置 0。",
        "",
        "### 2.3 S&R（分段重组）",
        "",
        f"每个训练 step 现场生成与真实 batch 等量的增强试次"
        f"（{batch} 个，每类 {batch // len(CUE_CLASSES)} 个）："
        f"把同类训练试次切成 {segments} 段、每段 {segment_samples} 个采样点，"
        "第 j 段取自随机抽到的同类试次的第 j 段，时间顺序保留。"
        "增强试次与真实试次拼接后一起前向，所以每步实际对 "
        f"{batch * 2} 个试次取交叉熵均值。",
        "",
        "### 2.4 模型",
        "",
        f"模型直接用 braindecode {environment.get('braindecode', '未记录')} 里作者贡献的 EEGConformer，"
        f"不重新实现：输入 {channels} 通道 × {samples} 采样点，输出 {outputs} 类。"
        f"时间卷积 {filters} 个卷积核、核长 {kernel}；平均池化核 {pool}、步 {stride}；"
        f"{layers} 层自注意力、{heads} 头；池化后得到 {tokens} 个词元。参数量与 FLOPs 见第 4 节。",
        "",
        "### 2.5 训练",
        "",
        f"优化器 Adam，学习率 {_number(learning_rate)}，β = ({betas[0]:g}, {betas[1]:g})，"
        + (f"weight decay {weight_decay:g}，" if weight_decay else "无 weight decay，")
        + f"无学习率调度，batch {batch}，固定 {epochs} 轮，损失是交叉熵。"
        f"每轮结束后在会话 2 的全部 {N_TRIALS} 个试次上评估一次。"
        "每个种子各自从头训练，随机种子显式写入结果文件，可复算。",
        "",
        "### 2.6 读数与指标",
        "",
        "每次训练落盘三个读数：测试准确率曲线的最高点（及其所在轮）、最后一轮、逐轮平均；"
        "每个读数配一个 Kappa（κ = (准确率 − 0.25) / 0.75，4 类时随机水平是 0.25）。"
        "另有参数量、FLOPs、耗时、显存峰值，以及最高点轮与最后一轮的 4 × 4 混淆矩阵"
        "（行是真实类别、列是预测类别）与逐类准确率。复现判据只在最高点上算。",
    ]


def _number(value: float) -> str:
    if abs(value) < 0.01:
        return f"{value:.0e}".replace("e-0", "e-")
    return f"{value:g}"


def _standardization_note(standardization: dict) -> str:
    mean = standardization.get("mean")
    std = standardization.get("std")
    if mean is None or std is None:
        return ""
    return f"（实测均值 {mean:.3g}、标准差 {std:.3g}，见 `metrics.json` 的 `data.standardization`）"


def _comparison_section(
    document: dict,
    reference: PaperReference,
    by_subject: dict[str, list[Run]],
    figures: tuple[Path, ...],
) -> list[str]:
    lines = [
        "## 3. 逐受试者对照与曲线",
        "",
        COMPARISON_PROSE,
        "",
        *comparison_table(document, reference),
    ]
    if not figures:
        return lines
    lines += [
        "",
        "### 3.1 逐受试者曲线",
        "",
        f"每个受试者一张图 `{FIGURES_DIR}/<受试者>.png`：左栏测试准确率（虚线是论文 Table II 该受试者的准确率），"
        "中栏训练准确率，右栏训练损失，每个种子一条线。逐轮曲线本身在 "
        f"`<受试者>/seed-<种子>/{CURVE_FILE}`，共 {len(document['subjects'])} 个受试者、"
        f"{sum(len(runs) for runs in by_subject.values())} 条曲线。",
    ]
    for item in document["subjects"]:
        subject = item["subject"]
        across = item["across_seeds"]
        runs = by_subject[subject]
        best_epochs = " / ".join(str(run.best.epoch) for run in runs)
        readings = " / ".join(f"{to_percent(run.best.test_accuracy):.2f}" for run in runs)
        seeds = " / ".join(str(run.seed) for run in runs)
        lines += [
            "",
            f"#### {subject}",
            "",
            f"![{subject} 逐轮曲线]({FIGURES_DIR}/{subject}.png)",
            "",
            f"最高点 {across['best_accuracy_percent']['mean']:.2f}% ± {across['best_accuracy_percent']['std']:.2f}"
            f"（种子 {seeds}：{readings}），最高点所在轮 {best_epochs}；"
            f"最后一轮 {across['last_accuracy_percent']['mean']:.2f}% ± {across['last_accuracy_percent']['std']:.2f}。",
        ]
    return lines


def _profile_section(runs: list[Run], details: dict[tuple[str, int], Detail]) -> list[str]:
    lines = ["## 4. 基准模型画像", "", "### 4.1 参数量分项", ""]
    first = next(iter(details.values()), None)
    if first is None or not first.parameters:
        return lines + ["尚无训练结果，参数量、FLOPs、耗时与显存待补。"]
    parameters = first.parameters
    total = parameters.get("total", 0)
    by_module = parameters.get("by_module", {})
    lines += [
        "| 模块 | 参数量 |",
        "| --- | --- |",
        *[f"| {name} | {count:,} |" for name, count in by_module.items()],
        f"| 合计 | {total:,} |",
        "",
        *_parameter_note(parameters),
        "",
        "### 4.2 FLOPs",
        "",
    ]
    flops = first.flops
    if flops:
        lines += [
            f"每个时间窗 {flops.get('per_window', 0):,} 次浮点运算。"
            f"统计口径：{flops.get('scope', '未记录')}；工具 `{flops.get('method', '未记录')}`；"
            f"设备 {flops.get('device', '未记录')}。",
            "",
        ]
    seconds = [run.total_seconds for run in runs]
    memory = [run.max_gpu_bytes for run in runs if run.max_gpu_bytes is not None]
    epochs = _epochs(details)
    lines += ["### 4.3 耗时与显存", ""]
    lines.append(
        f"{len(runs)} 次训练合计 {sum(seconds) / 3600:.2f} 小时；单次耗时 {min(seconds):.1f}–{max(seconds):.1f} s，"
        f"平均 {np.mean(seconds):.1f} s（全程平均每轮约 {np.mean(seconds) / epochs:.2f} s）。"
    )
    if memory:
        mib = [value / 1024 / 1024 for value in memory]
        lines.append(
            f"显存峰值单次 {min(mib):.1f}–{max(mib):.1f} MiB，口径 `{first.memory.get('method', '未记录')}`。"
        )
    return lines


def _parameter_note(parameters: dict) -> list[str]:
    total = parameters.get("total", 0)
    head = parameters.get("head_first_layer") or 0
    notes = parameters.get("notes") or []
    if notes:
        return [str(note) for note in notes]
    paper = parameters.get("paper_reference") or {}
    paper_total = paper.get("total")
    if not paper_total:
        return [f"合计 {total:,}（约 {total / 1e6:.2f} M）。"]
    tolerance = float(paper.get("tolerance", 0.01)) * 100
    deviation = abs(total - paper_total) / paper_total * 100
    within = "在容差内" if deviation <= tolerance else "超过容差"
    return [
        f"合计 {total:,}（约 {total / 1e6:.2f} M），手算基准 {paper_total:,}（约 {paper_total / 1e6:.2f} M），"
        f"偏差 {deviation:.2f}%，{within}（容差 {tolerance:.0f}%）。"
        f"其中分类头第一层 {head:,}（约 {head / 1e6:.2f} M），手算基准 {paper.get('head_first_layer', 0):,}。"
    ]


def _reading_rule_section(
    document: dict, runs: list[Run], details: dict[tuple[str, int], Detail], epochs: int
) -> list[str]:
    epoch_means: dict[str, list[float]] = {subject: [] for subject in SUBJECTS}
    for run in runs:
        value = details[_key(run)].mean_test_accuracy
        if value is not None:
            epoch_means[run.subject].append(value)
    lines = [
        f"## 5. 「{epochs} 轮取最高点」这条评估规则",
        "",
        "### 5.1 规则是什么",
        "",
        f"论文 Table II 每格只有一个数，作者代码在每轮结束后于会话 2 上评估，并记录整个训练过程中"
        f"测试准确率的最高点。所以复现的读数是「{epochs} 轮里测试准确率最高的那一轮」，"
        "不是最后一轮的快照，也不是逐轮准确率的平均。",
        "",
        "### 5.2 它对数字的影响（实测）",
        "",
        "| 受试者 | 最高点 % | 最后一轮 % | 逐轮平均 % | 最高点种子极差 | 最后一轮种子极差 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in document["subjects"]:
        subject = item["subject"]
        across = item["across_seeds"]
        epoch_mean = epoch_means[subject]
        reported = f"{np.mean(epoch_mean) * 100:.2f}" if epoch_mean else "—"
        lines.append(
            f"| {subject}"
            f" | {across['best_accuracy_percent']['mean']:.2f}"
            f" | {across['last_accuracy_percent']['mean']:.2f}"
            f" | {reported}"
            f" | {across['best_accuracy_percent']['range']:.2f}"
            f" | {across['last_accuracy_percent']['range']:.2f} |"
        )
    best_mean = document["mean_accuracy_percent"]
    if best_mean is not None and not document["missing_subjects"]:
        last_mean = float(
            np.mean([item["across_seeds"]["last_accuracy_percent"]["mean"] for item in document["subjects"]])
        )
        per_subject_means = [float(np.mean(values)) for values in epoch_means.values() if values]
        epoch_mean = float(np.mean(per_subject_means)) * 100 if per_subject_means else None
        best_epochs = sorted(run.best.epoch for run in runs)
        best_ranges = [item["across_seeds"]["best_accuracy_percent"]["range"] for item in document["subjects"]]
        last_ranges = [item["across_seeds"]["last_accuracy_percent"]["range"] for item in document["subjects"]]
        median_epoch = int(round(float(np.median(best_epochs))))
        peak_position = "训练后段" if median_epoch > epochs / 2 else "训练前段"
        best_range_mean = float(np.mean(best_ranges))
        last_range_mean = float(np.mean(last_ranges))
        single_seed = max(len(item["runs"]) for item in document["subjects"]) < 2
        if single_seed:
            stability = (
                f"种子波动上，每个受试者只有 1 个种子，极差都是 {best_range_mean:.2f} 个百分点："
                "种子间波动无从比较，补到 3 个种子后这一段会给出结论。"
            )
        elif best_range_mean < last_range_mean:
            stability = (
                f"种子波动上，最高点的极差平均 {best_range_mean:.2f} 个百分点"
                f"（{min(best_ranges):.2f}–{max(best_ranges):.2f}），"
                f"最后一轮平均 {last_range_mean:.2f} 个百分点"
                f"（{min(last_ranges):.2f}–{max(last_ranges):.2f}）："
                "取最高点拿到的读数比最后一轮更稳，因为它压掉的是末轮那段大幅摆动。"
            )
        elif best_range_mean > last_range_mean:
            stability = (
                f"种子波动上，最高点的极差平均 {best_range_mean:.2f} 个百分点"
                f"（{min(best_ranges):.2f}–{max(best_ranges):.2f}），"
                f"最后一轮平均 {last_range_mean:.2f} 个百分点"
                f"（{min(last_ranges):.2f}–{max(last_ranges):.2f}）："
                "最高点的读数对种子更敏感，取最高点并不能换来稳定性。"
            )
        else:
            stability = (
                f"种子波动上，最高点与最后一轮的极差都是 "
                f"{best_range_mean:.2f} 个百分点：两者的稳定性看不出差别。"
            )
        lines += [
            f"| 9 受试者平均 | {best_mean:.2f} | {last_mean:.2f} | "
            + ("—" if epoch_mean is None else f"{epoch_mean:.2f}")
            + " | — | — |",
            "",
            f"取最高点比取最后一轮高 {best_mean - last_mean:.2f} 个百分点"
            + ("" if epoch_mean is None else f"，比取逐轮平均高 {best_mean - epoch_mean:.2f} 个百分点")
            + "；"
            f"最高点出现的轮次中位数是 {median_epoch} 轮（范围 {best_epochs[0]}–{best_epochs[-1]}），"
            f"落在{peak_position}。",
            "",
            stability,
            "",
            "### 5.3 为什么仍然这样用",
            "",
            "这条规则来自论文与作者代码，复现必须照做，否则数字不可比。代价是读数变成对整条轨迹取的上界："
            f"它比末轮高 {best_mean - last_mean:.2f} 点，换种子会漂 {min(best_ranges):.2f}–{max(best_ranges):.2f} 点，"
            "所以判据同时要求「9 受试者平均落在区间内」与「逐受试者偏差不超过 10 个点的至少 7/9」，"
            "并且把种子补到 3 个才给最终判定。"
            f"逐轮曲线全部入库（`{CURVE_FILE}`，{len(runs)} 条 × 每轮一行），"
            "后续讨论成果真实性、判断某个改进是否真实时，可以直接在这些曲线上算别的读数"
            "（最后一轮、逐轮平均、曲线下面积等），不必重跑训练。",
        ]
    return lines


def _hyperparameter_section(hyperparameters: Path) -> list[str]:
    lines = [
        "## 6. 超参来源等级",
        "",
        f"以下是 `{hyperparameters.as_posix()}` 的正文，生成报告时嵌入（只把标题降一级以适配本章层级），"
        "避免两处维护。",
        "",
    ]
    if not hyperparameters.exists():
        return lines + [f"缺少 `{hyperparameters.as_posix()}`，超参来源等级表待补。"]
    body = hyperparameters.read_text(encoding="utf-8").splitlines()
    for line in body:
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            lines.append("#" + line)
        elif line.startswith("### "):
            lines.append("#" + line)
        else:
            lines.append(line)
    return lines


def _environment_section(details: dict[tuple[str, int], Detail]) -> list[str]:
    lines = ["## 7. 软件与硬件环境", ""]
    first = next(iter(details.values()), None)
    if first is None or not first.environment:
        return lines + ["尚无训练结果，环境信息待补。"]
    environment = first.environment
    gpus = environment.get("gpus") or ["未记录"]
    lines += [
        f"硬件：GPU {', '.join(gpus)}；CPU {environment.get('cpu', '未记录')}。",
        "",
        f"软件：Python {environment.get('python', '未记录')}、"
        f"torch {environment.get('torch', '未记录')}（CUDA {environment.get('cuda_build', '未记录')}）、"
        f"braindecode {environment.get('braindecode', '未记录')}、mne {environment.get('mne', '未记录')}。",
        "",
        f"训练设备 {first.flops.get('device', '未记录')}；耗时与显存峰值见 4.3。",
    ]
    return lines


def _trace_section(output_root: Path) -> list[str]:
    return [
        "## 8. 数字溯源",
        "",
        "除论文数字与流程常量（采样率 250 Hz、术语表定义的时间窗，来自论文 §IV-A p.713、spec 与 GLOSSARY.md）外，"
        "报告里的每个数字都由 `eegconformer-repro report` 从下表文件读取后写入，没有手工录入。"
        "第 6 节嵌入的是来源表原文，其中的实测数字（如早期 20 轮短测的耗时与准确率）不属本命令生成，"
        "也不随重跑更新。",
        "",
        "| 报告里的数字 | 来源文件 | 字段 |",
        "| --- | --- | --- |",
        "| 判定、判据实际值、9 受试者平均准确率与平均 Kappa | `summary.json` | `verdict` `criteria` `mean_accuracy_percent` `mean_kappa` `subjects_within_tolerance` |",
        "| 逐受试者均值 ± 标准差、偏差、种子极差 | `summary.json` | `subjects[].across_seeds` `subjects[].deviation_points` |",
        "| 每次训练的最高点、最后一轮、逐轮平均、Kappa | `metrics.json` | `best.test_accuracy` `last.test_accuracy` `mean_test_accuracy` `best.epoch` |",
        f"| 逐轮曲线 | `{CURVE_FILE}` | `epoch` `train_loss` `train_accuracy` `test_loss` `test_accuracy` `epoch_seconds` |",
        "| 参数量、FLOPs、耗时、显存 | `metrics.json` | `parameters` `flops` `timing.total_seconds` `memory.max_gpu_bytes` |",
        "| 软件与硬件 | `metrics.json` | `environment` |",
        "| 预处理参数（带通、标准化统计量）与数据来源 | `metrics.json` | `data.source` `data.bandpass` `data.standardization` |",
        "| 模型与训练设置（卷积核、层数、头数、词元数、学习率、β、轮数、batch、段数） | `metrics.json` | `config.model` `config.epochs` `config.batch_size` `config.learning_rate` `config.betas` `config.weight_decay` `config.sr_segments` `augmentation.segment_samples` |",
        "| 论文数字与页码 | `docs/paper/bci-iv-2a-table2.csv` | 每行自带 `table` `page` |",
        "",
        f"结果根目录是 `{output_root}`，每个受试者每种子的目录是 `<受试者>/seed-<种子>/`，"
        f"内含 `{METRICS_FILE}` 与 `{CURVE_FILE}`。`summary.json` 与 `summary.md` 由同一次运行的汇总命令写出，"
        "生成报告时一并刷新。",
    ]


def _rerun_section() -> list[str]:
    return [
        "## 9. 重跑",
        "",
        "```bash",
        "uv sync",
        "uv run eegconformer-repro data check",
        "uv run eegconformer-repro batch --seeds 0 1 2",
        "uv run eegconformer-repro summarize",
        "uv run eegconformer-repro report",
        "```",
        "",
        "重跑会把本报告里的数字全部重算，论文数字不需要重录。"
        "原始数据与模型权重不进 git，检查点只保留最新一份且不入库；逐轮曲线、指标、汇总与本报告入库。",
    ]
