import shutil
from collections.abc import Mapping
from pathlib import Path

from eegconformer_repro.bciciv2a import CUE_CLASSES
from eegconformer_repro.metrics import Reading
from eegconformer_repro.results import Curve, Run, read_curve
from eegconformer_repro.train import CURVE_FILE, METRICS_FILE

APPENDIX_FILE = "diagnostics.md"
FIGURES_DIR = "diagnostics"
PANELS = (
    ("test_accuracy", "test accuracy %", 100, (0, 100)),
    ("train_accuracy", "train accuracy %", 100, (0, 100)),
    ("train_loss", "train loss", 1, None),
)


def write_appendix(
    root: Path,
    by_subject: Mapping[str, list[Run]],
    paper_accuracy_percent: Mapping[str, float],
) -> Path:
    figures = root / FIGURES_DIR
    figures.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 诊断附录",
        "",
        f"判定**未通过**。本附录由汇总命令自动生成，只读取已落盘的 `{CURVE_FILE}` 与 `{METRICS_FILE}`，不重新训练。",
        "",
        f"每个受试者一张图 `{FIGURES_DIR}/<受试者>.png`：左栏测试准确率（虚线是论文 Table II 该受试者的准确率），"
        "中栏训练准确率，右栏训练损失，每种子的读数各一条线。"
        "混淆矩阵与逐类准确率取最高点轮与最后一轮，行是真实类别、列是预测类别。",
        "",
    ]
    for subject, runs in by_subject.items():
        if not runs:
            continue
        curves = {run.seed: read_curve(run.curve_file) for run in runs}
        plot_curves(figures / f"{subject}.png", subject, curves, paper_accuracy_percent[subject])
        lines += [
            f"## {subject}",
            "",
            f"种子 {', '.join(str(run.seed) for run in runs)}",
            "",
            f"![{subject} 逐轮曲线]({FIGURES_DIR}/{subject}.png)",
            "",
        ]
        for run in runs:
            for label, reading in (("最高点", run.best), ("最后一轮", run.last)):
                lines += [
                    f"### 混淆矩阵（{label}，第 {reading.epoch} 轮，种子 {run.seed}）",
                    "",
                    *confusion_table(reading),
                    "",
                ]
    path = root / APPENDIX_FILE
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def remove_appendix(root: Path) -> None:
    (root / APPENDIX_FILE).unlink(missing_ok=True)
    shutil.rmtree(root / FIGURES_DIR, ignore_errors=True)


def confusion_table(reading: Reading) -> list[str]:
    lines = [
        "| 真实 ＼ 预测 | " + " | ".join(CUE_CLASSES) + " | 逐类准确率 % |",
        "| " + " | ".join("---" for _ in range(len(CUE_CLASSES) + 2)) + " |",
    ]
    for index, name in enumerate(CUE_CLASSES):
        row = " | ".join(str(cell) for cell in reading.confusion[index])
        accuracy = reading.per_class_accuracy[index] * 100
        lines.append(f"| {name} | {row} | {accuracy:.1f} |")
    return lines


def plot_curves(
    path: Path, subject: str, curves: Mapping[int, Curve], paper_percent: float
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    figure, axes = plt.subplots(1, len(PANELS), figsize=(5 * len(PANELS), 4))
    for axis, (column, ylabel, scale, ylim) in zip(axes, PANELS):
        for seed, curve in sorted(curves.items()):
            values = [value * scale for value in getattr(curve, column)]
            axis.plot(curve.epoch, values, linewidth=0.8, label=f"seed {seed}")
        axis.set_xlabel("epoch")
        axis.set_ylabel(ylabel)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if ylim is not None:
            axis.set_ylim(*ylim)
    axes[0].axhline(paper_percent, color="black", linestyle="--", linewidth=0.8, label="paper")
    for axis in axes:
        axis.legend(fontsize=8)
    figure.suptitle(subject)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
