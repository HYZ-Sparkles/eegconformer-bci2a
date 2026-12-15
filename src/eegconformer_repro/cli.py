import argparse
import io
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TextIO, cast

from eegconformer_repro.bciciv2a import (
    MISSING_DATA_GUIDANCE,
    N_TRIALS,
    SESSION_LABELS,
    SUBJECTS,
    TRIALS_PER_CLASS,
    check_dataset,
    check_subject,
    load_windows,
)
from eegconformer_repro.config import TrainingConfig
from eegconformer_repro.data import Windows, toy_windows
from eegconformer_repro.environment import current_environment, format_environment
from eegconformer_repro.paper import TABLE2_FILE, read_reference
from eegconformer_repro.report import FIGURES_DIR, HYPERPARAMETERS_FILE, write_report
from eegconformer_repro.summary import STAGE_LABELS, VERDICT_LABELS, criteria, write_summary
from eegconformer_repro.train import (
    COMPLETED,
    INTERRUPTED,
    RESUMABLE,
    StopSignal,
    TrainingReport,
    run_training,
    tiny_model_config,
    training_status,
)

DEFAULT_DATA_ROOT = Path("data")
DEFAULT_REPORT = Path("docs") / "reproduction" / "report.md"
DEFAULT_HYPERPARAMETERS = Path("docs") / "reproduction" / HYPERPARAMETERS_FILE
INTERRUPTED_EXIT_CODE = 130


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eegconformer-repro")
    subparsers = parser.add_subparsers(dest="command", required=True)

    env = subparsers.add_parser("env", help="打印 Python、torch、CUDA、braindecode、mne 的版本")
    env.set_defaults(run=run_env)

    data = subparsers.add_parser("data", help="检查与准备 BCI IV-2a 原始数据")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    check = data_commands.add_parser("check", help="检查原始 GDF 与官方标签文件是否齐全可读")
    check.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="数据根目录")
    check.set_defaults(run=run_data_check)
    prepare = data_commands.add_parser("prepare", help="输出每受试者每会话的试次数与类别分布")
    prepare.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="数据根目录")
    prepare.set_defaults(run=run_data_prepare)

    train = subparsers.add_parser("train", help="跑一次训练并落盘逐轮曲线与指标")
    train.add_argument("--subject", required=True, help="受试者编号，如 S01")
    train.add_argument("--seed", type=int, required=True, help="随机种子")
    train.add_argument("--resume", action="store_true", help="从最新检查点继续训练")
    _add_training_arguments(train)
    train.set_defaults(run=run_train)

    batch = subparsers.add_parser(
        "batch", help="按受试者 × 种子逐个训练，跳过已完成的、续跑有检查点的"
    )
    batch.add_argument("--subjects", nargs="+", default=list(SUBJECTS), help="受试者编号列表")
    batch.add_argument("--seeds", nargs="+", type=int, default=[0], help="随机种子列表")
    _add_training_arguments(batch)
    batch.set_defaults(run=run_batch)

    summarize = subparsers.add_parser(
        "summarize", help="读取已落盘的结果，生成与论文 Table II 的逐受试者对照与判定"
    )
    summarize.add_argument("--output", type=Path, default=Path("results"), help="结果根目录")
    summarize.add_argument(
        "--paper-table", type=Path, default=TABLE2_FILE, help="论文 Table II 的录入文件"
    )
    summarize.set_defaults(run=run_summarize)

    report = subparsers.add_parser(
        "report", help="读取已落盘的结果，生成复现报告与逐受试者曲线"
    )
    report.add_argument("--output", type=Path, default=Path("results"), help="结果根目录")
    report.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="报告输出路径")
    report.add_argument(
        "--hyperparameters", type=Path, default=DEFAULT_HYPERPARAMETERS, help="超参来源等级表"
    )
    report.add_argument(
        "--paper-table", type=Path, default=TABLE2_FILE, help="论文 Table II 的录入文件"
    )
    report.set_defaults(run=run_report)
    return parser


def _add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--epochs", type=int, default=TrainingConfig.epochs, help="训练轮数")
    parser.add_argument(
        "--batch-size", type=int, default=TrainingConfig.batch_size, help="batch 大小"
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=TrainingConfig.checkpoint_interval,
        help="每隔多少轮保存一次检查点",
    )
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda")
    parser.add_argument("--output", type=Path, default=Path("results"), help="结果根目录")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="数据根目录")
    parser.add_argument("--tiny-model", action="store_true", help="换成极小模型，仅用于快速验证")
    parser.add_argument("--toy-data", action="store_true", help="用玩具张量代替 BCI IV-2a 时间窗")


def run_env(args: argparse.Namespace, stream: TextIO) -> int:
    stream.write(format_environment(current_environment()) + "\n")
    return 0


def run_data_check(args: argparse.Namespace, stream: TextIO) -> int:
    check = check_dataset(args.data_root)
    for item in check.files:
        stream.write(f"{'OK' if item.valid else '不可用'}  {item.path}  {item.detail}\n")
    if not check.ok:
        return _refuse_incomplete(check, stream)
    stream.write(f"\n数据完整：{len(check.files)} 个文件全部可读\n")
    return 0


def run_data_prepare(args: argparse.Namespace, stream: TextIO) -> int:
    check = check_dataset(args.data_root)
    if not check.ok:
        for item in check.problems():
            stream.write(f"不可用  {item.path}  {item.detail}\n")
        return _refuse_incomplete(check, stream)

    unexpected = []
    for subject in SUBJECTS:
        prepared = load_windows(args.data_root, subject)
        for session, label in SESSION_LABELS.items():
            report = prepared.report["sessions"][session]
            counts = "  ".join(f"{name} {count}" for name, count in report["class_counts"].items())
            agreement = report["cue_agreement"]
            suffix = f"  cue 与官方标签一致 {agreement:.1%}" if agreement is not None else ""
            stream.write(f"{subject} {label}  {report['trials']} 试次  {counts}{suffix}\n")
            if report["trials"] != N_TRIALS or any(
                count != TRIALS_PER_CLASS for count in report["class_counts"].values()
            ):
                unexpected.append(f"{subject} {label}：试次数或类别分布不符")
            if agreement is not None and agreement != 1.0:
                unexpected.append(f"{subject} {label}：cue 事件与官方标签只有 {agreement:.1%} 一致")
    if unexpected:
        stream.write(f"\n{len(unexpected)} 个会话不符合「288 试次、4 类各 72」：{', '.join(unexpected)}\n")
        return 1
    stream.write(
        f"\n{len(SUBJECTS)} 受试者 × 2 会话，每会话 {N_TRIALS} 试次，4 类各 {TRIALS_PER_CLASS}\n"
    )
    return 0


def run_train(args: argparse.Namespace, stream: TextIO) -> int:
    if args.subject not in SUBJECTS:
        stream.write(f"未知受试者 {args.subject}，可选：{', '.join(SUBJECTS)}\n")
        return 1
    config = _training_config(args, args.subject, args.seed)
    with StopSignal() as stop:
        return _run_task(
            args,
            config,
            {},
            stream,
            stop,
            resume=args.resume,
            skip_completed=args.resume,
        )


def run_batch(args: argparse.Namespace, stream: TextIO) -> int:
    unknown = [subject for subject in args.subjects if subject not in SUBJECTS]
    if unknown:
        stream.write(f"未知受试者 {', '.join(unknown)}，可选：{', '.join(SUBJECTS)}\n")
        return 1
    prepared: dict[str, tuple[Windows, dict]] = {}
    with StopSignal() as stop:
        for subject in args.subjects:
            for seed in args.seeds:
                config = _training_config(args, subject, seed)
                code = _run_task(
                    args, config, prepared, stream, stop, resume=True, skip_completed=True
                )
                if code != 0:
                    return code
    return 0


def run_report(args: argparse.Namespace, stream: TextIO) -> int:
    report = write_report(
        args.output, read_reference(args.paper_table), args.hyperparameters, args.report
    )
    stream.write(f"{report.runs} 次训练、{report.subjects} 个受试者 → {report.path}\n")
    stream.write(
        f"判定：{VERDICT_LABELS[report.verdict]}（{STAGE_LABELS[report.stage]}）\n"
    )
    stream.write(f"曲线图 {len(report.figures)} 张 → {report.path.parent / FIGURES_DIR}\n")
    return 0


def run_summarize(args: argparse.Namespace, stream: TextIO) -> int:
    summary = write_summary(args.output, read_reference(args.paper_table))
    judgement = summary.judgement
    stream.write(f"{summary.runs} 次训练、{summary.subjects} 个受试者 → {summary.markdown}\n")
    stream.write(f"判定：{VERDICT_LABELS[judgement.verdict]}（{STAGE_LABELS[judgement.stage]}）\n")
    for criterion in criteria(judgement):
        met = "满足" if criterion.met else "未满足"
        stream.write(f"  {criterion.name} {criterion.actual}（要求 {criterion.requirement}）：{met}\n")
    if summary.diagnostics is not None:
        stream.write(f"  诊断附录 → {summary.diagnostics}\n")
    return 0


def _run_task(
    args: argparse.Namespace,
    config: TrainingConfig,
    prepared: dict[str, tuple[Windows, dict]],
    stream: TextIO,
    stop: StopSignal,
    resume: bool,
    skip_completed: bool,
) -> int:
    output_dir = args.output / config.subject / f"seed-{config.seed}"
    status = training_status(output_dir, config)
    if skip_completed and status == COMPLETED:
        stream.write(f"{config.subject} seed {config.seed}：跳过（已有 {config.epochs} 轮完整结果）\n")
        return 0
    loaded = _windows(args, config, prepared, stream)
    if loaded is None:
        return 1
    windows, provenance = loaded
    resumed = resume and status == RESUMABLE
    stream.write(f"{config.subject} seed {config.seed}：{'续跑' if resumed else '从头开始'}\n")
    report = run_training(
        config,
        windows,
        output_dir,
        provenance,
        resume=resumed,
        should_stop=stop.after_epoch,
    )
    if report.status == INTERRUPTED:
        stream.write(f"{config.subject} seed {config.seed}：中断，{_checkpoint_note(report)}\n")
        return INTERRUPTED_EXIT_CODE
    stream.write(_report_line(config, report) + "\n")
    return 0


def _training_config(args: argparse.Namespace, subject: str, seed: int) -> TrainingConfig:
    config = TrainingConfig(
        subject=subject,
        seed=seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        checkpoint_interval=args.checkpoint_interval,
        device=args.device,
    )
    if args.tiny_model:
        config = replace(config, model=tiny_model_config(config.model))
    return config


def _windows(
    args: argparse.Namespace,
    config: TrainingConfig,
    prepared: dict[str, tuple[Windows, dict]],
    stream: TextIO,
) -> tuple[Windows, dict] | None:
    if args.toy_data:
        return toy_windows(config.model, config.seed), {"source": "toy"}
    if config.subject not in prepared:
        check = check_subject(args.data_root, config.subject)
        if not check.ok:
            for item in check.problems():
                stream.write(f"不可用  {item.path}  {item.detail}\n")
            _refuse_incomplete(check, stream)
            return None
        loaded = load_windows(args.data_root, config.subject)
        prepared[config.subject] = (loaded.windows, loaded.report)
    return prepared[config.subject]


def _checkpoint_note(report: TrainingReport) -> str:
    if report.checkpoint_epoch is None:
        return "本轮没跑完，没有覆盖已有检查点"
    return f"已保存第 {report.checkpoint_epoch} 轮检查点"


def _report_line(config: TrainingConfig, report: TrainingReport) -> str:
    return (
        f"{config.subject} seed {config.seed}：完成 {report.epochs} 轮，"
        f"最高点 {report.best_test_accuracy:.4f}（第 {report.best_epoch} 轮，"
        f"kappa {report.best_kappa:.4f}）→ {report.output_dir}"
    )


def _refuse_incomplete(check, stream: TextIO) -> int:
    stream.write(f"\n{len(check.problems())} / {len(check.files)} 个文件不可用\n")
    stream.write(MISSING_DATA_GUIDANCE + "\n")
    return 1


def main(argv: Sequence[str] | None = None, stream: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    if stream is None:
        cast(io.TextIOWrapper, sys.stdout).reconfigure(encoding="utf-8", line_buffering=True)
        stream = sys.stdout
    return args.run(args, stream)
