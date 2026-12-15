import argparse
import io
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import NoReturn, TextIO, cast

from eegconformer_repro import frozen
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
from eegconformer_repro.compare import (
    COMPARE_MARKDOWN,
    STAGES,
    CompareError,
    build_comparison,
    claim_for,
    write_comparison,
)
from eegconformer_repro.data import Windows, toy_windows
from eegconformer_repro.environment import current_environment, format_environment
from eegconformer_repro.paper import TABLE2_FILE, read_reference
from eegconformer_repro.report import FIGURES_DIR, HYPERPARAMETERS_FILE, write_report
from eegconformer_repro.spec import repo_root
from eegconformer_repro.summary import STAGE_LABELS, VERDICT_LABELS, criteria, write_summary
from eegconformer_repro.train import (
    COMPLETED,
    DEFAULT_ANCHOR_INTERVAL,
    INTERRUPTED,
    RESUMABLE,
    StopSignal,
    TrainingReport,
    anchor_interval_error,
    run_training,
    tiny_model_config,
    training_status,
)
from eegconformer_repro.variants import (
    CLAIMS,
    Variant,
    VariantError,
    resolve_variant,
)

DEFAULT_DATA_ROOT = Path("data")
RESULTS_DIRECTORY = "results"
DEFAULT_REPORT = Path("docs") / "reproduction" / "report.md"
DEFAULT_HYPERPARAMETERS = Path("docs") / "reproduction" / HYPERPARAMETERS_FILE
INTERRUPTED_EXIT_CODE = 130


class UsageError(Exception):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise UsageError(message)


def _anchor_interval(text: str) -> int:
    try:
        interval = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"锚点间隔必须是整数，当前是 {text}") from error
    if interval < 0:
        raise argparse.ArgumentTypeError(anchor_interval_error(interval))
    return interval


def build_parser() -> argparse.ArgumentParser:
    parser = Parser(prog="eegconformer-repro")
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

    compare = subparsers.add_parser(
        "compare", help="从基准臂与变体臂的曲线现算四读数、配对差与判定"
    )
    compare.add_argument(
        "--baseline", type=Path, default=Path(RESULTS_DIRECTORY), help="基准臂结果根目录"
    )
    compare.add_argument("--variant", type=Path, required=True, help="变体臂结果根目录")
    compare.add_argument("--stage", choices=STAGES, required=True, help="pilot / semi / full")
    compare.add_argument(
        "--claim",
        choices=CLAIMS,
        default=None,
        help=(
            "改进类型：accurate（更准）/ lighter（更轻）/ cheaper（更省）；"
            "省略时取变体 CLAIM 声明的值"
        ),
    )
    compare.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"{COMPARE_MARKDOWN} 输出路径，同时写同名 .json",
    )
    compare.set_defaults(run=run_compare)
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
    parser.add_argument("--variant", default="baseline", help="变体 slug，默认 baseline")
    parser.add_argument(
        "--config", dest="config_name", default=None, help="预登记配置名；变体只有 1 个时可省"
    )
    parser.add_argument("--output", type=Path, default=Path("results"), help="结果根目录")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="数据根目录")
    parser.add_argument("--tiny-model", action="store_true", help="换成极小模型，仅用于快速验证")
    parser.add_argument("--toy-data", action="store_true", help="用玩具张量代替 BCI IV-2a 时间窗")
    parser.add_argument(
        "--exclusive-timing",
        action="store_true",
        help="声明本次训练在独占 GPU 窗口运行，记录 gpu_slots=1 与 exclusive_window=true",
    )
    parser.add_argument(
        "--stage",
        choices=tuple(frozen.STAGE_SEEDS),
        default="full",
        help="pilot / semi / full；决定受试者与种子的允许集合",
    )
    parser.add_argument(
        "--anchor-interval",
        type=_anchor_interval,
        default=DEFAULT_ANCHOR_INTERVAL,
        help="每隔多少轮插一个冻结基准锚点轮，0 = 关闭锚点",
    )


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
    variant = _prepare(args, stream)
    if variant is None:
        return 1
    config = _training_config(args, variant, args.subject, args.seed, stream)
    if config is None:
        return 1
    mode = _frozen_mode(args)
    if not _verify_frozen(config, mode, args.stage, stream):
        return 1
    if not _verify_output(args, mode, stream):
        return 1
    if not _verify_probe(config, variant, stream):
        return 1
    with StopSignal() as stop:
        return _run_task(
            args,
            config,
            {},
            stream,
            stop,
            resume=args.resume,
            skip_completed=args.resume,
            variant=variant,
            mode=mode,
            digests=DatasetDigests(),
        )


def run_batch(args: argparse.Namespace, stream: TextIO) -> int:
    unknown = [subject for subject in args.subjects if subject not in SUBJECTS]
    if unknown:
        stream.write(f"未知受试者 {', '.join(unknown)}，可选：{', '.join(SUBJECTS)}\n")
        return 1
    variant = _prepare(args, stream)
    if variant is None:
        return 1
    mode = _frozen_mode(args)
    if not _verify_output(args, mode, stream):
        return 1
    prepared: dict[str, tuple[Windows, dict]] = {}
    digests = DatasetDigests()
    with StopSignal() as stop:
        for subject in args.subjects:
            for seed in args.seeds:
                config = _training_config(args, variant, subject, seed, stream)
                if config is None:
                    return 1
                if not _verify_frozen(config, mode, args.stage, stream):
                    return 1
                if not _verify_probe(config, variant, stream):
                    return 1
                code = _run_task(
                    args,
                    config,
                    prepared,
                    stream,
                    stop,
                    resume=True,
                    skip_completed=True,
                    variant=variant,
                    mode=mode,
                    digests=digests,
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


def run_compare(args: argparse.Namespace, stream: TextIO) -> int:
    try:
        claim = claim_for(args.variant, args.claim)
        comparison = build_comparison(args.baseline, args.variant, args.stage, claim)
    except (CompareError, VariantError) as error:
        stream.write(f"{error}\n")
        return 1
    stream.write(comparison.markdown)
    if args.out is not None:
        markdown_path, document_path = write_comparison(comparison, args.out)
        stream.write(f"\n{markdown_path} 与 {document_path} 已写出\n")
    return 0


class DatasetDigests:
    def __init__(self) -> None:
        self._values: dict[tuple[str, str], str | None] = {}

    def sha256(self, data_root: Path, mode: frozen.Mode) -> str | None:
        key = (str(Path(data_root).resolve()), mode)
        if key not in self._values:
            self._values[key] = (
                None if mode == frozen.RELAXED else frozen.verified_dataset_digest(data_root)
            )
        return self._values[key]


def _run_task(
    args: argparse.Namespace,
    config: TrainingConfig,
    prepared: dict[str, tuple[Windows, dict]],
    stream: TextIO,
    stop: StopSignal,
    resume: bool,
    skip_completed: bool,
    variant: Variant,
    mode: frozen.Mode,
    digests: DatasetDigests,
) -> int:
    output_dir = args.output / config.subject / f"seed-{config.seed}"
    status = training_status(output_dir, config)
    if skip_completed and status == COMPLETED:
        stream.write(f"{config.subject} seed {config.seed}：跳过（已有 {config.epochs} 轮完整结果）\n")
        return 0
    if mode == frozen.STRICT and not _refuse_missing_data(args, stream):
        return 1
    try:
        dataset_sha256 = digests.sha256(args.data_root, mode)
    except frozen.FrozenSurfaceError as error:
        stream.write(f"{error}\n")
        return 1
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
        variant=variant,
        dataset_sha256=dataset_sha256,
        exclusive_timing=args.exclusive_timing and not args.toy_data,
        anchor_interval=args.anchor_interval,
    )
    if report.status == INTERRUPTED:
        stream.write(f"{config.subject} seed {config.seed}：中断，{_checkpoint_note(report)}\n")
        return INTERRUPTED_EXIT_CODE
    stream.write(_report_line(config, report) + "\n")
    return 0


def _training_config(
    args: argparse.Namespace,
    variant: Variant,
    subject: str,
    seed: int,
    stream: TextIO,
) -> TrainingConfig | None:
    try:
        config_name = variant.resolve_config_name(args.config_name)
    except VariantError as error:
        stream.write(f"{error}\n")
        return None
    config = TrainingConfig(
        subject=subject,
        seed=seed,
        variant=variant.name,
        config_name=config_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        checkpoint_interval=args.checkpoint_interval,
        device=args.device,
    )
    config = variant.apply(config)
    if args.tiny_model:
        config = replace(config, model=tiny_model_config(config.model))
    return config


def _prepare(args: argparse.Namespace, stream: TextIO) -> Variant | None:
    variant = _variant(args, stream)
    if variant is None:
        return None
    if not _output_matches_variant(args.output, variant.name):
        stream.write(_output_mismatch(args.output, variant.name) + "\n")
        return None
    return variant


def _variant(args: argparse.Namespace, stream: TextIO) -> Variant | None:
    try:
        return resolve_variant(args.variant)
    except VariantError as error:
        stream.write(f"{error}\n")
        return None


def _output_matches_variant(output: Path, variant: str) -> bool:
    parts = output.resolve().parts
    if RESULTS_DIRECTORY not in parts:
        return True
    last = max(position for position, part in enumerate(parts) if part == RESULTS_DIRECTORY)
    tail = parts[last + 1 :]
    if variant == "baseline":
        return not tail
    return tail == (variant,)


def _output_mismatch(output: Path, variant: str) -> str:
    expected = (
        RESULTS_DIRECTORY if variant == "baseline" else f"{RESULTS_DIRECTORY}/{variant}"
    )
    return (
        f"--output {output} 与 --variant {variant} 不匹配："
        f"落在 {RESULTS_DIRECTORY}/ 下时必须正好是 {expected}，否则会覆盖冻结基准臂"
    )


def _frozen_mode(args: argparse.Namespace) -> frozen.Mode:
    if args.toy_data or args.tiny_model:
        return frozen.RELAXED
    return frozen.STRICT


def _verify_frozen(
    config: TrainingConfig, mode: frozen.Mode, stage: frozen.Stage, stream: TextIO
) -> bool:
    try:
        frozen.verify(config, mode, stage)
    except frozen.FrozenSurfaceError as error:
        stream.write(f"{error}\n")
        return False
    return True


def _verify_output(args: argparse.Namespace, mode: frozen.Mode, stream: TextIO) -> bool:
    output = args.output.resolve()
    root = repo_root()
    if mode == frozen.RELAXED:
        if root is None:
            return True
        if not output.is_relative_to(root.resolve() / RESULTS_DIRECTORY):
            return True
        stream.write(
            f"--output {args.output} 落在仓库的 {RESULTS_DIRECTORY}/ 下，但本次走 RELAXED 通道"
            "（--toy-data / --tiny-model 跳过冻结值与数据摘要）：放松冻结面的跑不得冒充正式曲线落库，"
            "会覆盖冻结基准臂，请换一个临时 --output"
        )
        return False
    if root is None:
        stream.write(
            "取不到仓库根目录（git rev-parse 失败）："
            f"strict 模式要求 --output 落在仓库的 {RESULTS_DIRECTORY}/ 下"
        )
        return False
    if not output.is_relative_to(root.resolve()):
        stream.write(
            f"--output {args.output} 不在仓库根目录 {root} 之下："
            f"请写到仓库的 {RESULTS_DIRECTORY}/ 下"
        )
        return False
    return True


def _verify_probe(config: TrainingConfig, variant: Variant, stream: TextIO) -> bool:
    try:
        model = variant.build(config.model)
        frozen.assert_independent_forward(model, frozen.probe_sample(config.model))
    except frozen.FrozenSurfaceError as error:
        stream.write(f"行为探针失败，拒绝启动：{error}\n")
        return False
    return True


def _refuse_missing_data(args: argparse.Namespace, stream: TextIO) -> bool:
    missing = frozen.missing_dataset_files(args.data_root)
    if not missing:
        return True
    names = "、".join(path.name for path in missing[:4])
    stream.write(
        f"原始数据缺 {len(missing)} / {frozen.DATASET_FILES} 个文件"
        f"（{names}{' 等' if len(missing) > 4 else ''}）\n"
    )
    stream.write(MISSING_DATA_GUIDANCE + "\n")
    return False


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
    if stream is None:
        cast(io.TextIOWrapper, sys.stdout).reconfigure(encoding="utf-8", line_buffering=True)
        stream = sys.stdout
    try:
        args = build_parser().parse_args(argv)
    except UsageError as error:
        stream.write(f"{error}\n")
        return 1
    return args.run(args, stream)
