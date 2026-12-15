import csv
import json
import random
import signal
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import FrameType
from typing import Any, Literal, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from eegconformer_repro.augment import METHOD, segment_and_recombine, trials_per_class
from eegconformer_repro.config import ModelConfig, TrainingConfig
from eegconformer_repro.data import Split, Windows
from eegconformer_repro.environment import current_environment
from eegconformer_repro.frozen import assert_independent_forward, fingerprint, probe_sample
from eegconformer_repro.metrics import confusion_matrix, summarize
from eegconformer_repro.spec import SPEC_VERSION, spec_commit
from eegconformer_repro.variants import Variant, resolve_variant
from eegconformer_repro.model import (
    FLOP_COUNTER_METHOD,
    PAPER_HEAD_FIRST_LAYER_PARAMETERS,
    PAPER_PARAMETER_TOLERANCE,
    PAPER_PARAMETER_TOTAL,
    build_model,
    count_flops_per_window,
    parameter_breakdown,
    parameter_notes,
)

CURVE_COLUMNS = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "test_loss",
    "test_accuracy",
    "epoch_seconds",
)
CURVE_FILE = "curve.csv"
METRICS_FILE = "metrics.json"
CHECKPOINT_FILE = "checkpoint.pt"
CHECKPOINT_TEMPORARY_FILE = "checkpoint.partial.pt"
CHECKPOINT_FORMAT = 2
MEMORY_METHOD = "torch.cuda.max_memory_allocated"
DEFAULT_ANCHOR_INTERVAL = 50
ANCHOR_SOURCE = (
    "冻结基准模型（ModelConfig 与 TrainingConfig 的默认值）在变体进程内原样跑一轮："
    "独立模型、独立优化器、独立 RNG"
)
TINY_MODEL_OVERRIDES = {"n_filters_time": 4, "num_layers": 1, "num_heads": 2}
UNCHECKED_CONFIG_FIELDS = {"epochs", "checkpoint_interval", "device"}

COMPLETED: Literal["completed"] = "completed"
RESUMABLE: Literal["resumable"] = "resumable"
FRESH: Literal["fresh"] = "fresh"
INTERRUPTED: Literal["interrupted"] = "interrupted"

TrainingStatus = Literal["completed", "resumable", "fresh"]
RunStatus = Literal["completed", "interrupted"]
ShouldStop = Callable[[int], bool]
STOP_SIGNALS = tuple(
    signum
    for signum in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGBREAK", None))
    if signum is not None
)


@dataclass(frozen=True)
class TrainingReport:
    output_dir: Path
    status: RunStatus
    epochs: int
    checkpoint_epoch: int | None
    best_epoch: int
    best_test_accuracy: float
    best_kappa: float


@dataclass
class _Progress:
    epoch: int = 0
    rows: list[dict[str, float]] = field(default_factory=list)
    confusions: list[list[list[int]]] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    anchors: list[dict[str, float]] = field(default_factory=list)


@dataclass
class _Randomness:
    batch_order: torch.Generator
    augmentation: np.random.RandomState


@dataclass
class _Running:
    model: nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler | None
    progress: _Progress
    randomness: _Randomness
    device: torch.device
    variant: Variant


@dataclass
class _Anchor:
    config: TrainingConfig
    model: nn.Module
    optimizer: torch.optim.Optimizer
    batch_order: torch.Generator
    augmentation: np.random.RandomState
    device: torch.device


@dataclass(frozen=True)
class _AnchorReport:
    interval: int
    records: tuple[dict[str, float], ...]
    total_seconds: float
    gpu_bytes: int | None
    peak_bytes: int | None
    config: dict


def tiny_model_config(model: ModelConfig) -> ModelConfig:
    return replace(model, **TINY_MODEL_OVERRIDES)


def anchor_interval_error(anchor_interval: int) -> str:
    return f"锚点间隔不能为负，当前是 {anchor_interval}；0 表示关闭锚点"


def anchor_training_config(config: TrainingConfig) -> TrainingConfig:
    baseline = TrainingConfig(subject=config.subject, seed=config.seed, device=config.device)
    model = replace(
        ModelConfig(),
        n_chans=config.model.n_chans,
        n_times=config.model.n_times,
        n_outputs=config.model.n_outputs,
    )
    return replace(baseline, model=model)


def _start_anchor(config: TrainingConfig, device: torch.device) -> _Anchor:
    anchor_config = anchor_training_config(config)
    _seed_everything(anchor_config.seed)
    model = build_model(anchor_config.model).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=anchor_config.learning_rate,
        betas=anchor_config.betas,
        weight_decay=anchor_config.weight_decay,
    )
    return _Anchor(
        config=anchor_config,
        model=model,
        optimizer=optimizer,
        batch_order=torch.Generator().manual_seed(anchor_config.seed),
        augmentation=np.random.RandomState(anchor_config.seed),
        device=device,
    )


def _run_anchor_epoch(
    epoch: int,
    config: TrainingConfig,
    windows: Windows,
    device: torch.device,
    anchor: _Anchor | None,
) -> tuple[_Anchor, dict[str, float]]:
    saved = _global_randomness(device)
    started_anchor = _start_anchor(config, device) if anchor is None else anchor
    try:
        _synchronize(device)
        started = time.perf_counter()
        _train_epoch(
            started_anchor.model,
            started_anchor.optimizer,
            windows.train,
            started_anchor.config,
            device,
            started_anchor.batch_order,
            started_anchor.augmentation,
            None,
        )
        _evaluate(started_anchor.model, windows.test, started_anchor.config, device)
        _synchronize(device)
        seconds = time.perf_counter() - started
    finally:
        _restore_global_randomness(saved, device)
    return started_anchor, {"epoch": epoch, "seconds": seconds}


def _anchor_report(
    config: TrainingConfig,
    records: list[dict[str, float]],
    anchor: _Anchor | None,
    interval: int,
    peak_bytes: int | None,
) -> _AnchorReport:
    return _AnchorReport(
        interval=interval,
        records=tuple(dict(record) for record in records),
        total_seconds=sum(float(record["seconds"]) for record in records),
        gpu_bytes=_anchor_gpu_bytes(anchor),
        peak_bytes=peak_bytes,
        config=_anchor_config_document(config, interval),
    )


def _anchor_config_document(config: TrainingConfig, interval: int) -> dict:
    anchor_config = anchor_training_config(config)
    return {
        "interval": interval,
        "model": asdict(anchor_config.model),
        "seed": anchor_config.seed,
        "batch_size": anchor_config.batch_size,
        "learning_rate": anchor_config.learning_rate,
        "betas": list(anchor_config.betas),
        "weight_decay": anchor_config.weight_decay,
        "optimizer": "adam",
        "source": ANCHOR_SOURCE,
    }


def _anchor_gpu_bytes(anchor: _Anchor | None) -> int | None:
    if anchor is None or anchor.device.type != "cuda":
        return None
    tensors: list[torch.Tensor] = list(anchor.model.parameters())
    tensors += [
        parameter.grad for parameter in anchor.model.parameters() if parameter.grad is not None
    ]
    for state in anchor.optimizer.state.values():
        tensors += [value for value in state.values() if isinstance(value, torch.Tensor)]
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def training_status(output_dir: Path, config: TrainingConfig) -> TrainingStatus:
    metrics_path = output_dir / METRICS_FILE
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if (
            metrics.get("subject") == config.subject
            and metrics.get("seed") == config.seed
            and metrics.get("epochs_completed") == config.epochs
        ):
            return COMPLETED
    if (output_dir / CHECKPOINT_FILE).exists():
        return RESUMABLE
    return FRESH


class StopSignal:
    def __init__(self) -> None:
        self._requested = False
        self._previous: dict[int, Any] = {}

    def requested(self) -> bool:
        return self._requested

    def after_epoch(self, epoch: int) -> bool:
        return self._requested

    def __call__(self, signum: int, frame: FrameType | None) -> None:
        self._requested = True

    def __enter__(self) -> "StopSignal":
        for signum in STOP_SIGNALS:
            self._previous[signum] = signal.signal(signum, self)
        return self

    def __exit__(self, *exc_info: object) -> None:
        for signum, previous in self._previous.items():
            signal.signal(signum, previous)
        self._previous.clear()


def run_training(
    config: TrainingConfig,
    windows: Windows,
    output_dir: Path,
    data: dict | None = None,
    resume: bool = False,
    should_stop: ShouldStop | None = None,
    variant: Variant | None = None,
    dataset_sha256: str | None = None,
    exclusive_timing: bool = False,
    anchor_interval: int = DEFAULT_ANCHOR_INTERVAL,
) -> TrainingReport:
    if anchor_interval < 0:
        raise ValueError(anchor_interval_error(anchor_interval))
    resolved = resolve_variant(config.variant) if variant is None else variant
    if resolved.name != config.variant:
        raise ValueError(
            f"变体对象是 {resolved.name}，但 config.variant 是 {config.variant}；两者必须一致"
        )
    checkpoint_path = output_dir / CHECKPOINT_FILE
    restored = _read_checkpoint(checkpoint_path) if resume else None
    running = _start(config, restored, resolved, anchor_interval)
    assert_independent_forward(running.model, probe_sample(config.model))
    output_dir.mkdir(parents=True, exist_ok=True)
    flops = count_flops_per_window(running.model, config.model)
    breakdown = parameter_breakdown(running.model)

    started = time.perf_counter()
    elapsed_before = running.progress.elapsed_seconds

    def elapsed_now() -> float:
        return elapsed_before + time.perf_counter() - started

    def save_checkpoint() -> None:
        _write_checkpoint(
            checkpoint_path, config, running, elapsed_now(), anchor_interval, variant
        )

    status: RunStatus = COMPLETED
    epoch_in_progress = False
    checkpoint_epoch: int | None = None
    anchor: _Anchor | None = None
    variant_peak: int | None = None
    anchor_peak: int | None = None
    with (output_dir / CURVE_FILE).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CURVE_COLUMNS)
        writer.writeheader()
        for row in running.progress.rows:
            writer.writerow(row)
        stream.flush()
        try:
            for epoch in range(running.progress.epoch + 1, config.epochs + 1):
                epoch_in_progress = True
                _reset_peak_memory(running.device)
                row, confusion = _run_epoch(epoch, config, windows, running)
                variant_peak = _highest_peak(variant_peak, _peak_memory(running.device))
                epoch_in_progress = False
                writer.writerow(row)
                stream.flush()
                running.progress.rows.append(row)
                running.progress.confusions.append(confusion)
                running.progress.epoch = epoch
                if running.scheduler is not None:
                    running.scheduler.step()
                if anchor_interval > 0 and epoch % anchor_interval == 0:
                    _reset_peak_memory(running.device)
                    anchor, record = _run_anchor_epoch(
                        epoch, config, windows, running.device, anchor
                    )
                    anchor_peak = _highest_peak(anchor_peak, _peak_memory(running.device))
                    running.progress.anchors.append(record)
                if epoch % config.checkpoint_interval == 0:
                    save_checkpoint()
                    checkpoint_epoch = epoch
                if epoch < config.epochs and should_stop is not None and should_stop(epoch):
                    status = INTERRUPTED
                    break
        except KeyboardInterrupt:
            status = INTERRUPTED

    if status == INTERRUPTED:
        if epoch_in_progress:
            checkpoint_epoch = None
        else:
            save_checkpoint()
            checkpoint_epoch = running.progress.epoch
    else:
        checkpoint_path.unlink(missing_ok=True)

    total_seconds = elapsed_now()
    anchor_report = _anchor_report(
        config, running.progress.anchors, anchor, anchor_interval, anchor_peak
    )
    summary = _summary(config, running.progress.rows, running.progress.confusions)
    if status == COMPLETED:
        metrics = _metrics(
            config=config,
            rows=running.progress.rows,
            summary=summary,
            total_seconds=total_seconds,
            breakdown=breakdown,
            flops=flops,
            device=running.device,
            data=data,
            variant=running.variant,
            dataset_sha256=dataset_sha256,
            exclusive_timing=exclusive_timing,
            variant_peak=variant_peak,
            anchor=anchor_report,
        )
        (output_dir / METRICS_FILE).write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return TrainingReport(
        output_dir=output_dir,
        status=status,
        epochs=len(running.progress.rows),
        checkpoint_epoch=checkpoint_epoch,
        best_epoch=int(summary["best"]["epoch"]),
        best_test_accuracy=float(summary["best"]["test_accuracy"]),
        best_kappa=float(summary["best"]["kappa"]),
    )


def _start(
    config: TrainingConfig, restored: dict | None, variant: Variant, anchor_interval: int
) -> _Running:
    _configure_determinism()
    device = torch.device(config.resolved_device())
    if restored is None:
        _seed_everything(config.seed)
    else:
        _verify_checkpoint(config, restored, variant)
        _verify_anchor_interval(restored, anchor_interval)
    model = variant.build(config.model).to(device)
    optimizer = _optimizer(config, model, variant)
    scheduler = _scheduler(config, optimizer, variant)
    if restored is None:
        return _Running(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            progress=_Progress(),
            randomness=_Randomness(
                batch_order=torch.Generator().manual_seed(config.seed),
                augmentation=np.random.RandomState(config.seed),
            ),
            device=device,
            variant=variant,
        )

    model.load_state_dict(restored["model"])
    optimizer.load_state_dict(restored["optimizer"])
    saved_scheduler = restored.get("scheduler")
    if (scheduler is None) != (saved_scheduler is None):
        raise ValueError(
            "检查点里的调度器状态与本次运行的 scheduler 钩子不一致："
            "续跑会换一条学习率轨迹，请换一个 --output 或删掉检查点"
        )
    if scheduler is not None and saved_scheduler is not None:
        scheduler.load_state_dict(saved_scheduler)
    progress = _Progress(
        epoch=int(restored["epoch"]),
        rows=[dict(row) for row in restored["curve"]],
        confusions=[list(map(list, confusion)) for confusion in restored["confusions"]],
        elapsed_seconds=float(restored["elapsed_seconds"]),
        anchors=[dict(record) for record in restored.get("anchors", [])],
    )
    if progress.epoch > config.epochs:
        raise ValueError(
            f"检查点已在第 {progress.epoch} 轮，超过本次请求的 {config.epochs} 轮；"
            "请把 --epochs 调到不低于检查点轮次"
        )
    return _Running(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        progress=progress,
        randomness=_restore_randomness(restored["random"], device),
        device=device,
        variant=variant,
    )


def _optimizer(
    config: TrainingConfig, model: nn.Module, variant: Variant
) -> torch.optim.Optimizer:
    hook = variant.hook("optimizer")
    if hook is not None:
        return hook(list(model.named_parameters()), config)
    return torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        betas=config.betas,
        weight_decay=config.weight_decay,
    )


def _scheduler(
    config: TrainingConfig, optimizer: torch.optim.Optimizer, variant: Variant
) -> torch.optim.lr_scheduler.LRScheduler | None:
    hook = variant.hook("scheduler")
    if hook is None:
        return None
    return hook(optimizer, config)


def _run_epoch(
    epoch: int,
    config: TrainingConfig,
    windows: Windows,
    running: _Running,
) -> tuple[dict[str, float], list[list[int]]]:
    epoch_started = time.perf_counter()
    train_loss, train_accuracy = _train_epoch(
        running.model,
        running.optimizer,
        windows.train,
        config,
        running.device,
        running.randomness.batch_order,
        running.randomness.augmentation,
        running.variant,
    )
    test_loss, test_accuracy, confusion = _evaluate(
        running.model, windows.test, config, running.device
    )
    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "epoch_seconds": time.perf_counter() - epoch_started,
    }
    return row, confusion


def _train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    split: Split,
    config: TrainingConfig,
    device: torch.device,
    generator: torch.Generator,
    augment_rng: np.random.RandomState,
    variant: Variant | None,
) -> tuple[float, float]:
    model.train()
    order = torch.randperm(len(split.y), generator=generator)
    total_loss = 0.0
    total_correct = 0
    total_trials = 0
    for batch in order.split(config.batch_size):
        augmented = _augment(split, len(batch), config, augment_rng, variant)
        x = torch.cat((split.x[batch], augmented.x)).to(device)
        y = torch.cat((split.y[batch], augmented.y)).to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = _loss(logits, y, config, variant)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        total_correct += int((logits.argmax(dim=1) == y).sum())
        total_trials += len(y)
    return total_loss / total_trials, total_correct / total_trials


def _augment(
    split: Split,
    n_augmented: int,
    config: TrainingConfig,
    rng: np.random.RandomState,
    variant: Variant | None,
) -> Split:
    hook = None if variant is None else variant.hook("augment")
    if hook is not None:
        return hook(split, rng, n_augmented, config)
    return segment_and_recombine(
        split,
        n_augmented=n_augmented,
        n_classes=config.model.n_outputs,
        segments=config.sr_segments,
        rng=rng,
    )


def _loss(
    logits: torch.Tensor, target: torch.Tensor, config: TrainingConfig, variant: Variant | None
) -> torch.Tensor:
    hook = None if variant is None else variant.hook("loss")
    if hook is not None:
        return hook(logits, target, config)
    return functional.cross_entropy(logits, target)


def _evaluate(
    model: nn.Module,
    split: Split,
    config: TrainingConfig,
    device: torch.device,
) -> tuple[float, float, list[list[int]]]:
    model.eval()
    total_loss = 0.0
    predictions = []
    labels = []
    with torch.no_grad():
        for batch in torch.arange(len(split.y)).split(config.batch_size):
            x = split.x[batch].to(device)
            y = split.y[batch].to(device)
            logits = model(x)
            total_loss += float(functional.cross_entropy(logits, y)) * len(batch)
            predictions.append(logits.argmax(dim=1))
            labels.append(y)
    predicted = torch.cat(predictions)
    expected = torch.cat(labels)
    accuracy = int((predicted == expected).sum()) / len(split.y)
    confusion = confusion_matrix(expected, predicted, config.model.n_outputs)
    return total_loss / len(split.y), accuracy, confusion


def _summary(
    config: TrainingConfig,
    rows: list[dict[str, float]],
    confusions: list[list[list[int]]],
) -> dict:
    return summarize(
        accuracies=[float(row["test_accuracy"]) for row in rows],
        losses=[float(row["test_loss"]) for row in rows],
        confusions=confusions,
        n_classes=config.model.n_outputs,
    )


def _metrics(
    config: TrainingConfig,
    rows: list[dict[str, float]],
    summary: dict,
    total_seconds: float,
    breakdown: dict,
    flops: int,
    device: torch.device,
    data: dict | None,
    variant: Variant,
    dataset_sha256: str | None,
    exclusive_timing: bool,
    variant_peak: int | None,
    anchor: _AnchorReport,
) -> dict:
    gpu_slots = 1 if exclusive_timing else None
    exclusive_window = True if exclusive_timing else None
    memory = {
        "device": str(device),
        "max_gpu_bytes": _highest_peak(variant_peak, anchor.peak_bytes),
        "method": MEMORY_METHOD,
    }
    if anchor.interval > 0:
        memory["variant_peak_bytes"] = variant_peak
        memory["anchor_peak_bytes"] = anchor.peak_bytes
        memory["anchor_gpu_bytes"] = anchor.gpu_bytes
    timing_section: dict[str, object] = {
        "epoch_seconds": [float(row["epoch_seconds"]) for row in rows],
        "total_seconds": total_seconds - anchor.total_seconds,
        "gpu_slots": gpu_slots,
        "exclusive_window": exclusive_window,
    }
    if anchor.interval > 0:
        timing_section.update(
            {
                "anchor_epochs": [int(record["epoch"]) for record in anchor.records],
                "anchor_seconds": [float(record["seconds"]) for record in anchor.records],
                "anchor_total_seconds": anchor.total_seconds,
                "anchor_config": anchor.config,
            }
        )
    metrics = {
        "subject": config.subject,
        "seed": config.seed,
        "epochs_completed": len(rows),
        "spec_version": SPEC_VERSION,
        "spec_commit": spec_commit(),
        "frozen": fingerprint(config, dataset_sha256),
        "data": data if data is not None else {"source": "unspecified"},
        "config": {
            **asdict(config),
            "hooks": variant.enabled_hooks(config.config_name),
            "ledger": variant.ledger,
            "variant_sha256": variant.digest(),
        },
        "curve": {"file": CURVE_FILE, "columns": list(CURVE_COLUMNS), "rows": len(rows)},
        "augmentation": _augmentation(config, variant),
        **summary,
        "parameters": {
            "total": breakdown["total"],
            "by_module": breakdown["by_module"],
            "head_first_layer": breakdown["head_first_layer"],
            "paper_reference": {
                "total": PAPER_PARAMETER_TOTAL,
                "head_first_layer": PAPER_HEAD_FIRST_LAYER_PARAMETERS,
                "tolerance": PAPER_PARAMETER_TOLERANCE,
            },
            "notes": parameter_notes(breakdown["total"]),
        },
        "flops": {
            "per_window": flops,
            "device": str(device),
            "scope": "单个时间窗、batch 1、eval 模式、仅前向，不计反向",
            "method": FLOP_COUNTER_METHOD,
        },
        "timing": timing_section,
        "memory": memory,
        "environment": asdict(current_environment()),
    }
    return metrics


def _augmentation(config: TrainingConfig, variant: Variant) -> dict:
    if variant.hook("augment") is not None:
        return {
            "method": f"variant:{variant.name}",
            "source": "变体的 augment 钩子",
            "segments": None,
            "segment_samples": None,
            "trials_per_step": None,
        }
    per_class = trials_per_class(config.batch_size, config.model.n_outputs)
    return {
        "method": METHOD,
        "source": "训练集（已标准化），每个 step 重新生成",
        "segments": config.sr_segments,
        "segment_samples": config.model.n_times // config.sr_segments,
        "trials_per_step": per_class * config.model.n_outputs,
    }


def _read_checkpoint(path: Path) -> dict | None:
    if not path.exists():
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(
            f"检查点格式 {checkpoint.get('format')} 与当前的 {CHECKPOINT_FORMAT} 不一致；"
            f"删掉 {path} 后从头训练"
        )
    return checkpoint


def _write_checkpoint(
    path: Path,
    config: TrainingConfig,
    running: _Running,
    elapsed_seconds: float,
    anchor_interval: int,
    variant: Variant | None = None,
) -> None:
    payload = {
        "format": CHECKPOINT_FORMAT,
        "subject": config.subject,
        "seed": config.seed,
        "epoch": running.progress.epoch,
        "epochs": config.epochs,
        "config": asdict(config),
        "variant_sha256": None if variant is None else variant.digest(),
        "model": running.model.state_dict(),
        "optimizer": running.optimizer.state_dict(),
        "curve": running.progress.rows,
        "confusions": running.progress.confusions,
        "anchors": running.progress.anchors,
        "anchor_config": _anchor_config_document(config, anchor_interval),
        "elapsed_seconds": elapsed_seconds,
        "random": _capture_randomness(running.randomness, running.device),
        "scheduler": None if running.scheduler is None else running.scheduler.state_dict(),
    }
    temporary = path.with_name(CHECKPOINT_TEMPORARY_FILE)
    torch.save(payload, temporary)
    temporary.replace(path)


def _verify_checkpoint(
    config: TrainingConfig, restored: dict, variant: Variant | None = None
) -> None:

    if restored.get("subject") != config.subject or restored.get("seed") != config.seed:
        raise ValueError(
            f"检查点属于 {restored.get('subject')} seed {restored.get('seed')}，"
            f"与本次请求的 {config.subject} seed {config.seed} 不一致"
        )
    saved = restored.get("config")
    if not isinstance(saved, dict):
        return
    current = asdict(config)
    differing = sorted(
        key
        for key in set(current) | set(saved)
        if key not in UNCHECKED_CONFIG_FIELDS and current.get(key) != saved.get(key)
    )
    if differing:
        raise ValueError(
            f"检查点的训练配置与本次请求不一致：{', '.join(differing)}；"
            "换配置续跑得不到与不间断训练一致的结果，请换一个 --output 或删掉检查点"
        )
    saved_variant = restored.get("variant_sha256")
    if saved_variant and variant is not None and saved_variant != variant.digest():
        raise ValueError(
            f"检查点是用另一版变体代码写的（{saved_variant[:12]} ≠ {variant.digest()[:12]}）："
            "换代码续跑得不到与不间断训练一致的结果，请换一个 --output 或删掉检查点"
        )


def _verify_anchor_interval(restored: dict, anchor_interval: int) -> None:
    saved = restored.get("anchor_config")
    if not isinstance(saved, dict):
        return
    saved_interval = saved.get("interval")
    if saved_interval is None or saved_interval == anchor_interval:
        return
    raise ValueError(
        f"检查点按 --anchor-interval {saved_interval} 记录锚点，本次请求的是 {anchor_interval}；"
        f"换间隔续跑会把两条计时轨迹混在一起，请改回 --anchor-interval {saved_interval}"
        "或删掉检查点"
    )


def _capture_randomness(randomness: _Randomness, device: torch.device) -> dict:
    return {
        **_global_randomness(device),
        "batch_order": randomness.batch_order.get_state(),
        "augmentation": _encode_numpy_state(randomness.augmentation.get_state()),
    }


def _restore_randomness(state: dict, device: torch.device) -> _Randomness:
    _restore_global_randomness(state, device)
    batch_order = torch.Generator()
    batch_order.set_state(state["batch_order"])
    augmentation = np.random.RandomState()
    augmentation.set_state(_decode_numpy_state(state["augmentation"]))
    return _Randomness(batch_order=batch_order, augmentation=augmentation)


def _global_randomness(device: torch.device) -> dict:
    return {
        "python": random.getstate(),
        "numpy": _encode_numpy_state(np.random.get_state()),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
    }


def _restore_global_randomness(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(_decode_numpy_state(state["numpy"]))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def _encode_numpy_state(state: object) -> tuple[str, list[int], int, int, float]:
    name, keys, position, has_gauss, cached = cast(
        tuple[str, np.ndarray, int, int, float], state
    )
    return (name, [int(key) for key in keys], int(position), int(has_gauss), float(cached))


def _decode_numpy_state(state: object) -> tuple[str, np.ndarray, int, int, float]:
    name, keys, position, has_gauss, cached = cast(
        tuple[str, list[int], int, int, float], state
    )
    return (name, np.array(keys, dtype=np.uint32), position, has_gauss, cached)


def _reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _highest_peak(current: int | None, sample: int | None) -> int | None:
    if sample is None:
        return current
    if current is None:
        return sample
    return max(current, sample)


def _peak_memory(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    return int(torch.cuda.max_memory_allocated(device))


def _configure_determinism() -> None:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    _configure_determinism()
