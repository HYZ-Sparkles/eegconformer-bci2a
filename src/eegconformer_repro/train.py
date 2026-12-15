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
from eegconformer_repro.metrics import confusion_matrix, summarize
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
TINY_MODEL_OVERRIDES = {"n_filters_time": 4, "num_layers": 1, "num_heads": 2}
UNCHECKED_CONFIG_FIELDS = {"epochs", "checkpoint_interval", "device"}

COMPLETED: Literal["completed"] = "completed"
RESUMABLE: Literal["resumable"] = "resumable"
FRESH: Literal["fresh"] = "fresh"
INTERRUPTED: Literal["interrupted"] = "interrupted"

TrainingStatus = Literal["completed", "resumable", "fresh"]
RunStatus = Literal["completed", "interrupted"]
ShouldStop = Callable[[int], bool]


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


@dataclass
class _Randomness:
    batch_order: torch.Generator
    augmentation: np.random.RandomState


@dataclass
class _Running:
    model: nn.Module
    optimizer: torch.optim.Optimizer
    progress: _Progress
    randomness: _Randomness
    device: torch.device


def tiny_model_config(model: ModelConfig) -> ModelConfig:
    return replace(model, **TINY_MODEL_OVERRIDES)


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
        for signum in (signal.SIGINT, signal.SIGTERM):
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
) -> TrainingReport:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / CHECKPOINT_FILE
    restored = _read_checkpoint(checkpoint_path) if resume else None
    running = _start(config, restored)
    flops = count_flops_per_window(running.model, config.model)
    breakdown = parameter_breakdown(running.model)
    if running.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(running.device)

    started = time.perf_counter()
    elapsed_before = running.progress.elapsed_seconds

    def elapsed_now() -> float:
        return elapsed_before + time.perf_counter() - started

    def save_checkpoint() -> None:
        _write_checkpoint(checkpoint_path, config, running, elapsed_now())

    status: RunStatus = COMPLETED
    epoch_in_progress = False
    checkpoint_epoch: int | None = None
    with (output_dir / CURVE_FILE).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CURVE_COLUMNS)
        writer.writeheader()
        for row in running.progress.rows:
            writer.writerow(row)
        stream.flush()
        try:
            for epoch in range(running.progress.epoch + 1, config.epochs + 1):
                epoch_in_progress = True
                row, confusion = _run_epoch(epoch, config, windows, running)
                epoch_in_progress = False
                writer.writerow(row)
                stream.flush()
                running.progress.rows.append(row)
                running.progress.confusions.append(confusion)
                running.progress.epoch = epoch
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


def _start(config: TrainingConfig, restored: dict | None) -> _Running:
    _configure_determinism()
    device = torch.device(config.resolved_device())
    if restored is None:
        _seed_everything(config.seed)
        model = build_model(config.model).to(device)
        return _Running(
            model=model,
            optimizer=_optimizer(config, model),
            progress=_Progress(),
            randomness=_Randomness(
                batch_order=torch.Generator().manual_seed(config.seed),
                augmentation=np.random.RandomState(config.seed),
            ),
            device=device,
        )

    _verify_checkpoint(config, restored)
    model = build_model(config.model).to(device)
    model.load_state_dict(restored["model"])
    optimizer = _optimizer(config, model)
    optimizer.load_state_dict(restored["optimizer"])
    progress = _Progress(
        epoch=int(restored["epoch"]),
        rows=[dict(row) for row in restored["curve"]],
        confusions=[list(map(list, confusion)) for confusion in restored["confusions"]],
        elapsed_seconds=float(restored["elapsed_seconds"]),
    )
    if progress.epoch > config.epochs:
        raise ValueError(
            f"检查点已在第 {progress.epoch} 轮，超过本次请求的 {config.epochs} 轮；"
            "请把 --epochs 调到不低于检查点轮次"
        )
    return _Running(
        model=model,
        optimizer=optimizer,
        progress=progress,
        randomness=_restore_randomness(restored["random"], device),
        device=device,
    )


def _optimizer(config: TrainingConfig, model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        betas=config.betas,
        weight_decay=config.weight_decay,
    )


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
) -> tuple[float, float]:
    model.train()
    order = torch.randperm(len(split.y), generator=generator)
    total_loss = 0.0
    total_correct = 0
    total_trials = 0
    for batch in order.split(config.batch_size):
        augmented = segment_and_recombine(
            split,
            n_augmented=len(batch),
            n_classes=config.model.n_outputs,
            segments=config.sr_segments,
            rng=augment_rng,
        )
        x = torch.cat((split.x[batch], augmented.x)).to(device)
        y = torch.cat((split.y[batch], augmented.y)).to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = functional.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        total_correct += int((logits.argmax(dim=1) == y).sum())
        total_trials += len(y)
    return total_loss / total_trials, total_correct / total_trials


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
) -> dict:
    return {
        "subject": config.subject,
        "seed": config.seed,
        "epochs_completed": len(rows),
        "data": data if data is not None else {"source": "unspecified"},
        "config": asdict(config),
        "curve": {"file": CURVE_FILE, "columns": list(CURVE_COLUMNS), "rows": len(rows)},
        "augmentation": _augmentation(config),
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
        "timing": {
            "epoch_seconds": [float(row["epoch_seconds"]) for row in rows],
            "total_seconds": total_seconds,
        },
        "memory": {
            "device": str(device),
            "max_gpu_bytes": _peak_memory(device),
            "method": MEMORY_METHOD,
        },
        "environment": asdict(current_environment()),
    }


def _augmentation(config: TrainingConfig) -> dict:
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
) -> None:
    payload = {
        "format": CHECKPOINT_FORMAT,
        "subject": config.subject,
        "seed": config.seed,
        "epoch": running.progress.epoch,
        "epochs": config.epochs,
        "config": asdict(config),
        "model": running.model.state_dict(),
        "optimizer": running.optimizer.state_dict(),
        "curve": running.progress.rows,
        "confusions": running.progress.confusions,
        "elapsed_seconds": elapsed_seconds,
        "random": _capture_randomness(running.randomness, running.device),
    }
    temporary = path.with_name(CHECKPOINT_TEMPORARY_FILE)
    torch.save(payload, temporary)
    temporary.replace(path)


def _verify_checkpoint(config: TrainingConfig, restored: dict) -> None:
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


def _capture_randomness(randomness: _Randomness, device: torch.device) -> dict:
    return {
        "python": random.getstate(),
        "numpy": _encode_numpy_state(np.random.get_state()),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "batch_order": randomness.batch_order.get_state(),
        "augmentation": _encode_numpy_state(randomness.augmentation.get_state()),
    }


def _restore_randomness(state: dict, device: torch.device) -> _Randomness:
    random.setstate(state["python"])
    np.random.set_state(_decode_numpy_state(state["numpy"]))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    batch_order = torch.Generator()
    batch_order.set_state(state["batch_order"])
    augmentation = np.random.RandomState()
    augmentation.set_state(_decode_numpy_state(state["augmentation"]))
    return _Randomness(batch_order=batch_order, augmentation=augmentation)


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
