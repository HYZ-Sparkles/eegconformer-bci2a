import argparse
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO, cast

import torch
from torch import nn

from eegconformer_repro.config import ModelConfig, TrainingConfig
from eegconformer_repro.model import build_model, count_flops_per_window, parameter_breakdown
from eegconformer_repro.variants import Variant, VariantError, discover, resolve_variant

BASELINE_SLUG = "baseline"
BASELINE_SECONDS = 564.0
BASELINE_PEAK_MIB = 268.0
LEDGER_SUBJECT = "S01"
LEDGER_SEED = 0
CUDA = "cuda"
CPU = "cpu"
SECONDS_SOURCE = "flops_proportional"
WINDOW_SCOPE = (
    "参数与 FLOPs 为单个时间窗、batch 1、eval、仅前向；"
    "显存峰值为单步训练探针（2 × batch_size 合成张量，含前向 + 损失 + 反向 + 优化器单步）"
)


def resolve_device(device: str | None) -> str:
    if device is not None:
        return device
    return CUDA if torch.cuda.is_available() else CPU


def training_peak_bytes(
    model: nn.Module,
    training_config: TrainingConfig,
    device: str,
    variant: Variant | None = None,
) -> int | None:
    if device != CUDA:
        return None
    model_config = training_config.model
    batch_size = 2 * training_config.batch_size
    inputs = torch.zeros(batch_size, model_config.n_chans, model_config.n_times, device=device)
    targets = torch.randint(0, model_config.n_outputs, (batch_size,), dtype=torch.long, device=device)
    was_training = model.training
    model.train()
    optimizer_hook = None if variant is None else variant.hook("optimizer")
    if optimizer_hook is not None:
        optimizer = optimizer_hook(list(model.named_parameters()), training_config)
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=training_config.learning_rate,
            betas=training_config.betas,
            weight_decay=training_config.weight_decay,
        )
    loss_hook = None if variant is None else variant.hook("loss")
    default_loss = nn.CrossEntropyLoss()
    torch.cuda.reset_peak_memory_stats()
    logits = model(inputs)
    loss = (
        loss_hook(logits, targets, training_config)
        if loss_hook is not None
        else default_loss(logits, targets)
    )
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    peak = int(torch.cuda.max_memory_allocated())
    model.train(was_training)
    return peak


def row(
    name: str,
    model: nn.Module,
    config: ModelConfig,
    device: str | None = None,
    training_config: TrainingConfig | None = None,
    variant: Variant | None = None,
) -> dict:
    target = resolve_device(device)
    model = model.to(target)
    breakdown = parameter_breakdown(model)
    resolved_training = (
        TrainingConfig(subject=LEDGER_SUBJECT, seed=LEDGER_SEED, variant=name, model=config)
        if training_config is None
        else training_config
    )
    return {
        "variant": name,
        "device": target,
        "params_total": breakdown["total"],
        "params_by_module": breakdown["by_module"],
        "flops_per_window": count_flops_per_window(model, config),
        "memory_bytes": training_peak_bytes(model, resolved_training, target, variant),
    }


def measure(variant: Variant, config_name: str | None = None, device: str | None = None) -> dict:
    name = variant.resolve_config_name(config_name)
    training_config = variant.apply(
        TrainingConfig(
            subject=LEDGER_SUBJECT,
            seed=LEDGER_SEED,
            variant=variant.name,
            config_name=name,
        )
    )
    model_config = training_config.model
    return row(
        variant.name,
        variant.build(model_config),
        model_config,
        device,
        training_config=training_config,
        variant=variant,
    )


def baseline_row(device: str | None = None) -> dict:
    training_config = TrainingConfig(
        subject=LEDGER_SUBJECT, seed=LEDGER_SEED, variant=BASELINE_SLUG
    )
    model_config = training_config.model
    return row(
        BASELINE_SLUG,
        build_model(model_config),
        model_config,
        device,
        training_config=training_config,
    )


def table(
    names: Sequence[str] | None = None,
    variants_dir: Path | None = None,
    device: str | None = None,
    config_name: str | None = None,
) -> dict:
    available = discover(variants_dir)
    requested = [
        name for name in (sorted(available) if names is None else names) if name != BASELINE_SLUG
    ]
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise VariantError(
            f"未知变体 {', '.join(unknown)}，可选：{', '.join(sorted(available)) or '（无）'}"
        )
    rows = [baseline_row(device)] + [
        measure(resolve_variant(name, variants_dir), config_name=config_name, device=device)
        for name in requested
    ]
    baseline = rows[0]
    for item in rows:
        item["d_params"] = item["params_total"] - baseline["params_total"]
        item["d_params_pct"] = 100.0 * item["d_params"] / baseline["params_total"]
        item["d_flops"] = item["flops_per_window"] - baseline["flops_per_window"]
        item["d_flops_pct"] = 100.0 * item["d_flops"] / baseline["flops_per_window"]
        item["seconds_proportional"] = (
            BASELINE_SECONDS * item["flops_per_window"] / baseline["flops_per_window"]
        )
    return {
        "device": baseline["device"],
        "baseline_seconds": BASELINE_SECONDS,
        "baseline_peak_mib": BASELINE_PEAK_MIB,
        "seconds_source": SECONDS_SOURCE,
        "scope": WINDOW_SCOPE,
        "rows": rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="variant_ledger", description="按变体代码实算复杂度账本四值"
    )
    parser.add_argument(
        "--variant", action="append", default=None, help="变体 slug，可重复；缺省算目录下全部变体"
    )
    parser.add_argument(
        "--variants-dir",
        type=Path,
        default=None,
        help="变体目录，缺省用包内 variants/ 或 EEGCONFORMER_VARIANTS_DIR",
    )
    parser.add_argument("--device", default=None, help="cuda / cpu，缺省自动")
    parser.add_argument("--output", type=Path, default=None, help="同时写入 JSON 文件")
    return parser


def main(argv: Sequence[str] | None = None, stream: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    if stream is None:
        cast(io.TextIOWrapper, sys.stdout).reconfigure(encoding="utf-8", line_buffering=True)
        stream = sys.stdout
    try:
        document = table(args.variant, args.variants_dir, args.device)
    except VariantError as error:
        stream.write(f"{error}\n")
        return 1
    text = json.dumps(document, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    stream.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
