import torch
from braindecode.models import EEGConformer
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from eegconformer_repro.config import ModelConfig

PAPER_PARAMETER_TOTAL = 789_572
PAPER_HEAD_FIRST_LAYER_PARAMETERS = 624_896
PAPER_PARAMETER_TOLERANCE = 0.01
HEAD_FIRST_LAYER = "fc.fc.0"
FLOP_COUNTER_METHOD = "torch.utils.flop_counter.FlopCounterMode"


def build_model(config: ModelConfig) -> EEGConformer:
    return EEGConformer(
        n_chans=config.n_chans,
        n_times=config.n_times,
        n_outputs=config.n_outputs,
        n_filters_time=config.n_filters_time,
        filter_time_length=config.filter_time_length,
        pool_time_length=config.pool_time_length,
        pool_time_stride=config.pool_time_stride,
        drop_prob=config.drop_prob,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        att_drop_prob=config.att_drop_prob,
    )


def parameter_breakdown(model: nn.Module) -> dict:
    return {
        "total": _count(model),
        "by_module": {name: _count(module) for name, module in model.named_children()},
        "head_first_layer": _optional_count(model, HEAD_FIRST_LAYER),
    }


def parameter_notes(total: int) -> list[str]:
    deviation = abs(total - PAPER_PARAMETER_TOTAL) / PAPER_PARAMETER_TOTAL
    if deviation <= PAPER_PARAMETER_TOLERANCE:
        return []
    return [
        f"参数量 {total} 与论文配置手算值 {PAPER_PARAMETER_TOTAL} 相差 {deviation:.1%}，"
        "超过 1% 容差：本次运行使用了非论文的模型配置"
    ]


def count_flops_per_window(model: nn.Module, config: ModelConfig) -> int:
    counter = FlopCounterMode(display=False)
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    window = torch.zeros(1, config.n_chans, config.n_times, device=device)
    with counter, torch.no_grad():
        model(window)
    model.train(was_training)
    return int(counter.get_total_flops())


def _count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def _optional_count(model: nn.Module, path: str) -> int | None:
    module = dict(model.named_modules()).get(path)
    return None if module is None else _count(module)
