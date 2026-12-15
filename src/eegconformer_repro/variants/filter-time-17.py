from eegconformer_repro.model import build_model

NAME = "filter-time-17"
STATUS = "active"
CLAIM = "lighter"
CONFIGS = {"default": {"filter_time_length": 17}}
LEDGER = {
    "parameters": 789_252,
    "flops": 48_528_960,
    "memory_bytes": 15_299_072,
    "seconds": 441.0,
}


def build(config):
    return build_model(config)
