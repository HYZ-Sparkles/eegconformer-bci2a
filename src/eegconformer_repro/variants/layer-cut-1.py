from eegconformer_repro.model import build_model

NAME = "layer-cut-1"
STATUS = "active"
CLAIM = "lighter"
CONFIGS = {"default": {"num_layers": 1}}
LEDGER = {
    "parameters": 690_972,
    "flops": 47_342_880,
    "memory_bytes": 16_037_376,
    "seconds": 430.0,
}


def build(config):
    return build_model(config)
