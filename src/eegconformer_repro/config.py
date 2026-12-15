from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelConfig:
    n_chans: int = 22
    n_times: int = 1000
    n_outputs: int = 4
    n_filters_time: int = 40
    filter_time_length: int = 25
    pool_time_length: int = 75
    pool_time_stride: int = 15
    drop_prob: float = 0.5
    num_layers: int = 6
    num_heads: int = 10
    att_drop_prob: float = 0.5


@dataclass(frozen=True)
class TrainingConfig:
    subject: str
    seed: int
    variant: str = "baseline"
    config_name: str = "default"
    epochs: int = 2000
    batch_size: int = 72
    learning_rate: float = 2e-4
    betas: tuple[float, float] = (0.5, 0.999)
    weight_decay: float = 0.0
    sr_segments: int = 8
    checkpoint_interval: int = 50
    device: str = "auto"
    model: ModelConfig = field(default_factory=ModelConfig)

    def __post_init__(self) -> None:
        if self.checkpoint_interval < 1:
            raise ValueError(f"检查点间隔必须至少 1 轮，当前是 {self.checkpoint_interval}")

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        return "cuda" if _cuda_available() else "cpu"


def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()
