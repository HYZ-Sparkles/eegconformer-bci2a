import inspect
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor, nn

from eegconformer_repro import bciciv2a
from eegconformer_repro.config import ModelConfig, TrainingConfig

STRICT: Literal["strict"] = "strict"
RELAXED: Literal["relaxed"] = "relaxed"
Mode = Literal["strict", "relaxed"]
Stage = Literal["pilot", "semi", "full"]

FROZEN_MODEL_FIELDS = frozenset({"n_chans", "n_times", "n_outputs"})
MUTABLE_MODEL_FIELDS = frozenset(
    {
        "n_filters_time",
        "filter_time_length",
        "pool_time_length",
        "pool_time_stride",
        "drop_prob",
        "num_layers",
        "num_heads",
        "att_drop_prob",
    }
)
FROZEN_TRAINING_FIELDS = frozenset({"subject", "seed", "epochs", "device", "checkpoint_interval"})
MUTABLE_TRAINING_FIELDS = frozenset(
    {
        "variant",
        "config_name",
        "batch_size",
        "learning_rate",
        "betas",
        "weight_decay",
        "sr_segments",
        "model",
    }
)
VARIANT_RESERVED_FIELDS = (
    FROZEN_MODEL_FIELDS
    | FROZEN_TRAINING_FIELDS
    | frozenset({"variant", "config_name", "model"})
)

WINDOW_OFFSET_SAMPLES = 500
WINDOW_SAMPLES = 1000
CHANNELS = 22
SAMPLING_HZ = 250.0
PASSBAND_HZ = (4.0, 40.0)
FILTER_TYPE = "cheby2"
FILTER_ORDER = 6
FILTER_STOPBAND_DB = 60
FILTER_PHASE = "zero"
STANDARDIZATION_SOURCE = "会话 1 全部试次、全部通道、全部采样点"
TRIALS = 288
TRIALS_PER_CLASS = 72
CLASSES = 4
SESSIONS = {"train": "会话 1", "test": "会话 2"}
LABEL_SOURCE = "true_labels"
SUBJECTS = tuple(f"S{index:02d}" for index in range(1, 10))
SEEDS = (0, 1, 2)
PILOT_SUBJECTS = ("S03", "S08", "S05")
STAGE_SUBJECTS: dict[Stage, tuple[str, ...]] = {
    "pilot": PILOT_SUBJECTS,
    "semi": SUBJECTS,
    "full": SUBJECTS,
}
STAGE_SEEDS: dict[Stage, tuple[int, ...]] = {"pilot": (0,), "semi": (0,), "full": SEEDS}
EPOCHS = 2000
DEVICE = "cuda"
CHECKPOINT_INTERVAL = 50
DATASET_FILES = 36
DATASET_SHA256 = "dcaca4e42269da0368b8b52d812c298206f0c76b5050fc48970f69d4dabb901b"
PROBE_TRIALS = 4
PROBE_TOLERANCE = 1e-5
BANDPASS_SOURCE_SHA256 = "106a9d3a41124190ddc05b8f38e0cbcc963a946b64007b6bbc2ca73384e366bc"
STANDARDIZATION_SOURCE_SHA256 = "d5865bb201f8223d39bdda63dc88bbc5e0fad7a1eae0e77e751392048630df24"


@dataclass(frozen=True)
class Violation:
    field: str
    expected: Any
    actual: Any

    def message(self) -> str:
        return f"冻结面 {self.field} 不符：期望 {self.expected!r}，实际 {self.actual!r}"


class FrozenSurfaceError(ValueError):
    def __init__(self, violations: list[Violation] | tuple[Violation, ...]) -> None:
        self.violations = tuple(violations)
        super().__init__("\n".join(violation.message() for violation in self.violations))


def bandpass_source_digest() -> str:
    return sha256(inspect.getsource(bciciv2a.bandpass).encode()).hexdigest()


def standardization_source_digest() -> str:
    source = inspect.getsource(bciciv2a.standardization) + inspect.getsource(bciciv2a.standardize)
    return sha256(source.encode()).hexdigest()


def constant_values() -> dict[str, Any]:
    return {
        "class.count": CLASSES,
        "filter.order": FILTER_ORDER,
        "filter.passband_hz": list(PASSBAND_HZ),
        "filter.phase": FILTER_PHASE,
        "filter.stopband_db": FILTER_STOPBAND_DB,
        "filter.type": FILTER_TYPE,
        "preprocess.bandpass_source": BANDPASS_SOURCE_SHA256,
        "preprocess.standardization": STANDARDIZATION_SOURCE,
        "preprocess.standardization_source": STANDARDIZATION_SOURCE_SHA256,
        "protocol.labels": LABEL_SOURCE,
        "protocol.sessions": dict(SESSIONS),
        "protocol.trials": TRIALS,
        "protocol.trials_per_class": TRIALS_PER_CLASS,
        "protocol.validation_set": False,
        "sample.hz": SAMPLING_HZ,
        "seed.allowed": list(SEEDS),
        "subject.allowed": list(SUBJECTS),
        "window.channels": CHANNELS,
        "window.offset_samples": WINDOW_OFFSET_SAMPLES,
        "window.samples": WINDOW_SAMPLES,
    }


def anchored_constant_values() -> dict[str, Any]:
    return {
        "class.count": len(bciciv2a.CUE_CLASSES),
        "filter.order": bciciv2a.FILTER_ORDER,
        "filter.passband_hz": list(bciciv2a.PASSBAND_HZ),
        "filter.stopband_db": bciciv2a.FILTER_STOPBAND_DB,
        "preprocess.bandpass_source": bandpass_source_digest(),
        "preprocess.standardization_source": standardization_source_digest(),
        "protocol.labels": bciciv2a.LABEL_DIR,
        "protocol.sessions": dict(bciciv2a.SESSION_LABELS),
        "protocol.trials": bciciv2a.N_TRIALS,
        "protocol.trials_per_class": bciciv2a.TRIALS_PER_CLASS,
        "sample.hz": bciciv2a.SFREQ,
        "subject.allowed": list(bciciv2a.SUBJECTS),
        "window.channels": bciciv2a.N_EEG_CHANNELS,
        "window.offset_samples": bciciv2a.WINDOW_OFFSET_SAMPLES,
        "window.samples": bciciv2a.WINDOW_SAMPLES,
    }


def config_values(config: TrainingConfig) -> dict[str, Any]:
    return {
        "config.checkpoint_interval": config.checkpoint_interval,
        "config.device": config.resolved_device(),
        "config.epochs": config.epochs,
        "model.n_chans": config.model.n_chans,
        "model.n_outputs": config.model.n_outputs,
        "model.n_times": config.model.n_times,
    }


def config_violations(config: TrainingConfig, stage: Stage) -> list[Violation]:
    expected = {
        "config.checkpoint_interval": CHECKPOINT_INTERVAL,
        "config.device": DEVICE,
        "config.epochs": EPOCHS,
        "model.n_chans": CHANNELS,
        "model.n_outputs": CLASSES,
        "model.n_times": WINDOW_SAMPLES,
    }
    violations = _differences(expected, config_values(config))
    subjects = STAGE_SUBJECTS[stage]
    seeds = STAGE_SEEDS[stage]
    if config.subject not in subjects:
        violations.append(Violation("config.subject", list(subjects), config.subject))
    if config.seed not in seeds:
        violations.append(Violation("config.seed", list(seeds), config.seed))
    return violations


def constant_violations() -> list[Violation]:
    anchored = anchored_constant_values()
    surface = constant_values()
    return _differences({field: surface[field] for field in anchored}, anchored)


def derived_violations(model: ModelConfig) -> list[Violation]:
    violations = []
    if model.n_filters_time % model.num_heads != 0:
        violations.append(
            Violation(
                "model.num_heads",
                f"整除 model.n_filters_time={model.n_filters_time}",
                model.num_heads,
            )
        )
    if model.pool_time_stride > model.pool_time_length:
        violations.append(
            Violation(
                "model.pool_time_stride",
                f"不超过 model.pool_time_length={model.pool_time_length}",
                model.pool_time_stride,
            )
        )
    return violations


def verify(config: TrainingConfig, mode: Mode = STRICT, stage: Stage = "full") -> None:
    violations = derived_violations(config.model)
    if mode == STRICT:
        violations = constant_violations() + config_violations(config, stage) + violations
    if violations:
        raise FrozenSurfaceError(violations)


def fingerprint(config: TrainingConfig, dataset_sha256: str | None) -> dict:
    values = constant_values() | config_values(config)
    values["preprocess.bandpass_source"] = bandpass_source_digest()
    values["preprocess.standardization_source"] = standardization_source_digest()
    values["data.files"] = DATASET_FILES
    values["data.sha256"] = dataset_sha256
    keys = sorted(values)
    payload = json.dumps(
        {key: values[key] for key in keys}, ensure_ascii=False, sort_keys=True, default=str
    )
    return {"sha256": sha256(payload.encode()).hexdigest(), "keys": keys, "values": values}


def dataset_paths(root: Path) -> list[Path]:
    base = Path(root)
    return [
        path
        for subject in bciciv2a.SUBJECTS
        for files in bciciv2a.session_files(base, subject).values()
        for path in (files.gdf, files.labels)
    ]


def missing_dataset_files(root: Path) -> list[Path]:
    return [path for path in dataset_paths(root) if not path.exists()]


def dataset_digest(root: Path) -> str:
    base = Path(root)
    paths = dataset_paths(base)
    if len(paths) != DATASET_FILES:
        raise FrozenSurfaceError([Violation("data.files", DATASET_FILES, len(paths))])
    digest = sha256()
    for path in paths:
        if not path.exists():
            continue
        digest.update(path.relative_to(base).as_posix().encode() + b"\0")
        digest.update(_file_digest(path).encode() + b"\n")
    return digest.hexdigest()


def verified_dataset_digest(root: Path) -> str:
    digest = dataset_digest(root)
    if digest != DATASET_SHA256:
        raise FrozenSurfaceError([Violation("data.sha256", DATASET_SHA256, digest)])
    return digest


def probe_sample(model: ModelConfig, trials: int = PROBE_TRIALS) -> Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(trials, model.n_chans, model.n_times, generator=generator)


def assert_independent_forward(model: nn.Module, sample: Tensor) -> None:
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            batched = model(sample.to(device))
            single = torch.cat(
                [model(sample[index : index + 1].to(device)) for index in range(len(sample))]
            )
    finally:
        model.train(was_training)
    if batched.shape != single.shape or not torch.allclose(
        batched, single, rtol=0.0, atol=PROBE_TOLERANCE
    ):
        difference = (
            f"最大差 {float((batched - single).abs().max()):.3g}"
            if batched.shape == single.shape
            else f"形状 {tuple(batched.shape)} 与 {tuple(single.shape)}"
        )
        raise FrozenSurfaceError(
            [
                Violation(
                    "session-2.statistics",
                    f"单试次前向与整批前向逐行一致（容差 {PROBE_TOLERANCE}）",
                    difference,
                )
            ]
        )


def _differences(expected: dict[str, Any], actual: dict[str, Any]) -> list[Violation]:
    return [
        Violation(field, expected[field], actual[field])
        for field in expected
        if expected[field] != actual[field]
    ]


def _file_digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
