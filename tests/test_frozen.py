import io
import json
from dataclasses import fields, replace
from pathlib import Path

import pytest
import torch
from torch import nn

import eegconformer_repro.frozen as frozen
import eegconformer_repro.variants as variants
from eegconformer_repro import bciciv2a
from eegconformer_repro.cli import main
from eegconformer_repro.config import ModelConfig, TrainingConfig
from eegconformer_repro.data import toy_windows
from eegconformer_repro.model import build_model
from eegconformer_repro.train import run_training, tiny_model_config
from eegconformer_repro.variants import HOOK_NAMES, VariantError, discover, load_variant

FIXTURES = Path(__file__).resolve().parent / "variants"


def strict_config(**overrides) -> TrainingConfig:
    base = TrainingConfig(subject="S01", seed=0, device="cuda")
    return replace(base, **overrides)


def tiny_config(**overrides) -> TrainingConfig:
    base = TrainingConfig(
        subject="S01",
        seed=0,
        epochs=1,
        batch_size=8,
        device="cpu",
        model=tiny_model_config(ModelConfig()),
    )
    return replace(base, **overrides)


def windows(config: TrainingConfig):
    return toy_windows(config.model, config.seed, n_train=24, n_test=24)


def write_dataset(root: Path) -> Path:
    for subject in frozen.SUBJECTS:
        for files in bciciv2a.session_files(root, subject).values():
            for path in (files.gdf, files.labels):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(subject.encode() + path.name.encode())
    return root


def write_variant(directory: Path, stem: str, configs: str) -> Path:
    path = directory / f"{stem}.py"
    path.write_text(
        f'NAME = "{stem}"\n'
        'STATUS = "active"\n'
        f"CONFIGS = {configs}\n"
        "\n\n"
        "def build(config):\n"
        "    return None\n",
        encoding="utf-8",
    )
    return path


def read_metrics(output_dir: Path) -> dict:
    return json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))


class _BatchCentered(nn.Module):
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x - x.mean(dim=0, keepdim=True))


def test_every_model_config_field_is_classified():
    names = {item.name for item in fields(ModelConfig)}

    assert frozen.FROZEN_MODEL_FIELDS | frozen.MUTABLE_MODEL_FIELDS == names
    assert frozen.FROZEN_MODEL_FIELDS.isdisjoint(frozen.MUTABLE_MODEL_FIELDS)


def test_every_training_config_field_is_classified():
    names = {item.name for item in fields(TrainingConfig)}

    assert frozen.FROZEN_TRAINING_FIELDS | frozen.MUTABLE_TRAINING_FIELDS == names
    assert frozen.FROZEN_TRAINING_FIELDS.isdisjoint(frozen.MUTABLE_TRAINING_FIELDS)


def test_the_frozen_sets_are_the_spec_table():
    assert frozen.FROZEN_MODEL_FIELDS == {"n_chans", "n_times", "n_outputs"}
    assert frozen.FROZEN_TRAINING_FIELDS == {
        "subject",
        "seed",
        "epochs",
        "device",
        "checkpoint_interval",
    }


def test_variants_reserve_the_frozen_fields_from_one_table():
    assert variants.RESERVED_FIELDS == frozen.VARIANT_RESERVED_FIELDS
    assert frozen.FROZEN_MODEL_FIELDS | frozen.FROZEN_TRAINING_FIELDS <= variants.RESERVED_FIELDS
    assert variants.RESERVED_FIELDS - (
        frozen.FROZEN_MODEL_FIELDS | frozen.FROZEN_TRAINING_FIELDS
    ) == {"variant", "config_name", "model"}


def test_a_variant_cannot_declare_a_frozen_model_field(tmp_path):
    path = write_variant(tmp_path, "frozen_model_field", '{"default": {"n_chans": 8}}')

    with pytest.raises(VariantError, match="n_chans"):
        load_variant(path)


def test_variant_hooks_stay_within_the_four_seams():
    for path in sorted(discover().values()) + sorted(discover(FIXTURES).values()):
        variant = load_variant(path)
        assert set(variant.hooks) <= set(HOOK_NAMES)
        for hook_name in variant.hooks:
            assert callable(getattr(variant.module, hook_name))


def test_the_frozen_constant_table_matches_the_live_constants():
    assert set(frozen.anchored_constant_values()) <= set(frozen.constant_values())
    assert frozen.constant_violations() == []
    frozen.verify(strict_config(), mode=frozen.STRICT)


def test_the_stage_sets_are_the_spec_table():
    assert frozen.STAGE_SUBJECTS["pilot"] == ("S03", "S08", "S05")
    assert frozen.STAGE_SUBJECTS["semi"] == frozen.SUBJECTS
    assert frozen.STAGE_SUBJECTS["full"] == frozen.SUBJECTS
    assert frozen.STAGE_SEEDS == {"pilot": (0,), "semi": (0,), "full": (0, 1, 2)}


@pytest.mark.parametrize("subject", ["S03", "S08", "S05"])
def test_the_pilot_stage_accepts_its_three_subjects(subject):
    frozen.verify(strict_config(subject=subject), mode=frozen.STRICT, stage="pilot")


def test_the_pilot_stage_refuses_a_subject_outside_the_pilot_set():
    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verify(strict_config(subject="S01"), mode=frozen.STRICT, stage="pilot")

    assert "config.subject" in str(error.value)


def test_the_pilot_stage_refuses_a_seed_other_than_zero():
    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verify(strict_config(seed=1), mode=frozen.STRICT, stage="pilot")

    assert "config.seed" in str(error.value)


def test_the_semi_stage_refuses_a_seed_other_than_zero():
    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verify(strict_config(seed=1), mode=frozen.STRICT, stage="semi")

    assert "config.seed" in str(error.value)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_full_stage_accepts_every_frozen_seed(seed):
    frozen.verify(strict_config(seed=seed), mode=frozen.STRICT, stage="full")


def test_cli_stage_drives_the_pilot_subject_assertion(tmp_path, monkeypatch):
    monkeypatch.setattr("eegconformer_repro.cli.repo_root", lambda: tmp_path)
    output = io.StringIO()

    code = main(
        [
            "train",
            "--subject",
            "S01",
            "--seed",
            "0",
            "--device",
            "cuda",
            "--stage",
            "pilot",
            "--data-root",
            str(tmp_path / "data"),
            "--output",
            str(tmp_path / "results"),
        ],
        output,
    )

    assert code == 1
    assert "config.subject" in output.getvalue()


@pytest.mark.parametrize(
    "attribute,value,field",
    [
        ("PASSBAND_HZ", (8.0, 30.0), "filter.passband_hz"),
        ("FILTER_ORDER", 4, "filter.order"),
        ("FILTER_STOPBAND_DB", 40, "filter.stopband_db"),
        ("WINDOW_OFFSET_SAMPLES", 250, "window.offset_samples"),
        ("WINDOW_SAMPLES", 900, "window.samples"),
        ("N_EEG_CHANNELS", 20, "window.channels"),
        ("N_TRIALS", 240, "protocol.trials"),
        ("TRIALS_PER_CLASS", 60, "protocol.trials_per_class"),
        ("LABEL_DIR", "cue_labels", "protocol.labels"),
        ("SESSION_LABELS", {"train": "会话 2", "test": "会话 1"}, "protocol.sessions"),
        ("SUBJECTS", ("S01",), "subject.allowed"),
    ],
)
def test_a_changed_frozen_constant_is_refused(monkeypatch, attribute, value, field):
    monkeypatch.setattr(bciciv2a, attribute, value)

    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verify(strict_config(), mode=frozen.STRICT)

    assert field in str(error.value)


@pytest.mark.parametrize(
    "field_name,value",
    [("n_chans", 8), ("n_times", 500), ("n_outputs", 2)],
)
def test_a_changed_frozen_model_field_is_refused(field_name, value):
    config = strict_config(model=replace(ModelConfig(), **{field_name: value}))

    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verify(config, mode=frozen.STRICT)

    assert f"model.{field_name}" in str(error.value)


def test_a_changed_epoch_count_is_refused():
    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verify(strict_config(epochs=1000), mode=frozen.STRICT)

    assert "config.epochs" in str(error.value)


def test_a_changed_checkpoint_interval_is_refused():
    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verify(strict_config(checkpoint_interval=1), mode=frozen.STRICT)

    assert "config.checkpoint_interval" in str(error.value)


def test_a_non_cuda_device_is_refused():
    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verify(strict_config(device="cpu"), mode=frozen.STRICT)

    assert "config.device" in str(error.value)


def test_a_seed_outside_the_full_stage_set_is_refused():
    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verify(strict_config(seed=3), mode=frozen.STRICT)

    assert "seed" in str(error.value)


def test_whitelisted_changes_start_normally():
    config = strict_config(
        batch_size=32,
        learning_rate=1e-3,
        betas=(0.9, 0.999),
        weight_decay=1e-4,
        sr_segments=4,
        model=replace(
            ModelConfig(),
            n_filters_time=32,
            filter_time_length=15,
            pool_time_length=50,
            pool_time_stride=10,
            drop_prob=0.2,
            num_layers=3,
            num_heads=8,
            att_drop_prob=0.2,
        ),
    )

    frozen.verify(config, mode=frozen.STRICT)


def test_derived_constraints_hold_for_the_paper_model():
    assert frozen.derived_violations(ModelConfig()) == []


@pytest.mark.parametrize("mode", [frozen.STRICT, frozen.RELAXED])
def test_a_head_count_that_does_not_divide_the_filter_count_is_refused(mode):
    config = strict_config(model=replace(ModelConfig(), num_heads=3))

    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verify(config, mode=mode)

    assert "model.num_heads" in str(error.value)


@pytest.mark.parametrize("mode", [frozen.STRICT, frozen.RELAXED])
def test_a_pool_stride_longer_than_the_pool_window_is_refused(mode):
    config = strict_config(model=replace(ModelConfig(), pool_time_stride=100))

    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verify(config, mode=mode)

    assert "model.pool_time_stride" in str(error.value)


def test_relaxed_mode_does_not_enforce_the_frozen_values():
    frozen.verify(tiny_config(), mode=frozen.RELAXED)


def test_a_matching_dataset_digest_is_accepted(tmp_path, monkeypatch):
    root = write_dataset(tmp_path / "data")
    monkeypatch.setattr(frozen, "DATASET_SHA256", frozen.dataset_digest(root))

    assert frozen.verified_dataset_digest(root) == frozen.dataset_digest(root)


def test_a_changed_dataset_file_is_refused(tmp_path, monkeypatch):
    root = write_dataset(tmp_path / "data")
    monkeypatch.setattr(frozen, "DATASET_SHA256", frozen.dataset_digest(root))
    (root / bciciv2a.GDF_DIR / "A01T.gdf").write_bytes(b"tampered")

    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verified_dataset_digest(root)

    assert "data.sha256" in str(error.value)


def test_missing_dataset_files_only_check_the_present_files(tmp_path):
    root = write_dataset(tmp_path / "data")
    complete = frozen.dataset_digest(root)
    (root / bciciv2a.GDF_DIR / "A01T.gdf").unlink()

    assert [path.name for path in frozen.missing_dataset_files(root)] == ["A01T.gdf"]
    assert frozen.dataset_digest(root) != complete


def test_a_dataset_with_every_file_missing_cannot_match_the_frozen_digest(tmp_path):
    assert len(frozen.missing_dataset_files(tmp_path)) == frozen.DATASET_FILES

    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verified_dataset_digest(tmp_path)

    assert "data.sha256" in str(error.value)


def test_the_fingerprint_is_stable_for_the_same_frozen_surface():
    config = strict_config()
    surface = frozen.fingerprint(config, "digest")

    assert frozen.fingerprint(config, "digest") == surface
    assert len(surface["sha256"]) == 64
    assert surface["keys"] == sorted(surface["values"])


@pytest.mark.parametrize(
    "change",
    [
        {"epochs": 1000},
        {"checkpoint_interval": 1},
        {"device": "cpu"},
        {"model": replace(ModelConfig(), n_times=500)},
    ],
)
def test_the_fingerprint_moves_when_a_frozen_value_changes(change):
    surface = frozen.fingerprint(strict_config(), None)
    changed = frozen.fingerprint(strict_config(**change), None)

    assert changed["sha256"] != surface["sha256"]


def test_the_fingerprint_moves_when_the_dataset_changes():
    config = strict_config()

    assert frozen.fingerprint(config, "one")["sha256"] != frozen.fingerprint(config, "other")[
        "sha256"
    ]


def test_the_fingerprint_moves_when_a_frozen_constant_changes(monkeypatch):
    surface = frozen.fingerprint(strict_config(), None)
    monkeypatch.setattr(frozen, "PASSBAND_HZ", (8.0, 30.0))

    assert frozen.fingerprint(strict_config(), None)["sha256"] != surface["sha256"]


def test_whitelisted_changes_keep_the_fingerprint():
    surface = frozen.fingerprint(strict_config(), None)
    changed = frozen.fingerprint(
        strict_config(
            batch_size=32,
            learning_rate=1e-3,
            betas=(0.9, 0.999),
            weight_decay=1e-4,
            sr_segments=4,
            model=replace(ModelConfig(), num_layers=3, drop_prob=0.2),
        ),
        None,
    )

    assert changed == surface


def test_metrics_carry_the_frozen_fingerprint(tmp_path):
    config = tiny_config()
    run_training(config, windows(config), tmp_path)

    assert read_metrics(tmp_path)["frozen"] == frozen.fingerprint(config, None)


def test_repeated_runs_share_the_frozen_fingerprint(tmp_path):
    config = tiny_config()
    prepared = windows(config)
    run_training(config, prepared, tmp_path / "first")
    run_training(config, prepared, tmp_path / "second")

    assert read_metrics(tmp_path / "first")["frozen"] == read_metrics(tmp_path / "second")["frozen"]


def test_single_trial_forward_matches_the_batched_forward():
    frozen.assert_independent_forward(build_model(ModelConfig()), frozen.probe_sample(ModelConfig()))


def test_a_model_that_aggregates_across_trials_is_refused():
    model = _BatchCentered(build_model(ModelConfig()))

    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.assert_independent_forward(model, frozen.probe_sample(ModelConfig()))

    assert "session-2.statistics" in str(error.value)


def test_training_refuses_a_variant_that_aggregates_across_trials(tmp_path):
    variant = load_variant(FIXTURES / "batch_leak.py")
    config = variant.apply(tiny_config(variant=variant.name, config_name="default"))

    with pytest.raises(frozen.FrozenSurfaceError) as error:
        run_training(config, windows(config), tmp_path, variant=variant)

    assert "session-2.statistics" in str(error.value)


def test_cli_refuses_a_non_frozen_epoch_count(tmp_path):
    output = io.StringIO()

    code = main(
        [
            "train",
            "--subject",
            "S01",
            "--seed",
            "0",
            "--epochs",
            "1000",
            "--output",
            str(tmp_path),
        ],
        output,
    )

    assert code == 1
    assert "config.epochs" in output.getvalue()


def test_cli_runs_a_relaxed_probe_with_frozen_fields_changed(tmp_path):
    output = io.StringIO()

    code = main(
        [
            "train",
            "--subject",
            "S01",
            "--seed",
            "0",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--tiny-model",
            "--toy-data",
            "--device",
            "cpu",
            "--output",
            str(tmp_path),
        ],
        output,
    )

    assert code == 0
    metrics = read_metrics(tmp_path / "S01" / "seed-0")
    assert metrics["frozen"]["values"]["config.epochs"] == 1
    assert metrics["frozen"]["values"]["data.sha256"] is None


def _replacement_preprocessing(x: torch.Tensor) -> torch.Tensor:
    return x


def test_a_changed_preprocessing_source_is_refused_and_moves_the_fingerprint(monkeypatch):
    surface = frozen.fingerprint(strict_config(), None)
    monkeypatch.setattr(bciciv2a, "bandpass", _replacement_preprocessing)

    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verify(strict_config(), mode=frozen.STRICT)

    assert "preprocess.bandpass_source" in str(error.value)
    assert frozen.fingerprint(strict_config(), None)["sha256"] != surface["sha256"]


def test_a_changed_standardization_source_is_refused(monkeypatch):
    monkeypatch.setattr(bciciv2a, "standardize", _replacement_preprocessing)

    with pytest.raises(frozen.FrozenSurfaceError) as error:
        frozen.verify(strict_config(), mode=frozen.STRICT)

    assert "preprocess.standardization_source" in str(error.value)


def test_a_relaxed_run_cannot_write_under_results(tmp_path, monkeypatch):
    monkeypatch.setattr("eegconformer_repro.cli.repo_root", lambda: tmp_path)
    output = io.StringIO()

    code = main(
        [
            "train",
            "--subject",
            "S01",
            "--seed",
            "0",
            "--epochs",
            "1",
            "--tiny-model",
            "--device",
            "cpu",
            "--data-root",
            str(tmp_path / "no-data"),
            "--output",
            str(tmp_path / "results"),
        ],
        output,
    )

    assert code == 1
    assert "RELAXED" in output.getvalue()
    assert not (tmp_path / "results").exists()


def test_a_strict_run_must_write_under_the_repo_root(tmp_path):
    output = io.StringIO()

    code = main(
        [
            "train",
            "--subject",
            "S01",
            "--seed",
            "0",
            "--device",
            "cuda",
            "--data-root",
            str(tmp_path / "data"),
            "--output",
            str(tmp_path / "out"),
        ],
        output,
    )

    assert code == 1
    assert "仓库根目录" in output.getvalue()
    assert not (tmp_path / "out").exists()


def test_a_failing_probe_leaves_no_output_directory(tmp_path):
    variant = load_variant(FIXTURES / "batch_leak.py")
    config = variant.apply(tiny_config(variant=variant.name, config_name="default"))
    output_dir = tmp_path / "run"

    with pytest.raises(frozen.FrozenSurfaceError) as error:
        run_training(config, windows(config), output_dir, variant=variant)

    assert "session-2.statistics" in str(error.value)
    assert not output_dir.exists()


def test_cli_reports_a_failing_probe_in_one_line(tmp_path, monkeypatch):
    monkeypatch.setattr(variants, "VARIANTS_DIR", FIXTURES)
    output = io.StringIO()

    code = main(
        [
            "train",
            "--subject",
            "S01",
            "--seed",
            "0",
            "--epochs",
            "1",
            "--tiny-model",
            "--toy-data",
            "--device",
            "cpu",
            "--variant",
            "batch_leak",
            "--output",
            str(tmp_path / "out"),
        ],
        output,
    )

    assert code == 1
    assert output.getvalue().startswith("行为探针失败，拒绝启动：")
    assert not (tmp_path / "out").exists()
