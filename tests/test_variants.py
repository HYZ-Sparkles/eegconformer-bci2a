import csv
import io
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

import eegconformer_repro.variants as variants
from eegconformer_repro.cli import main
from eegconformer_repro.config import ModelConfig, TrainingConfig
from eegconformer_repro.data import Split, toy_windows
from eegconformer_repro.model import PAPER_PARAMETER_TOTAL
from eegconformer_repro.spec import SPEC_VERSION
from eegconformer_repro.train import CHECKPOINT_FILE, run_training, tiny_model_config
from eegconformer_repro.variants import (
    HOOK_NAMES,
    VariantError,
    discover,
    load_variant,
    resolve_variant,
)

FIXTURES = Path(__file__).resolve().parent / "variants"
COMMIT_PATTERN = re.compile(r"[0-9a-f]{7,40}|unknown")

def minimal(name: str) -> str:
    return (
        f'NAME = "{name}"\n'
        'STATUS = "active"\n'
        'CONFIGS = {"default": {}}\n'
        "\n\n"
        "def build(config):\n"
        "    return None\n"
    )


def write_variant(directory: Path, stem: str, body: str | None = None) -> Path:
    path = directory / f"{stem}.py"
    path.write_text(minimal(stem) if body is None else body, encoding="utf-8")
    return path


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
    return toy_windows(config.model, config.seed, n_train=72, n_test=72)


def read_metrics(output_dir: Path) -> dict:
    return json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))


def read_curve(output_dir: Path) -> list[dict[str, str]]:
    with (output_dir / "curve.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_baseline_variant_builds_the_paper_model():
    variant = resolve_variant("baseline")

    assert variant.name == "baseline"
    assert variant.status == "active"
    assert variant.hooks == ()
    assert variant.ledger is None
    model = variant.build(ModelConfig())
    assert sum(parameter.numel() for parameter in model.parameters()) == PAPER_PARAMETER_TOTAL


def test_variants_are_discovered_by_scanning_the_package():
    assert "baseline" in discover()


def test_new_variant_file_is_discovered_without_a_registry(tmp_path):
    path = write_variant(tmp_path, "fresh_probe")

    assert discover(tmp_path) == {"fresh_probe": path}
    assert resolve_variant("fresh_probe", tmp_path).name == "fresh_probe"


def test_unknown_variant_lists_the_available_ones():
    with pytest.raises(VariantError, match="未知变体"):
        resolve_variant("does-not-exist")


def test_name_must_match_the_file_stem(tmp_path):
    path = write_variant(tmp_path, "wrong_name", minimal("other"))

    with pytest.raises(VariantError, match="必须与文件名"):
        load_variant(path)


def test_status_must_be_active_or_negative(tmp_path):
    body = minimal("bad_status").replace('STATUS = "active"', 'STATUS = "paused"')

    with pytest.raises(VariantError, match="STATUS"):
        load_variant(write_variant(tmp_path, "bad_status", body))


def test_a_variant_without_a_claim_defaults_to_accurate():
    variant = resolve_variant("baseline")

    assert variant.claim == "accurate"
    assert variant.claim_declared is False


def test_a_declared_claim_is_read_from_the_variant_module(tmp_path):
    body = minimal("declared_claim").replace(
        'STATUS = "active"', 'STATUS = "active"\nCLAIM = "lighter"'
    )
    variant = load_variant(write_variant(tmp_path, "declared_claim", body))

    assert variant.claim == "lighter"
    assert variant.claim_declared is True


def test_an_unknown_claim_names_the_variant_and_the_legal_values(tmp_path):
    body = minimal("bad_claim").replace(
        'STATUS = "active"', 'STATUS = "active"\nCLAIM = "faster"'
    )

    with pytest.raises(VariantError, match="CLAIM") as raised:
        load_variant(write_variant(tmp_path, "bad_claim", body))
    assert "bad_claim" in str(raised.value)
    assert "accurate, lighter, cheaper" in str(raised.value)


def test_configs_must_not_exceed_one(tmp_path):
    body = minimal("two_configs").replace(
        'CONFIGS = {"default": {}}', 'CONFIGS = {"default": {}, "second": {}}'
    )

    with pytest.raises(VariantError, match="最多 1 个"):
        load_variant(write_variant(tmp_path, "two_configs", body))


def test_unknown_config_field_is_rejected(tmp_path):
    body = minimal("unknown_field").replace(
        'CONFIGS = {"default": {}}', 'CONFIGS = {"default": {"n_filters": 8}}'
    )

    with pytest.raises(VariantError, match="未知字段"):
        load_variant(write_variant(tmp_path, "unknown_field", body))


def test_run_parameters_cannot_be_overridden_by_a_variant(tmp_path):
    body = minimal("run_param").replace(
        'CONFIGS = {"default": {}}', 'CONFIGS = {"default": {"subject": "S02"}}'
    )

    with pytest.raises(VariantError, match="运行参数"):
        load_variant(write_variant(tmp_path, "run_param", body))


def test_unknown_hook_is_rejected(tmp_path):
    body = minimal("bad_hook").replace(
        'CONFIGS = {"default": {}}', 'CONFIGS = {"default": {}}\nHOOKS = ("regularize",)'
    )

    with pytest.raises(VariantError, match="未知钩子"):
        load_variant(write_variant(tmp_path, "bad_hook", body))


def test_declared_hook_must_exist_on_the_module(tmp_path):
    body = minimal("missing_hook").replace(
        'CONFIGS = {"default": {}}', 'CONFIGS = {"default": {}}\nHOOKS = ("loss",)'
    )

    with pytest.raises(VariantError, match="没有同名可调用属性"):
        load_variant(write_variant(tmp_path, "missing_hook", body))


def test_hook_names_are_the_four_training_side_seams():
    assert HOOK_NAMES == ("optimizer", "loss", "scheduler", "augment")


def test_configs_override_model_and_training_fields():
    variant = load_variant(FIXTURES / "probe_hooks.py")
    config = variant.apply(tiny_config(variant=variant.name, config_name="default"))

    assert config.batch_size == 6
    assert config.model == tiny_model_config(ModelConfig())
    assert variant.enabled_hooks("default") == {
        "optimizer": {"scale": 0.5},
        "loss": {"scale": 2.0},
        "scheduler": {"gamma": 0.5},
        "augment": None,
    }


def test_configs_override_model_fields():
    variant = load_variant(FIXTURES / "gap_head.py")
    config = variant.apply(tiny_config(variant=variant.name, config_name="default"))

    assert config.model.n_filters_time == 8
    assert config.model.num_heads == 2


def test_training_records_variant_config_and_spec_version(tmp_path):
    config = tiny_config()
    run_training(config, windows(config), tmp_path, variant=resolve_variant("baseline"))
    metrics = read_metrics(tmp_path)

    assert metrics["config"]["variant"] == "baseline"
    assert metrics["config"]["config_name"] == "default"
    assert metrics["config"]["hooks"] == {}
    assert metrics["config"]["ledger"] is None
    assert metrics["spec_version"] == SPEC_VERSION
    assert COMMIT_PATTERN.fullmatch(metrics["spec_commit"])


def test_variant_ledger_reaches_metrics(tmp_path):
    variant = load_variant(FIXTURES / "probe_hooks.py")
    config = variant.apply(tiny_config(variant=variant.name, config_name="default"))
    run_training(config, windows(config), tmp_path, variant=variant)
    metrics = read_metrics(tmp_path)

    assert metrics["config"]["ledger"] == variant.ledger
    assert metrics["config"]["hooks"]["loss"] == {"scale": 2.0}


def test_loss_hook_changes_the_reported_training_loss(tmp_path):
    baseline = tiny_config()
    run_training(baseline, windows(baseline), tmp_path / "baseline")

    variant = load_variant(FIXTURES / "loss_only.py")
    configured = variant.apply(tiny_config(variant=variant.name, config_name="default"))
    run_training(configured, windows(configured), tmp_path / "loss_only", variant=variant)

    base_loss = float(read_curve(tmp_path / "baseline")[0]["train_loss"])
    hooked_loss = float(read_curve(tmp_path / "loss_only")[0]["train_loss"])
    assert 1.5 < hooked_loss / base_loss < 2.5


def test_optimizer_hook_receives_named_parameters(tmp_path):
    variant = load_variant(FIXTURES / "probe_hooks.py")
    variant.module.reset()
    config = variant.apply(tiny_config(variant=variant.name, config_name="default"))
    run_training(config, windows(config), tmp_path, variant=variant)

    names = variant.module.CALLS["optimizer"]
    assert names is not None
    assert "fc.fc.0.weight" in names
    assert "patch_embedding.shallownet.0.weight" in names


def test_scheduler_hook_steps_once_per_epoch(tmp_path):
    variant = load_variant(FIXTURES / "probe_hooks.py")
    variant.module.reset()
    config = variant.apply(tiny_config(variant=variant.name, config_name="default", epochs=3))
    run_training(config, windows(config), tmp_path, variant=variant)

    learning_rates = variant.module.CALLS["learning_rates"]
    assert learning_rates[:-1] == pytest.approx([1e-4, 5e-5, 2.5e-5])
    assert learning_rates[-1] == pytest.approx(1.25e-5)


def test_augment_hook_replaces_segment_and_recombination(tmp_path):
    variant = load_variant(FIXTURES / "probe_hooks.py")
    variant.module.reset()
    config = variant.apply(tiny_config(variant=variant.name, config_name="default"))
    run_training(config, windows(config), tmp_path, variant=variant)

    assert variant.module.CALLS["augment"] == 72 // config.batch_size


def test_replaced_head_still_reports_parameters_and_flops(tmp_path):
    variant = load_variant(FIXTURES / "gap_head.py")
    config = variant.apply(tiny_config(variant=variant.name, config_name="default"))
    run_training(config, windows(config), tmp_path, variant=variant)
    metrics = read_metrics(tmp_path)

    assert metrics["parameters"]["total"] > 0
    assert metrics["parameters"]["head_first_layer"] is None
    assert metrics["flops"]["per_window"] > 0


def test_cli_runs_the_baseline_variant(tmp_path):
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
            "--variant",
            "baseline",
            "--config",
            "default",
            "--output",
            str(tmp_path),
        ],
        output,
    )

    assert code == 0
    metrics = read_metrics(tmp_path / "S01" / "seed-0")
    assert metrics["config"]["variant"] == "baseline"


def test_cli_rejects_an_unknown_variant(tmp_path):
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
            "--variant",
            "does-not-exist",
            "--output",
            str(tmp_path),
        ],
        output,
    )

    assert code == 1
    assert "未知变体" in output.getvalue()


def test_cli_rejects_an_unknown_config_name(tmp_path):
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
            "--config",
            "does-not-exist",
            "--output",
            str(tmp_path),
        ],
        output,
    )

    assert code == 1
    assert "没有配置" in output.getvalue()


def test_cli_selects_a_discovered_variant_by_slug(tmp_path, monkeypatch):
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
            "--variant",
            "gap_head",
            "--output",
            str(tmp_path / "results" / "gap_head"),
        ],
        output,
    )

    assert code == 0
    metrics = read_metrics(tmp_path / "results" / "gap_head" / "S01" / "seed-0")
    assert metrics["config"]["variant"] == "gap_head"
    assert metrics["config"]["config_name"] == "default"


def test_output_under_results_must_name_the_variant(tmp_path):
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
            "--output",
            str(tmp_path / "results" / "baseline"),
        ],
        output,
    )

    assert code == 1
    assert "不匹配" in output.getvalue()


def test_relaxed_runs_may_not_write_under_the_results_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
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
            "--toy-data",
            "--output",
            "results",
        ],
        output,
    )

    assert code == 1
    assert "RELAXED" in output.getvalue()
    assert not (tmp_path / "results" / "S01").exists()


def test_relaxed_runs_may_write_outside_the_frozen_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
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
            "--toy-data",
            "--output",
            "scratch/run",
        ],
        output,
    )

    assert code == 0
    assert (tmp_path / "scratch" / "run" / "S01" / "seed-0" / "metrics.json").exists()


def test_variants_directory_can_come_from_the_environment(tmp_path, monkeypatch):
    write_variant(tmp_path, "env_probe")
    monkeypatch.setenv("EEGCONFORMER_VARIANTS_DIR", str(tmp_path))

    assert resolve_variant("env_probe").name == "env_probe"


def test_hook_options_must_match_the_declared_hooks(tmp_path):
    body = minimal("orphan_options").replace(
        'CONFIGS = {"default": {}}',
        'CONFIGS = {"default": {"hooks": {"loss": {"scale": 2.0}}}}',
    )

    with pytest.raises(VariantError, match="HOOKS 里没有它"):
        load_variant(write_variant(tmp_path, "orphan_options", body))


def test_variant_must_not_hold_its_own_modules(tmp_path):
    body = (
        minimal("module_holder")
        + "\nimport torch\nfrom torch import nn\n\nHEAD = nn.Linear(2, 2)\n"
    )

    with pytest.raises(VariantError, match="nn.Module"):
        load_variant(write_variant(tmp_path, "module_holder", body))


def test_explicit_variant_must_match_the_config(tmp_path):
    variant = load_variant(FIXTURES / "gap_head.py")
    config = tiny_config()

    with pytest.raises(ValueError, match="两者必须一致"):
        run_training(config, windows(config), tmp_path, variant=variant)


def test_augment_hook_replaces_the_augmentation_block(tmp_path):
    variant = load_variant(FIXTURES / "probe_hooks.py")
    variant.module.reset()
    config = variant.apply(tiny_config(variant=variant.name, config_name="default"))
    run_training(config, windows(config), tmp_path, variant=variant)

    assert read_metrics(tmp_path)["augmentation"]["method"] == "variant:probe_hooks"


def deterministic_columns(output_dir: Path) -> list[tuple[str, ...]]:
    columns = ("epoch", "train_loss", "train_accuracy", "test_loss", "test_accuracy")
    return [tuple(row[column] for column in columns) for row in read_curve(output_dir)]


def test_resume_keeps_the_scheduler_state(tmp_path):
    variant = load_variant(FIXTURES / "probe_hooks.py")
    config = variant.apply(
        tiny_config(variant=variant.name, config_name="default", epochs=4, checkpoint_interval=2)
    )
    run_training(config, windows(config), tmp_path / "straight", variant=variant)

    variant.module.reset()
    run_training(
        config,
        windows(config),
        tmp_path / "resumed",
        variant=variant,
        should_stop=lambda epoch: epoch == 2,
    )
    run_training(config, windows(config), tmp_path / "resumed", resume=True, variant=variant)

    assert deterministic_columns(tmp_path / "resumed") == deterministic_columns(
        tmp_path / "straight"
    )


def test_resume_rejects_a_checkpoint_without_scheduler_state(tmp_path):
    variant = load_variant(FIXTURES / "probe_hooks.py")
    config = variant.apply(
        tiny_config(variant=variant.name, config_name="default", epochs=4, checkpoint_interval=2)
    )
    run_training(
        config,
        windows(config),
        tmp_path,
        variant=variant,
        should_stop=lambda epoch: epoch == 2,
    )
    payload = torch.load(tmp_path / CHECKPOINT_FILE, map_location="cpu", weights_only=True)
    payload["scheduler"] = None
    torch.save(payload, tmp_path / CHECKPOINT_FILE)

    with pytest.raises(ValueError, match="调度器"):
        run_training(config, windows(config), tmp_path, resume=True, variant=variant)


def test_resume_rejects_a_different_variant(tmp_path):
    config = tiny_config(epochs=2, checkpoint_interval=1)
    baseline = resolve_variant("baseline")
    run_training(
        config,
        windows(config),
        tmp_path,
        variant=baseline,
        should_stop=lambda epoch: epoch == 1,
    )
    assert (tmp_path / CHECKPOINT_FILE).exists()

    variant = load_variant(FIXTURES / "gap_head.py")
    changed = replace(
        variant.apply(tiny_config(epochs=2, checkpoint_interval=1)),
        variant=variant.name,
    )
    with pytest.raises(ValueError, match="variant"):
        run_training(changed, windows(changed), tmp_path, resume=True, variant=variant)


def test_augment_hook_reads_its_hyperparameters_from_the_declared_config(tmp_path):
    body = (
        'NAME = "augment_probe"\n'
        'STATUS = "active"\n'
        'HOOKS = ("augment",)\n'
        'CONFIGS = {"default": {"hooks": {"augment": {"probability": 0.5}}}}\n'
        "\n\n"
        "def build(config):\n"
        "    return None\n"
        "\n\n"
        "def augment(split, rng):\n"
        '    probability = CONFIGS["default"]["hooks"]["augment"]["probability"]\n'
        "    if rng.rand() >= probability:\n"
        "        return split\n"
        "    return type(split)(x=split.x * 0.0, y=split.y)\n"
    )
    module = load_variant(write_variant(tmp_path, "augment_probe", body)).module
    options = module.CONFIGS["default"]["hooks"]["augment"]
    split = Split(x=torch.ones(4, 22, 1000), y=torch.zeros(4, dtype=torch.long))

    def run_with(probability: float):
        module.CONFIGS["default"]["hooks"]["augment"] = {
            **options,
            "probability": probability,
        }
        return module.augment(split, np.random.RandomState(0))

    try:
        changed = run_with(1.0)
        untouched = run_with(0.0)
    finally:
        module.CONFIGS["default"]["hooks"]["augment"] = options

    assert bool((changed.x == split.x).all()) is False
    assert bool((untouched.x == split.x).all()) is True
