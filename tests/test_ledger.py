import json
from pathlib import Path

import pytest
import torch

from eegconformer_repro import ledger
from eegconformer_repro.ledger import table
from eegconformer_repro.variants import VariantError, discover, resolve_variant

NARROW_VARIANT = (
    "from eegconformer_repro.model import build_model\n"
    "\n"
    'NAME = "narrow"\n'
    'STATUS = "active"\n'
    'CONFIGS = {"default": {"n_filters_time": 8, "num_heads": 2}}\n'
    "\n"
    "\n"
    "def build(config):\n"
    "    return build_model(config)\n"
)


@pytest.fixture
def variants_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "variants"
    directory.mkdir()
    (directory / "narrow.py").write_text(NARROW_VARIANT, encoding="utf-8")
    return directory


def test_table_measures_baseline_and_variant(variants_dir: Path) -> None:
    document = table(["narrow"], variants_dir=variants_dir, device="cpu")
    names = [row["variant"] for row in document["rows"]]
    assert names == ["baseline", "narrow"]
    baseline, narrow = document["rows"]
    assert baseline["params_total"] == 789572
    assert narrow["params_total"] < baseline["params_total"]
    assert narrow["d_params"] == narrow["params_total"] - baseline["params_total"]
    assert narrow["d_params_pct"] < 0
    assert narrow["d_flops"] < 0
    assert narrow["seconds_proportional"] < baseline["seconds_proportional"]
    assert baseline["seconds_proportional"] == ledger.BASELINE_SECONDS
    assert document["device"] == "cpu"
    assert narrow["memory_bytes"] is None
    assert document["seconds_source"] == ledger.SECONDS_SOURCE
    assert "单步训练探针" in document["scope"]
    assert "2 × batch_size" in document["scope"]
    assert "仅前向" in document["scope"]


def test_table_is_deterministic(variants_dir: Path) -> None:
    first = table(["narrow"], variants_dir=variants_dir, device="cpu")
    second = table(["narrow"], variants_dir=variants_dir, device="cpu")
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_table_defaults_to_every_variant(variants_dir: Path) -> None:
    document = table(variants_dir=variants_dir, device="cpu")
    assert [row["variant"] for row in document["rows"]] == ["baseline", "narrow"]


def test_unknown_variant_names_the_candidates(variants_dir: Path) -> None:
    with pytest.raises(VariantError) as error:
        table(["missing"], variants_dir=variants_dir, device="cpu")
    assert "narrow" in str(error.value)


def test_variant_row_matches_the_measured_row(variants_dir: Path) -> None:
    document = table(["narrow"], variants_dir=variants_dir, device="cpu")
    measured = ledger.measure(resolve_variant("narrow", variants_dir), device="cpu")
    row = document["rows"][-1]
    assert row["variant"] == "narrow"
    assert {key: row[key] for key in measured} == measured


def test_cli_writes_json(variants_dir: Path, tmp_path: Path) -> None:
    import io

    output = tmp_path / "ledger.json"
    stream = io.StringIO()
    code = ledger.main(
        [
            "--variant",
            "narrow",
            "--variants-dir",
            str(variants_dir),
            "--device",
            "cpu",
            "--output",
            str(output),
        ],
        stream=stream,
    )
    assert code == 0
    document = json.loads(output.read_text(encoding="utf-8"))
    assert [row["variant"] for row in document["rows"]] == ["baseline", "narrow"]
    printed = json.loads(stream.getvalue())
    assert printed == document


def test_cli_reports_unknown_variant(variants_dir: Path) -> None:
    import io

    stream = io.StringIO()
    code = ledger.main(
        ["--variant", "missing", "--variants-dir", str(variants_dir)], stream=stream
    )
    assert code == 1
    assert "missing" in stream.getvalue()


def test_every_packaged_variant_ledger_matches_the_measured_model() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    slugs = sorted(name for name in discover() if name != "baseline")
    measured = {row["variant"]: row for row in table(slugs, device=device)["rows"]}
    for slug in slugs:
        variant = resolve_variant(slug)
        declared = variant.ledger or {}
        row = measured[variant.name]
        assert declared.get("parameters") == row["params_total"], variant.name
        if device == "cuda":
            assert declared.get("flops") == row["flops_per_window"], variant.name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 验证训练显存探针")
def test_cuda_training_memory_probe_exceeds_forward_only_and_uses_hooks(tmp_path: Path) -> None:
    hooked_variant = (
        "import torch\n"
        "from torch import nn\n"
        "from eegconformer_repro.model import build_model\n"
        "\n"
        'NAME = "hooked"\n'
        'STATUS = "active"\n'
        'HOOKS = ("optimizer", "loss")\n'
        'CONFIGS = {"default": {"batch_size": 16}}\n'
        "\n"
        "\n"
        "def build(config):\n"
        "    return build_model(config)\n"
        "\n"
        "\n"
        "def optimizer(named_params, config):\n"
        "    params = [param for _, param in named_params]\n"
        "    return torch.optim.SGD(params, lr=config.learning_rate)\n"
        "\n"
        "\n"
        "def loss(logits, target, config):\n"
        "    return nn.CrossEntropyLoss(label_smoothing=0.1)(logits, target)\n"
    )
    directory = tmp_path / "variants"
    directory.mkdir()
    (directory / "hooked.py").write_text(hooked_variant, encoding="utf-8")

    document = table(["hooked"], variants_dir=directory, device="cuda")
    baseline, hooked = document["rows"]
    assert isinstance(baseline["memory_bytes"], int)
    assert isinstance(hooked["memory_bytes"], int)

    model_config = ledger.ModelConfig()
    eval_model = ledger.build_model(model_config).to("cuda")
    eval_model.eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        eval_model(torch.zeros(1, model_config.n_chans, model_config.n_times, device="cuda"))
    forward_only_bytes = int(torch.cuda.max_memory_allocated())

    assert baseline["memory_bytes"] > forward_only_bytes
    assert hooked["memory_bytes"] < baseline["memory_bytes"]
    assert hooked["params_total"] == baseline["params_total"]
    assert hooked["flops_per_window"] == baseline["flops_per_window"]
