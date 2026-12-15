import csv
import io
import json
from pathlib import Path

import pytest

from eegconformer_repro.cli import main
from eegconformer_repro.compare import (
    ANCHOR_STAT_UNKNOWN,
    UNDECIDABLE,
    Claim,
    CompareError,
    Stage,
    build_comparison,
    curve_readings,
    student_t_survival,
    write_comparison,
)
from eegconformer_repro.spec import SPEC_VERSION
from eegconformer_repro.train import CURVE_COLUMNS

SUBJECTS = [f"S{index:02d}" for index in range(1, 10)]
SEEDS = (0, 1, 2)
PILOT_SUBJECTS = ("S03", "S08", "S05")
EPOCHS = 400
BASELINE_BEST = 80.0
BASELINE_MID = 70.0
BASELINE_LATE = {0: 60.0, 1: 66.0, 2: 72.0}
BASELINE_MEAN = {
    seed: (BASELINE_BEST + BASELINE_MID + 2 * late) / 4 for seed, late in BASELINE_LATE.items()
}
SPEC_HASH = "abc1234"
RESULTS = Path(__file__).resolve().parents[1] / "results"
LEDGER = {"parameters": 789_572, "flops": 62_031_680, "memory_bytes": 268_435_456, "seconds": 600.0}
ANCHOR_INTERVAL = 50
ANCHOR_SECONDS = 0.3


def variant_extra(
    *,
    gpu_slots: int = 1,
    exclusive_window: bool | None = None,
    gpu_bytes: int = 268_435_456,
    parameters: int = 789_572,
    flops: int = 62_031_680,
    ledger: dict | None = None,
    seconds: float = 600.0,
) -> dict:
    window = gpu_slots == 3 if exclusive_window is None else exclusive_window
    return {
        "timing": {"total_seconds": seconds, "gpu_slots": gpu_slots, "exclusive_window": window},
        "memory": {"max_gpu_bytes": gpu_bytes},
        "parameters": {"total": parameters},
        "flops": {"per_window": flops},
        "config": {"ledger": LEDGER if ledger is None else ledger},
        "spec_version": SPEC_VERSION,
        "spec_commit": SPEC_HASH,
    }


def anchor_timing(interval: int = ANCHOR_INTERVAL, seconds: float = ANCHOR_SECONDS) -> dict:
    epochs = list(range(interval, EPOCHS + 1, interval))
    durations = [seconds] * len(epochs)
    return {
        "anchor_epochs": epochs,
        "anchor_seconds": durations,
        "anchor_total_seconds": sum(durations),
        "anchor_config": {"interval": interval, "model": {}, "seed": 0},
    }


def anchored_extra(
    interval: int = ANCHOR_INTERVAL,
    seconds: float = ANCHOR_SECONDS,
    **overrides,
) -> dict:
    extra = variant_extra(**overrides)
    return {**extra, "timing": {**extra["timing"], **anchor_timing(interval, seconds)}}


def write_run(
    root: Path,
    subject: str,
    seed: int,
    *,
    best: float,
    mid: float,
    late: float,
    extra: dict | None = None,
    epoch_seconds: float = 0.3,
) -> Path:
    run_dir = root / subject / f"seed-{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    values = [best] * 100 + [mid] * 100 + [late] * 200
    with (run_dir / "curve.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CURVE_COLUMNS)
        writer.writeheader()
        for epoch, value in enumerate(values, start=1):
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": 1.0,
                    "train_accuracy": 0.9,
                    "test_loss": 0.9,
                    "test_accuracy": value / 100,
                    "epoch_seconds": epoch_seconds,
                }
            )
    metrics = {
        "subject": subject,
        "seed": seed,
        "epochs_completed": EPOCHS,
        "best": {"epoch": 1, "test_accuracy": best / 100},
        "last": {"epoch": EPOCHS, "test_accuracy": late / 100},
        "timing": {"total_seconds": 600.0, "epoch_seconds": [epoch_seconds] * EPOCHS},
        "memory": {"max_gpu_bytes": 268_435_456},
    }
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(metrics.get(key), dict):
            metrics[key] = {**metrics[key], **value}
        else:
            metrics[key] = value
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return run_dir


def write_baseline(root: Path, subjects=SUBJECTS, seeds=SEEDS) -> None:
    for subject in subjects:
        for seed in seeds:
            write_run(
                root,
                subject,
                seed,
                best=BASELINE_BEST,
                mid=BASELINE_MID,
                late=BASELINE_LATE[seed],
            )


def write_variant(
    root: Path,
    *,
    best_delta: float = 0.0,
    last_delta: float = 0.0,
    mean_delta: float = 0.0,
    subjects=SUBJECTS,
    seeds=SEEDS,
    extra: dict | None = None,
    epoch_seconds: float = 0.3,
) -> None:
    for subject in subjects:
        for seed in seeds:
            late = BASELINE_LATE[seed] + last_delta
            best = BASELINE_BEST + best_delta
            mean = BASELINE_MEAN[seed] + mean_delta
            write_run(
                root,
                subject,
                seed,
                best=best,
                mid=4 * mean - best - 2 * late,
                late=late,
                extra=variant_extra() if extra is None else extra,
                epoch_seconds=epoch_seconds,
            )


def compare(
    tmp_path: Path,
    *,
    claim: Claim = "accurate",
    stage: Stage = "full",
    extra: dict | None = None,
    epoch_seconds: float = 0.3,
):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline)
    write_variant(variant, extra=extra, epoch_seconds=epoch_seconds)
    return build_comparison(baseline, variant, stage, claim)


def gates_by_code(document: dict) -> dict[str, dict]:
    return {gate["code"]: gate for gate in document["gates"]}


def test_baseline_self_compare_gives_zero_differences_and_fails():
    comparison = build_comparison(RESULTS, RESULTS, "full", "accurate")
    document = comparison.document

    assert document["verdict"]["status"] == "failed"
    assert "不通过" in document["verdict"]["sentence"]
    for name, reading in document["readings"].items():
        assert reading["mean"] == pytest.approx(0.0, abs=1e-12), name
        assert reading["differences"]
        assert all(item["mean"] == pytest.approx(0.0, abs=1e-12) for item in reading["differences"])
    assert len(document["pairs"]) == 27


def test_four_readings_are_recomputed_from_curves():
    comparison = build_comparison(RESULTS, RESULTS, "full", "accurate")
    document = comparison.document

    assert document["self_check"]["runs"] == 54
    assert document["self_check"]["mismatches"] == []
    accuracies = [
        float(row["test_accuracy"])
        for row in csv.DictReader((RESULTS / "S01" / "seed-0" / "curve.csv").open(encoding="utf-8"))
    ]
    readings = curve_readings(accuracies)
    assert readings.best == pytest.approx(max(accuracies) * 100)
    assert readings.best_epoch == accuracies.index(max(accuracies)) + 1
    assert readings.last == pytest.approx(accuracies[-1] * 100)
    assert readings.mean == pytest.approx(sum(accuracies) / len(accuracies) * 100)
    assert readings.plateau == pytest.approx(sum(accuracies[-200:]) / 200 * 100)
    pair = next(item for item in document["pairs"] if item["subject"] == "S01" and item["seed"] == 0)
    assert pair["baseline_best"] == pytest.approx(readings.best)


def test_pooled_sd_matches_the_baseline_noise_floor():
    document = build_comparison(RESULTS, RESULTS, "full", "accurate").document

    assert document["readings"]["best"]["pooled_sd"] == pytest.approx(1.07, abs=0.01)
    assert document["readings"]["last"]["pooled_sd"] == pytest.approx(5.89, abs=0.01)
    assert document["readings"]["mean"]["pooled_sd"] == pytest.approx(1.43, abs=0.01)
    assert document["readings"]["plateau"]["pooled_sd"] == pytest.approx(1.51, abs=0.01)


def test_reading_snapshot_mismatch_is_reported(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline, subjects=["S01"], seeds=[0])
    write_variant(variant, subjects=["S01"], seeds=[0])
    metrics_path = variant / "S01" / "seed-0" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["best"]["test_accuracy"] = 0.5
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    document = build_comparison(baseline, variant, "semi", "accurate").document

    assert document["self_check"]["mismatches"]
    assert "最高点" in document["self_check"]["mismatches"][0]


def test_judgement_sentence_carries_thresholds_and_spec_version(tmp_path):
    comparison = compare(tmp_path)
    sentence = comparison.document["verdict"]["sentence"]

    assert SPEC_VERSION in sentence
    assert SPEC_HASH in sentence
    for threshold in ("b = 0.75", "a = 0.75", "q = 0.60", "X = 20%", "f = 10%"):
        assert threshold in sentence


def test_accurate_claim_passes_with_a_gain_above_b(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline)
    write_variant(variant, best_delta=1.0, last_delta=1.0, mean_delta=1.0)

    document = build_comparison(baseline, variant, "full", "accurate").document

    assert document["readings"]["best"]["mean"] == pytest.approx(1.0)
    assert [gate["code"] for gate in document["gates"]] == ["G1", "G3", "G2"]
    assert [gate["status"] for gate in document["gates"]] == ["pass", "not_applicable", "pass"]
    assert document["verdict"]["status"] == "passed"
    assert "全部门通过" in document["verdict"]["sentence"]


def test_accurate_claim_skips_g3_even_with_large_cross_subject_variance(tmp_path):
    deltas = {
        "S01": 6.0,
        "S02": 6.0,
        "S03": 6.0,
        "S04": 0.0,
        "S05": 0.0,
        "S06": 0.0,
        "S07": 0.0,
        "S08": -3.0,
        "S09": -3.0,
    }
    baseline = tmp_path / "baseline"
    accurate_variant = tmp_path / "accurate"
    lighter_variant = tmp_path / "lighter"
    write_baseline(baseline)
    lighter_extra = variant_extra(parameters=592_179, flops=46_523_760)
    for subject, delta in deltas.items():
        write_variant(accurate_variant, best_delta=delta, subjects=(subject,))
        write_variant(lighter_variant, best_delta=delta, subjects=(subject,), extra=lighter_extra)

    accurate_doc = build_comparison(baseline, accurate_variant, "full", "accurate").document
    lighter_doc = build_comparison(baseline, lighter_variant, "full", "lighter").document

    assert accurate_doc["readings"]["best"]["mean"] == pytest.approx(12.0 / 9.0)
    assert [gate["code"] for gate in accurate_doc["gates"]] == ["G1", "G3", "G2"]
    assert gates_by_code(accurate_doc)["G3"]["status"] == "not_applicable"
    assert accurate_doc["verdict"]["status"] == "passed"
    assert gates_by_code(lighter_doc)["G3"]["status"] == "fail"
    assert lighter_doc["verdict"]["status"] == "failed"
    assert lighter_doc["verdict"]["earliest_failure"] == "G3 非劣"


def test_cheaper_claim_reports_missing_anchors_as_not_applicable(tmp_path):
    comparison = compare(tmp_path, claim="cheaper", extra=variant_extra(gpu_slots=3))
    document = comparison.document

    gate = gates_by_code(document)["G1"]
    assert gate["label"] == "申报量"
    assert gate["status"] == "incomplete"
    assert gate["rows"][0]["value"] == "不适用"
    assert "timing.anchor_seconds" in gate["rows"][0]["note"]
    assert document["timing"]["applicable"] is False
    assert document["timing"]["stat"] is None
    assert document["verdict"]["status"] == "incomplete"
    assert "G1 申报量" in document["verdict"]["unjudged"]
    assert "不适用" in document["timing"]["note"]
    timing_section = comparison.markdown.split("## 计时")[1].split("## ")[0]
    assert "不适用：变体臂没有齐全的锚点字段" in timing_section
    assert "未达标" not in timing_section


def test_cheaper_claim_passes_when_the_anchor_ratio_clears_f(tmp_path):
    document = compare(
        tmp_path,
        claim="cheaper",
        extra=anchored_extra(gpu_slots=3),
        epoch_seconds=ANCHOR_SECONDS * 0.85,
    ).document

    assert document["timing"]["stat"] == pytest.approx(15.0)
    assert document["timing"]["met"] is True
    assert gates_by_code(document)["G1"]["status"] == "pass"
    assert gates_by_code(document)["G1"]["rows"][0]["value"] == "stat = +15.00%"
    assert document["verdict"]["status"] == "passed"


def test_cheaper_claim_fails_when_the_anchor_ratio_is_flat(tmp_path):
    document = compare(
        tmp_path,
        claim="cheaper",
        extra=anchored_extra(gpu_slots=3),
        epoch_seconds=ANCHOR_SECONDS,
    ).document

    assert document["timing"]["stat"] == pytest.approx(0.0)
    assert gates_by_code(document)["G1"]["status"] == "fail"
    assert document["verdict"]["status"] == "failed"
    assert document["verdict"]["earliest_failure"] == "G1 申报量"


def test_timing_block_reports_stat_and_anchor_summary(tmp_path):
    document = compare(
        tmp_path,
        claim="cheaper",
        extra=anchored_extra(interval=50, seconds=0.3),
        epoch_seconds=0.24,
    ).document
    timing = document["timing"]

    assert timing["applicable"] is True
    assert timing["runs"] == 27
    assert timing["stat"] == pytest.approx(20.0)
    assert timing["anchor_epochs"] == list(range(50, EPOCHS + 1, 50))
    assert timing["summary"] == pytest.approx(
        {"count": 8 * 27, "min": 0.3, "median": 0.3, "max": 0.3}
    )
    assert timing["anchor_total_seconds"] == pytest.approx(2.4 * 27)
    assert len(timing["trajectory"]) == 8
    assert timing["trajectory"][0]["epoch"] == 50
    assert timing["trajectory"][0]["median_seconds"] == pytest.approx(0.3)
    assert timing["per_run"][0]["stat"] == pytest.approx(20.0)
    assert timing["per_run"][0]["anchors"] == 8
    markdown = compare(
        tmp_path / "markdown",
        claim="cheaper",
        extra=anchored_extra(),
        epoch_seconds=0.24,
    ).markdown
    assert "stat = +20.00%" in markdown
    assert "锚点轮时长 min / median / max" in markdown
    assert "锚点总耗时" in markdown


def test_lighter_claim_judges_the_measured_reduction(tmp_path):
    passing = compare(
        tmp_path / "passing",
        claim="lighter",
        extra=variant_extra(parameters=592_179, flops=46_523_760),
    ).document
    failing = compare(
        tmp_path / "failing",
        claim="lighter",
        extra=variant_extra(parameters=750_000, flops=60_000_000),
    ).document

    assert gates_by_code(passing)["G1"]["status"] == "pass"
    assert gates_by_code(passing)["G1"]["rows"][0]["value"] == "参数量 +25.00%；FLOPs +25.00%"
    assert passing["verdict"]["status"] == "passed"
    assert "未被检出变差（非劣）" in passing["verdict"]["sentence"]
    assert gates_by_code(failing)["G1"]["status"] == "fail"
    assert failing["verdict"]["status"] == "failed"


def test_reversal_check_uses_q_times_pooled_sd(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline)
    write_variant(variant, best_delta=1.0, last_delta=-2.0, mean_delta=-2.5)

    document = build_comparison(baseline, variant, "full", "accurate").document

    assert document["readings"]["last"]["pooled_sd"] == pytest.approx(6.0)
    assert document["readings"]["last"]["tolerance"] == pytest.approx(3.6)
    assert document["readings"]["last"]["reversed"] is False
    assert document["readings"]["plateau"]["tolerance"] == pytest.approx(3.6)
    assert document["readings"]["plateau"]["reversed"] is False
    assert document["readings"]["mean"]["pooled_sd"] == pytest.approx(3.0)
    assert document["readings"]["mean"]["tolerance"] == pytest.approx(1.8)
    assert document["readings"]["mean"]["reversed"] is True
    assert gates_by_code(document)["G2"]["status"] == "fail"
    assert document["verdict"]["earliest_failure"] == "G2 反转"


def test_reversal_gate_uses_one_sided_threshold_text_and_allows_positive_gain(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline)
    write_variant(variant, best_delta=1.0, last_delta=5.0, mean_delta=5.0)

    comparison = build_comparison(baseline, variant, "full", "accurate")
    document = comparison.document
    g2 = gates_by_code(document)["G2"]

    assert g2["status"] == "pass"
    assert document["verdict"]["status"] == "passed"
    for row in g2["rows"]:
        assert row["threshold"] == "mean(d) ≥ −容差，容差 = q × 合并 SD = 0.6 × SD（不叠 a）"
        assert "≤ +容差" not in row["threshold"]
    assert "mean(d) ≥ −容差，容差 = q × 合并 SD = 0.6 × SD（不叠 a）" in comparison.markdown
    assert "≤ +容差" not in comparison.markdown


def test_non_inferiority_gate_fails_when_the_reading_crashes(tmp_path):
    crashing = tmp_path / "crashing"
    write_baseline(crashing / "baseline")
    write_variant(
        crashing / "variant",
        best_delta=-2.0,
        last_delta=-2.0,
        mean_delta=-2.0,
        extra=variant_extra(gpu_slots=3),
    )

    document = build_comparison(crashing / "baseline", crashing / "variant", "full", "cheaper").document

    assert gates_by_code(document)["G3"]["status"] == "fail"
    assert document["non_inferiority"]["p"] == pytest.approx(1.0)
    assert document["verdict"]["status"] == "failed"
    assert document["verdict"]["earliest_failure"] == "G3 非劣"


def test_partial_slot_occupancy_excludes_from_judgement(tmp_path):
    document = compare(tmp_path, extra=variant_extra(gpu_slots=3, exclusive_window=False)).document

    assert document["environment"]["eligible"] is False
    assert document["environment"]["within"] is None
    assert document["environment"]["sampling"] == []
    assert "gpu_slots" in document["environment"]["reason"]
    assert "exclusive_window" in document["environment"]["reason"]
    assert document["verdict"]["status"] == "excluded"
    assert "不进入判定" in document["verdict"]["sentence"]


def test_memory_over_the_limit_excludes_from_judgement(tmp_path):
    document = compare(tmp_path, extra=variant_extra(gpu_bytes=4 * 2**30)).document

    assert document["environment"]["within"] is False
    assert document["environment"]["eligible"] is False
    assert "3 GB" in document["environment"]["reason"]
    assert document["verdict"]["status"] == "excluded"


def test_concurrent_seconds_over_limit_are_recorded_without_excluding(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline)
    write_variant(
        variant,
        best_delta=1.0,
        last_delta=1.0,
        mean_delta=1.0,
        extra=variant_extra(gpu_slots=1, seconds=3500.0),
    )
    comparison = build_comparison(baseline, variant, "full", "accurate")
    document = comparison.document

    assert document["environment"]["eligible"] is True
    assert document["environment"]["within"] is True
    assert document["environment"]["max_total_seconds"] == pytest.approx(3500.0)
    assert document["environment"]["max_exclusive_total_seconds"] is None
    assert document["verdict"]["status"] == "passed"
    env_section = comparison.markdown.split("## 环境极限")[1].split("## ")[0]
    assert "| 单次训练时长 | 3500.0 s（并发，仅记录） | ≤ 2820 s（仅整卡独占） | 仅记录（并发不判超限） |" in env_section


def test_mixed_sampling_checks_exclusive_seconds_and_all_gpu_memory(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline, subjects=PILOT_SUBJECTS, seeds=[0])
    write_variant(
        variant,
        subjects=[PILOT_SUBJECTS[0]],
        seeds=[0],
        extra=variant_extra(gpu_slots=1, seconds=3500.0),
    )
    write_variant(
        variant,
        subjects=PILOT_SUBJECTS[1:],
        seeds=[0],
        extra=variant_extra(gpu_slots=3, seconds=1500.0),
    )
    passing = build_comparison(baseline, variant, "pilot", "accurate").document

    assert passing["environment"]["eligible"] is True
    assert passing["environment"]["within"] is True
    assert passing["environment"]["max_exclusive_total_seconds"] == pytest.approx(1500.0)
    assert passing["pilot"]["passed"] is True

    write_variant(
        variant,
        subjects=[PILOT_SUBJECTS[0]],
        seeds=[0],
        extra=variant_extra(gpu_slots=1, gpu_bytes=4 * 2**30, seconds=1000.0),
    )
    memory_exceeded = build_comparison(baseline, variant, "pilot", "accurate").document
    assert memory_exceeded["environment"]["eligible"] is False
    assert memory_exceeded["environment"]["within"] is False
    assert memory_exceeded["verdict"]["status"] == "excluded"

    write_variant(
        variant,
        subjects=[PILOT_SUBJECTS[0]],
        seeds=[0],
        extra=variant_extra(gpu_slots=1, seconds=1000.0),
    )
    write_variant(
        variant,
        subjects=PILOT_SUBJECTS[1:],
        seeds=[0],
        extra=variant_extra(gpu_slots=3, seconds=3000.0),
    )
    exclusive_exceeded = build_comparison(baseline, variant, "pilot", "accurate").document
    assert exclusive_exceeded["environment"]["eligible"] is False
    assert exclusive_exceeded["environment"]["within"] is False
    assert exclusive_exceeded["verdict"]["status"] == "excluded"


def test_excluded_comparison_still_writes_both_files(tmp_path):
    comparison = compare(tmp_path, extra=variant_extra(gpu_slots=3, exclusive_window=False))
    out = tmp_path / "out" / "compare.md"

    markdown_path, document_path = write_comparison(comparison, out)

    assert markdown_path.is_file() and document_path.is_file()
    assert document_path.name == "compare.json"
    document = json.loads(document_path.read_text(encoding="utf-8"))
    assert document["verdict"]["status"] == "excluded"


def test_ledger_check_compares_declared_and_measured(tmp_path):
    document = compare(tmp_path, claim="lighter").document

    assert document["ledger"]["computable"] is True
    rows = {row["key"]: row for row in document["ledger"]["rows"]}
    assert rows["parameters"]["exact"] is True
    assert rows["flops"]["exact"] is True
    assert rows["seconds"]["estimated"] == pytest.approx(600.0)
    assert rows["seconds"]["measured"] == pytest.approx(600.0)
    assert rows["seconds"]["exact"] is None


def test_ledger_check_reports_cannot_compute_without_an_estimate(tmp_path):
    document = compare(tmp_path, extra={**variant_extra(), "config": {"ledger": None}}).document

    assert document["ledger"]["computable"] is False
    assert "算不了账本校验" in document["ledger"]["reason"]
    assert document["ledger"]["rows"][0]["exact"] is None


def test_pilot_block_reports_five_criteria_and_machine_readable_json(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline, subjects=PILOT_SUBJECTS, seeds=[0])
    write_variant(variant, subjects=PILOT_SUBJECTS, seeds=[0])
    comparison = build_comparison(baseline, variant, "pilot", "accurate")
    out = tmp_path / "compare.md"

    markdown_path, document_path = write_comparison(comparison, out)

    document = json.loads(document_path.read_text(encoding="utf-8"))
    rows = document["pilot"]["rows"]
    assert [row["criterion"] for row in rows] == [
        "跑通",
        "账本一致",
        "环境极限",
        "读数不崩",
        "更省专有（锚点比值）",
    ]
    assert all("met" in row and "value" in row for row in rows)
    assert rows[0]["met"] is True
    assert rows[1]["met"] is True
    assert rows[2]["met"] is True
    assert rows[4]["applicable"] is False
    assert document["pilot"]["passed"] is True
    assert "## 工程判据（Pilot）" in markdown_path.read_text(encoding="utf-8")


def test_exclusive_window_with_three_slots_judges_the_pilot(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline, subjects=PILOT_SUBJECTS, seeds=[0])
    write_variant(variant, subjects=PILOT_SUBJECTS, seeds=[0], extra=variant_extra(gpu_slots=3))

    comparison = build_comparison(baseline, variant, "pilot", "accurate")

    environment = comparison.document["environment"]
    assert environment["eligible"] is True
    assert environment["within"] is True
    assert environment["gpu_slots"] == [3]
    assert environment["exclusive_window"] == [True]
    assert environment["sampling"] == ["exclusive_window"]
    rows = comparison.document["pilot"]["rows"]
    assert rows[2]["met"] is True
    assert comparison.document["pilot"]["passed"] is True
    assert "整卡独占窗口" in comparison.markdown


def test_pilot_saving_criterion_judges_the_anchor_ratio(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline, subjects=PILOT_SUBJECTS, seeds=[0])
    write_variant(
        variant,
        subjects=PILOT_SUBJECTS,
        seeds=[0],
        extra=anchored_extra(gpu_slots=3),
        epoch_seconds=ANCHOR_SECONDS * 0.8,
    )
    document = build_comparison(baseline, variant, "pilot", "cheaper").document

    row = document["pilot"]["rows"][4]
    assert row["applicable"] is True
    assert row["met"] is True
    assert "stat = +20.00%" in row["value"]
    assert document["pilot"]["passed"] is True
    assert gates_by_code(document)["G1"]["status"] == "pass"


def test_pilot_saving_criterion_ignores_total_seconds_deviation(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline, subjects=PILOT_SUBJECTS, seeds=[0])
    extra = anchored_extra(gpu_slots=3)
    extra["timing"]["total_seconds"] = 300.0
    write_variant(
        variant,
        subjects=PILOT_SUBJECTS,
        seeds=[0],
        extra=extra,
        epoch_seconds=ANCHOR_SECONDS * 0.8,
    )
    document = build_comparison(baseline, variant, "pilot", "cheaper").document

    row = document["pilot"]["rows"][4]
    assert row["applicable"] is True
    assert row["met"] is True
    assert row["threshold"] == "stat ≥ f = 10%"
    assert "stat = +20.00%" in row["value"]
    assert "-50.00%" in row["value"]
    assert document["pilot"]["passed"] is True


def test_pilot_saving_criterion_is_unjudged_without_anchors(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline, subjects=PILOT_SUBJECTS, seeds=[0])
    write_variant(variant, subjects=PILOT_SUBJECTS, seeds=[0], extra=variant_extra(gpu_slots=3))
    document = build_comparison(baseline, variant, "pilot", "cheaper").document

    row = document["pilot"]["rows"][4]
    assert row["applicable"] is True
    assert row["met"] is None
    assert row["value"] == "不适用"
    assert document["pilot"]["passed"] is None


def test_semi_stage_judges_the_crash_line_for_lighter(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline, seeds=[0])
    write_variant(variant, seeds=[0], best_delta=-1.0, last_delta=-1.0, mean_delta=-1.0)

    document = build_comparison(baseline, variant, "semi", "lighter").document

    gate = gates_by_code(document)["G1"]
    assert gate["label"] == "初筛"
    assert gate["status"] == "pass"
    assert "-1.50" in gate["rows"][0]["threshold"]


def test_missing_stage_pairs_leave_the_verdict_incomplete(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline, seeds=[0])
    write_variant(variant, seeds=[0])

    document = build_comparison(baseline, variant, "full", "accurate").document

    assert document["verdict"]["status"] == "incomplete"
    assert len(document["verdict"]["missing_pairs"]) == 18


def test_arms_without_shared_runs_are_rejected(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline, subjects=["S01"], seeds=[0])
    write_variant(variant, subjects=["S02"], seeds=[0])

    with pytest.raises(CompareError, match="没有可配对的运行"):
        build_comparison(baseline, variant, "semi", "accurate")


def test_cli_compare_prints_markdown_and_writes_json(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline)
    write_variant(variant)
    out = tmp_path / "compare.md"
    stream = io.StringIO()

    code = main(
        [
            "compare",
            "--baseline",
            str(baseline),
            "--variant",
            str(variant),
            "--stage",
            "full",
            "--out",
            str(out),
        ],
        stream,
    )

    assert code == 0
    text = stream.getvalue()
    assert "## 配对表" in text and "## 账本校验" in text
    assert out.is_file() and out.with_suffix(".json").is_file()


def _register_stub_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, claim: str
) -> None:
    variants_dir = tmp_path / "variants"
    variants_dir.mkdir(exist_ok=True)
    (variants_dir / f"{name}.py").write_text(
        f'NAME = "{name}"\n'
        'STATUS = "active"\n'
        f'CLAIM = "{claim}"\n'
        'CONFIGS = {"default": {}}\n\n\n'
        "def build(config):\n"
        "    return None\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("EEGCONFORMER_VARIANTS_DIR", str(variants_dir))


def test_compare_reads_the_claim_from_the_variant_when_it_is_omitted(tmp_path, monkeypatch):
    _register_stub_variant(tmp_path, monkeypatch, "layer-cut-1", "lighter")
    baseline = tmp_path / "baseline"
    variant = tmp_path / "layer-cut-1"
    write_baseline(baseline)
    write_variant(variant)
    out = tmp_path / "compare.md"

    code = main(
        [
            "compare",
            "--baseline",
            str(baseline),
            "--variant",
            str(variant),
            "--stage",
            "full",
            "--out",
            str(out),
        ]
    )

    assert code == 0
    document = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert document["claim"] == "lighter"
    assert document["claim_label"] == "更轻"


def test_an_explicit_claim_overrides_the_variant_declaration(tmp_path, monkeypatch):
    _register_stub_variant(tmp_path, monkeypatch, "layer-cut-1", "lighter")
    baseline = tmp_path / "baseline"
    variant = tmp_path / "layer-cut-1"
    write_baseline(baseline)
    write_variant(variant)
    out = tmp_path / "compare.md"

    code = main(
        [
            "compare",
            "--baseline",
            str(baseline),
            "--variant",
            str(variant),
            "--stage",
            "full",
            "--claim",
            "accurate",
            "--out",
            str(out),
        ]
    )

    assert code == 0
    document = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert document["claim"] == "accurate"


def test_cli_compare_reports_a_missing_arm(tmp_path):
    stream = io.StringIO()

    code = main(
        [
            "compare",
            "--baseline",
            str(tmp_path / "baseline"),
            "--variant",
            str(tmp_path / "variant"),
            "--stage",
            "full",
        ],
        stream,
    )

    assert code == 1
    assert "没有可配对的运行" in stream.getvalue()


def anchored_memory_extra(
    *,
    variant_peak: int | None,
    anchor_peak: int,
    anchor_gpu_bytes: int = 12_633_592,
    gpu_slots: int = 3,
) -> dict:
    extra = anchored_extra(gpu_slots=gpu_slots)
    memory = {
        "max_gpu_bytes": anchor_peak if variant_peak is None else max(variant_peak, anchor_peak),
        "anchor_peak_bytes": anchor_peak,
        "anchor_gpu_bytes": anchor_gpu_bytes,
    }
    if variant_peak is not None:
        memory["variant_peak_bytes"] = variant_peak
    extra["memory"] = {**extra["memory"], **memory}
    return extra


def test_the_anchor_epoch_peak_is_not_charged_to_the_variant(tmp_path):
    variant_peak = 200 * 2**20
    extra = anchored_memory_extra(variant_peak=variant_peak, anchor_peak=500 * 2**20)

    comparison = compare(tmp_path, claim="cheaper", extra=extra)

    assert comparison.document["environment"]["max_gpu_bytes"] == variant_peak
    assert comparison.document["ledger"]["measured"]["memory_bytes"] == variant_peak
    assert "| 显存峰值（扣除锚点） | 200.0 MiB |" in comparison.markdown


def test_a_lighter_variant_is_not_overestimated_when_its_activation_is_below_the_anchor(tmp_path):
    extra = anchored_memory_extra(variant_peak=100 * 2**20, anchor_peak=3_758_096_384)

    document = compare(tmp_path, claim="cheaper", extra=extra).document

    assert document["environment"]["max_gpu_bytes"] == 104_857_600
    assert document["environment"]["within"] is True


def test_metrics_without_a_variant_peak_keep_the_global_peak_minus_the_anchor(tmp_path):
    extra = anchored_memory_extra(variant_peak=None, anchor_peak=268_435_456)


    document = compare(tmp_path, claim="cheaper", extra=extra).document

    assert document["environment"]["max_gpu_bytes"] == 255_801_864


def test_student_t_survival_matches_known_values():
    assert student_t_survival(2.306, 8) == pytest.approx(0.025, abs=1e-5)
    assert student_t_survival(1.86, 8) == pytest.approx(0.05, abs=1e-4)
    assert student_t_survival(3.355, 8) == pytest.approx(0.005, abs=1e-5)
    assert student_t_survival(0.0, 8) == pytest.approx(0.5)
    assert student_t_survival(-1.0, 8) == pytest.approx(1 - student_t_survival(1.0, 8))


def anchored_without_epoch_seconds() -> dict:
    extra = anchored_extra()
    timing = {key: value for key, value in extra["timing"].items() if key != "epoch_seconds"}
    return {**extra, "timing": timing}


def test_anchors_without_a_computable_stat_are_undecidable(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline)
    write_variant(variant, extra=anchored_without_epoch_seconds())
    for subject in SUBJECTS:
        for seed in SEEDS:
            path = variant / subject / f"seed-{seed}" / "metrics.json"
            metrics = json.loads(path.read_text(encoding="utf-8"))
            metrics["timing"].pop("epoch_seconds", None)
            path.write_text(json.dumps(metrics), encoding="utf-8")

    document = build_comparison(baseline, variant, "full", "cheaper").document
    gate = gates_by_code(document)["G1"]

    assert document["timing"]["applicable"] is True
    assert document["timing"]["stat"] is None
    assert gate["status"] == "incomplete"
    assert gate["rows"][0]["value"] == UNDECIDABLE
    assert gate["rows"][0]["note"] == ANCHOR_STAT_UNKNOWN


def test_two_slots_marked_exclusive_do_not_count_as_an_exclusive_window(tmp_path):
    document = compare(
        tmp_path, extra=variant_extra(gpu_slots=2, exclusive_window=True)
    ).document

    assert document["environment"]["eligible"] is False
    assert document["environment"]["sampling"] == []
    assert "exclusive_window" in document["environment"]["reason"]


def test_a_cheaper_claim_that_did_not_get_the_whole_card_is_warned_about(tmp_path):
    comparison = compare(
        tmp_path,
        claim="cheaper",
        extra=anchored_extra(gpu_slots=1),
    )

    assert "warning" in comparison.document["timing"]
    assert "整卡独占" in comparison.document["timing"]["warning"]
    assert "不能当成节省" in comparison.markdown


def test_cheaper_claim_with_non_exclusive_runs_is_excluded(tmp_path):
    comparison = compare(
        tmp_path,
        claim="cheaper",
        extra=anchored_extra(gpu_slots=1),
    )
    document = comparison.document

    assert document["environment"]["eligible"] is False
    assert document["environment"]["within"] is False
    assert "整卡独占窗口" in document["environment"]["reason"]
    assert document["verdict"]["status"] == "excluded"


def test_semi_stage_only_judges_the_declared_amount(tmp_path):
    baseline = tmp_path / "baseline"
    variant = tmp_path / "variant"
    write_baseline(baseline)
    write_variant(variant, best_delta=-1.0, last_delta=-1.0, mean_delta=-1.0)

    semi = build_comparison(baseline, variant, "semi", "lighter").document
    full = build_comparison(baseline, variant, "full", "lighter").document

    assert gates_by_code(semi)["G1"]["status"] == "pass"
    assert gates_by_code(semi)["G3"]["status"] == "fail"
    assert semi["verdict"]["status"] == "passed"
    assert "只判 G1" in semi["verdict"]["sentence"]
    assert gates_by_code(full)["G3"]["status"] == "fail"
    assert full["verdict"]["status"] == "failed"
    assert full["verdict"]["earliest_failure"] == "G1 申报量"
