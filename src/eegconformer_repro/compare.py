import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from eegconformer_repro.bciciv2a import SUBJECTS
from eegconformer_repro.frozen import PILOT_SUBJECTS
from eegconformer_repro.model import PAPER_PARAMETER_TOTAL
from eegconformer_repro.results import read_curve
from eegconformer_repro.spec import SPEC_VERSION, spec_commit
from eegconformer_repro.train import CURVE_FILE, METRICS_FILE
from eegconformer_repro.variants import (
    DEFAULT_CLAIM,
    Claim,
    discover,
    resolve_variant,
)

ReadingName = Literal["best", "last", "mean", "plateau"]
Stage = Literal["pilot", "semi", "full"]
Sampling = Literal["gpu_slots", "exclusive_window"]
GateStatus = Literal["pass", "fail", "incomplete", "not_applicable"]
VerdictStatus = Literal["passed", "failed", "incomplete", "excluded"]

COMPARE_MARKDOWN = "compare.md"
PLATEAU_EPOCHS = 200
SEEDS = (0, 1, 2)
STAGES = ("pilot", "semi", "full")
STAGE_LABELS = {"pilot": "Pilot", "semi": "半全量", "full": "全量"}
CLAIM_LABELS: dict[Claim, str] = {"accurate": "更准", "lighter": "更轻", "cheaper": "更省"}
SAMPLING_LABELS: dict[Sampling, str] = {
    "gpu_slots": "gpu_slots == 1",
    "exclusive_window": "整卡独占窗口",
}
READING_NAMES: tuple[ReadingName, ...] = ("best", "last", "mean", "plateau")
READING_LABELS = {"best": "最高点", "last": "末轮", "mean": "逐轮平均", "plateau": "平台读数"}
MAIN_READING: ReadingName = "best"
SECONDARY_READINGS: tuple[ReadingName, ...] = ("last", "mean", "plateau")
LEDGER_KEYS = ("parameters", "flops", "memory_bytes", "seconds")
LEDGER_LABELS = {
    "parameters": "参数量",
    "flops": "FLOPs",
    "memory_bytes": "显存峰值",
    "seconds": "单次训练总时长",
}
EXACT_LEDGER_KEYS = ("parameters", "flops")
ANCHOR_FIELDS = (
    "anchor_epochs",
    "anchor_seconds",
    "anchor_total_seconds",
    "anchor_config",
)
B = 0.75
A = 0.75
Q = 0.6
F = 10.0
X = 20.0
B_SEMI_ACCURATE = 0.75
B_SEMI_CHEAP = -1.5
CRASH_LINE = B_SEMI_CHEAP
SIGNIFICANCE = 0.05
GPU_SLOTS = 3
GPU_LIMIT_BYTES = 3 * 2**30
SECONDS_LIMIT = 2820.0
BASELINE_PARAMETERS = PAPER_PARAMETER_TOTAL
BASELINE_FLOPS = 62_031_680
VERDICT_LABELS = {
    "passed": "通过",
    "failed": "不通过",
    "incomplete": "不完整",
    "excluded": "不进入判定",
}
GATE_STATUS_LABELS = {
    "pass": "通过",
    "fail": "未通过",
    "incomplete": "未判",
    "not_applicable": "不适用",
}
UNDECIDABLE = "无法判定"
ANCHOR_STAT_UNKNOWN = "锚点齐但算不出 stat"
THRESHOLD_TEXT = f"b = {B:.2f}、a = {A:.2f}、q = {Q:.2f}、X = {X:.0f}%、f = {F:.0f}%"
ACCURACY_TOLERANCE = 1e-9


class CompareError(ValueError):
    pass


@dataclass(frozen=True)
class Readings:
    best: float
    best_epoch: int
    last: float
    mean: float
    plateau: float

    def value(self, name: ReadingName) -> float:
        if name == "best":
            return self.best
        if name == "last":
            return self.last
        if name == "mean":
            return self.mean
        return self.plateau


@dataclass(frozen=True)
class Measured:
    parameters: int | None
    flops: int | None
    gpu_bytes: int | None
    total_seconds: float | None
    epochs: int | None
    gpu_slots: int | None
    exclusive_window: bool | None
    ledger: dict | None
    spec_version: str | None
    spec_commit: str | None
    epoch_seconds: tuple[float, ...]
    anchor_epochs: tuple[int, ...]
    anchor_seconds: tuple[float, ...]
    anchor_total_seconds: float | None
    anchor_config: dict | None


@dataclass(frozen=True)
class ArmRun:
    subject: str
    seed: int
    readings: Readings
    recorded_best: float | None
    recorded_best_epoch: int | None
    recorded_last: float | None
    measured: Measured
    metrics: dict


@dataclass(frozen=True)
class Difference:
    subject: str
    seeds: tuple[int, ...]
    mean: float


@dataclass(frozen=True)
class ReadingComparison:
    name: ReadingName
    differences: tuple[Difference, ...]
    mean: float | None
    sd: float | None
    pooled_sd: float | None
    tolerance: float | None
    reversed: bool | None


@dataclass(frozen=True)
class NonInferiority:
    mean: float | None
    sd: float | None
    n: int
    t: float | None
    p: float | None
    passed: bool | None


@dataclass(frozen=True)
class Totals:
    parameters: int | None
    flops: int | None
    gpu_bytes: int | None
    total_seconds: float | None
    note: str


@dataclass(frozen=True)
class GateRow:
    label: str
    status: GateStatus
    value: str
    threshold: str
    note: str
    numbers: tuple[float, ...] = ()


@dataclass(frozen=True)
class Gate:
    code: str
    label: str
    status: GateStatus
    rows: tuple[GateRow, ...]


@dataclass(frozen=True)
class Verdict:
    status: VerdictStatus
    sentence: str
    earliest_failure: str | None
    unjudged: tuple[str, ...]


@dataclass(frozen=True)
class Comparison:
    document: dict
    markdown: str


def curve_readings(accuracies: Sequence[float]) -> Readings:
    if not accuracies:
        raise CompareError("curve.csv 没有数据行，无法现算读数")
    points = [accuracy * 100 for accuracy in accuracies]
    best_index = 0
    for index, value in enumerate(points):
        if value > points[best_index]:
            best_index = index
    return Readings(
        best=points[best_index],
        best_epoch=best_index + 1,
        last=points[-1],
        mean=float(np.mean(points)),
        plateau=float(np.mean(points[-PLATEAU_EPOCHS:])),
    )


def collect_arm(root: Path) -> dict[tuple[str, int], ArmRun]:
    runs = {}
    for subject in SUBJECTS:
        for seed in SEEDS:
            run_dir = root / subject / f"seed-{seed}"
            curve_file = run_dir / CURVE_FILE
            if not curve_file.is_file():
                continue
            metrics_file = run_dir / METRICS_FILE
            if not metrics_file.is_file():
                raise CompareError(f"{run_dir} 有 {CURVE_FILE} 却没有 {METRICS_FILE}，读数无法自检")
            try:
                metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise CompareError(f"{metrics_file} 读不了：{error}") from error
            runs[(subject, seed)] = _arm_run(subject, seed, curve_file, metrics)
    return runs


@dataclass(frozen=True)
class Arms:
    baseline: dict[tuple[str, int], ArmRun]
    variant: dict[tuple[str, int], ArmRun]
    pairs: tuple[tuple[str, int], ...]


def collect_arms(baseline_root: Path, variant_root: Path) -> Arms:
    baseline = collect_arm(baseline_root)
    variant = collect_arm(variant_root)
    pairs = tuple(key for key in sorted(baseline) if key in variant)
    if not pairs:
        raise CompareError(
            f"{baseline_root} 与 {variant_root} 没有可配对的运行（同受试者同种子），无法现算配对差"
        )
    return Arms(baseline=baseline, variant=variant, pairs=pairs)


def expected_pairs(stage: Stage) -> tuple[tuple[str, int], ...]:
    if stage == "pilot":
        return tuple((subject, 0) for subject in PILOT_SUBJECTS)
    if stage == "semi":
        return tuple((subject, 0) for subject in SUBJECTS)
    return tuple((subject, seed) for subject in SUBJECTS for seed in SEEDS)


def claim_for(variant_root: Path, requested: Claim | None) -> Claim:
    if requested is not None:
        return requested
    slug = Path(variant_root).name
    if slug not in discover():
        return DEFAULT_CLAIM
    return resolve_variant(slug).claim


def build_comparison(
    baseline_root: Path,
    variant_root: Path,
    stage: Stage,
    claim: Claim,
    arms: Arms | None = None,
) -> Comparison:
    collected = collect_arms(baseline_root, variant_root) if arms is None else arms
    baseline = collected.baseline
    variant = collected.variant
    pairs = collected.pairs
    readings = {name: _reading_comparison(name, pairs, baseline, variant) for name in READING_NAMES}
    main = readings[MAIN_READING]
    non_inferiority = _non_inferiority(main)
    environment = _environment(variant, claim)
    totals = _totals(variant)
    ledger = _ledger(variant, totals)
    timing = _timing(variant)
    if claim == "cheaper":
        not_exclusive = [
            key
            for key, run in sorted(variant.items())
            if run.measured.exclusive_window is not True
        ]
        if not_exclusive:
            first = "/".join(str(part) for part in not_exclusive[0])
            timing["warning"] = (
                f"claim = 更省，但有 {len(not_exclusive)} / {len(variant)} 次运行不在整卡独占窗口"
                f"（例如 {first}）：stat 的乘性假设不成立，这个读数不能当成节省"
            )
    spec_version, spec_hash = _spec(variant)
    missing = tuple(pair for pair in expected_pairs(stage) if pair not in pairs)
    gates = _gates(claim, stage, readings, non_inferiority, ledger, timing)
    verdict = _verdict(claim, stage, gates, environment, missing, spec_version, spec_hash)
    pilot = (
        _pilot(claim, stage, pairs, missing, ledger, environment, main, timing)
        if stage == "pilot"
        else None
    )
    document = {
        "baseline": baseline_root.as_posix(),
        "variant": variant_root.as_posix(),
        "stage": stage,
        "stage_label": STAGE_LABELS[stage],
        "claim": claim,
        "claim_label": CLAIM_LABELS[claim],
        "unit": "点（百分点）",
        "spec_version": spec_version,
        "spec_commit": spec_hash,
        "thresholds": {
            "b": B,
            "a": A,
            "q": Q,
            "X_percent": X,
            "f_percent": F,
            "b_semi_accurate": B_SEMI_ACCURATE,
            "b_semi_cheap": B_SEMI_CHEAP,
            "crash_line": CRASH_LINE,
            "significance": SIGNIFICANCE,
            "gpu_limit_bytes": GPU_LIMIT_BYTES,
            "seconds_limit": SECONDS_LIMIT,
            "baseline_parameters": BASELINE_PARAMETERS,
            "baseline_flops": BASELINE_FLOPS,
        },
        "pairs": _pair_documents(pairs, baseline, variant),
        "subjects": _subject_documents(pairs, baseline, variant, readings),
        "readings": {
            name: {
                "label": READING_LABELS[name],
                "subjects": len(reading.differences),
                "mean": reading.mean,
                "sd": reading.sd,
                "pooled_sd": reading.pooled_sd,
                "tolerance": reading.tolerance,
                "reversed": reading.reversed,
                "differences": [
                    {"subject": item.subject, "seeds": list(item.seeds), "mean": item.mean}
                    for item in reading.differences
                ],
            }
            for name, reading in readings.items()
        },
        "non_inferiority": {
            "mean": non_inferiority.mean,
            "sd": non_inferiority.sd,
            "n": non_inferiority.n,
            "t": non_inferiority.t,
            "p": non_inferiority.p,
            "passed": non_inferiority.passed,
            "a": A,
        },
        "gates": [
            {
                "code": gate.code,
                "label": gate.label,
                "status": gate.status,
                "rows": [
                    {
                        "label": row.label,
                        "status": row.status,
                        "value": row.value,
                        "threshold": row.threshold,
                        "note": row.note,
                        "numbers": list(row.numbers),
                    }
                    for row in gate.rows
                ],
            }
            for gate in gates
        ],
        "verdict": {
            "status": verdict.status,
            "label": VERDICT_LABELS[verdict.status],
            "sentence": verdict.sentence,
            "earliest_failure": verdict.earliest_failure,
            "unjudged": list(verdict.unjudged),
            "missing_pairs": [f"{subject}/seed-{seed}" for subject, seed in missing],
        },
        "environment": environment,
        "timing": timing,
        "ledger": ledger,
        "self_check": _self_check(pairs, baseline, variant),
        "pilot": pilot,
    }
    return Comparison(document=document, markdown=_markdown(document))


def write_comparison(comparison: Comparison, path: Path) -> tuple[Path, Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(comparison.markdown, encoding="utf-8")
    document_path = path.with_suffix(".json")
    document_path.write_text(
        json.dumps(comparison.document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path, document_path


def student_t_survival(t: float, degrees: int) -> float:
    if t == 0.0:
        return 0.5
    if t < 0:
        return 1.0 - student_t_survival(-t, degrees)
    return 0.5 * _regularized_incomplete_beta(degrees / 2, 0.5, degrees / (degrees + t * t))


def _arm_run(subject: str, seed: int, curve_file: Path, metrics: dict) -> ArmRun:
    curve = read_curve(curve_file)
    return ArmRun(
        subject=subject,
        seed=seed,
        readings=curve_readings(curve.test_accuracy),
        recorded_best=number(nested(metrics, ("best", "test_accuracy"))),
        recorded_best_epoch=integer(nested(metrics, ("best", "epoch"))),
        recorded_last=number(nested(metrics, ("last", "test_accuracy"))),
        measured=_measured(metrics),
        metrics=metrics,
    )


def _measured(metrics: dict) -> Measured:
    gpu_bytes = integer(nested(metrics, ("memory", "max_gpu_bytes")))
    anchor_bytes = integer(nested(metrics, ("memory", "anchor_gpu_bytes"))) or 0
    variant_peak = integer(nested(metrics, ("memory", "variant_peak_bytes")))
    exclusive = nested(metrics, ("timing", "exclusive_window"))
    return Measured(
        parameters=integer(nested(metrics, ("parameters", "total"))),
        flops=integer(nested(metrics, ("flops", "per_window"))),
        gpu_bytes=(
            variant_peak
            if variant_peak is not None
            else (None if gpu_bytes is None else gpu_bytes - anchor_bytes)
        ),
        total_seconds=number(nested(metrics, ("timing", "total_seconds"))),
        epochs=integer(nested(metrics, ("epochs_completed",))),
        gpu_slots=integer(nested(metrics, ("timing", "gpu_slots"))),
        exclusive_window=exclusive if isinstance(exclusive, bool) else None,
        ledger=_ledger_of(metrics),
        spec_version=text(nested(metrics, ("spec_version",))),
        spec_commit=text(nested(metrics, ("spec_commit",))),
        epoch_seconds=tuple(_numbers(nested(metrics, ("timing", "epoch_seconds")))),
        anchor_epochs=tuple(_integers(nested(metrics, ("timing", "anchor_epochs")))),
        anchor_seconds=tuple(_numbers(nested(metrics, ("timing", "anchor_seconds")))),
        anchor_total_seconds=number(nested(metrics, ("timing", "anchor_total_seconds"))),
        anchor_config=_mapping(nested(metrics, ("timing", "anchor_config"))),
    )


def anchored(measured: Measured) -> bool:
    return (
        bool(measured.anchor_epochs)
        and bool(measured.anchor_seconds)
        and measured.anchor_total_seconds is not None
        and measured.anchor_config is not None
    )


def _mapping(value: object) -> dict | None:
    return value if isinstance(value, dict) else None


def saving_reached(stat: float | None) -> bool | None:
    return None if stat is None else stat >= F


def _ledger_of(metrics: dict) -> dict | None:
    ledger = nested(metrics, ("config", "ledger"))
    return ledger if isinstance(ledger, dict) else None


def _reading_comparison(
    name: ReadingName,
    pairs: tuple[tuple[str, int], ...],
    baseline: dict[tuple[str, int], ArmRun],
    variant: dict[tuple[str, int], ArmRun],
) -> ReadingComparison:
    grouped: dict[str, list[tuple[int, float]]] = {}
    for subject, seed in pairs:
        variant_reading = variant[(subject, seed)].readings.value(name)
        baseline_reading = baseline[(subject, seed)].readings.value(name)
        grouped.setdefault(subject, []).append((seed, variant_reading - baseline_reading))
    differences = tuple(
        Difference(
            subject=subject,
            seeds=tuple(seed for seed, _ in items),
            mean=float(np.mean([difference for _, difference in items])),
        )
        for subject, items in sorted(grouped.items(), key=lambda item: SUBJECTS.index(item[0]))
    )
    values = [difference.mean for difference in differences]
    mean = float(np.mean(values)) if values else None
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
    pooled = _pooled_sd(name, baseline)
    tolerance = None if pooled is None else Q * pooled
    reversed = None if tolerance is None or mean is None else bool(mean < -tolerance)
    return ReadingComparison(
        name=name,
        differences=differences,
        mean=mean,
        sd=sd,
        pooled_sd=pooled,
        tolerance=tolerance,
        reversed=reversed,
    )


def _pooled_sd(name: ReadingName, runs: dict[tuple[str, int], ArmRun]) -> float | None:
    grouped: dict[str, list[float]] = {}
    for (subject, _seed), run in runs.items():
        grouped.setdefault(subject, []).append(run.readings.value(name))
    numerator = 0.0
    denominator = 0
    for values in grouped.values():
        if len(values) < 2:
            continue
        centre = float(np.mean(values))
        numerator += float(sum((value - centre) ** 2 for value in values))
        denominator += len(values) - 1
    if denominator == 0:
        return None
    return math.sqrt(numerator / denominator)


def _non_inferiority(reading: ReadingComparison) -> NonInferiority:
    mean = reading.mean
    sd = reading.sd
    n = len(reading.differences)
    if mean is None or sd is None or n < 2:
        return NonInferiority(mean=mean, sd=sd, n=n, t=None, p=None, passed=None)
    if sd == 0.0:
        passed = mean > -A
        return NonInferiority(
            mean=mean, sd=sd, n=n, t=None, p=0.0 if passed else 1.0, passed=passed
        )
    t = (mean + A) / (sd / math.sqrt(n))
    p = student_t_survival(t, n - 1)
    return NonInferiority(mean=mean, sd=sd, n=n, t=t, p=p, passed=p < SIGNIFICANCE)


def _totals(variant: dict[tuple[str, int], ArmRun]) -> Totals:
    runs = list(variant.values())
    parameters = _shared([run.measured.parameters for run in runs])
    flops = _shared([run.measured.flops for run in runs])
    gpu = [run.measured.gpu_bytes for run in runs if run.measured.gpu_bytes is not None]
    seconds = [run.measured.total_seconds for run in runs if run.measured.total_seconds is not None]
    notes = []
    if len(set(parameters)) > 1:
        notes.append(f"参数量在各运行间不一致：{', '.join(str(value) for value in parameters)}")
    if len(set(flops)) > 1:
        notes.append(f"FLOPs 在各运行间不一致：{', '.join(str(value) for value in flops)}")
    return Totals(
        parameters=parameters[0] if parameters else None,
        flops=flops[0] if flops else None,
        gpu_bytes=max(gpu) if gpu else None,
        total_seconds=max(seconds) if seconds else None,
        note="；".join(notes),
    )


def _shared(values: list[int | None]) -> list[int]:
    return sorted({value for value in values if value is not None})


def _sampling(measured: Measured) -> Sampling | None:
    if measured.gpu_slots is None:
        return None
    if measured.exclusive_window is True and measured.gpu_slots in (1, GPU_SLOTS):
        return "exclusive_window"
    if measured.gpu_slots == 1:
        return "gpu_slots"
    return None


def _environment(variant: dict[tuple[str, int], ArmRun], claim: Claim) -> dict:
    runs = list(variant.values())
    slots = sorted({run.measured.gpu_slots for run in runs if run.measured.gpu_slots is not None})
    windows = sorted(
        {run.measured.exclusive_window for run in runs if run.measured.exclusive_window is not None}
    )
    samplings = [_sampling(run.measured) for run in runs]
    gpu = [run.measured.gpu_bytes for run in runs if run.measured.gpu_bytes is not None]
    seconds = [run.measured.total_seconds for run in runs if run.measured.total_seconds is not None]
    exclusive_seconds = [
        run.measured.total_seconds
        for run in runs
        if run.measured.exclusive_window is True and run.measured.total_seconds is not None
    ]
    max_gpu = max(gpu) if gpu else None
    max_seconds = max(seconds) if seconds else None
    max_exclusive_seconds = max(exclusive_seconds) if exclusive_seconds else None
    document = {
        "eligible": True,
        "within": None,
        "reason": "",
        "gpu_slots": slots,
        "exclusive_window": windows,
        "sampling": sorted({item for item in samplings if item is not None}),
        "max_gpu_bytes": max_gpu,
        "max_total_seconds": max_seconds,
        "max_exclusive_total_seconds": max_exclusive_seconds,
        "gpu_limit_bytes": GPU_LIMIT_BYTES,
        "seconds_limit": SECONDS_LIMIT,
    }
    if not slots:
        document["reason"] = "变体臂没有 timing.gpu_slots 字段（未开启 --exclusive-timing），环境极限不适用"
        return document
    if any(item is None for item in samplings):
        document["eligible"] = False
        document["reason"] = (
            f"变体臂 gpu_slots = {_slots_text(slots)}、"
            f"exclusive_window = {_windows_text(windows)}，"
            "环境判据只认并发窗口（gpu_slots == 1）或独占 GPU 窗口（exclusive_window == true）的读数，不进入判定"
        )
        return document
    if claim == "cheaper" and any(run.measured.exclusive_window is not True for run in runs):
        document["eligible"] = False
        document["within"] = False
        document["reason"] = "「更省」方向必须全部处于整卡独占窗口（exclusive_window = true），不进入判定"
        return document
    violations = []
    if max_gpu is not None and max_gpu > GPU_LIMIT_BYTES:
        violations.append(f"显存峰值 {_mib(max_gpu)} > 3 GB")
    if max_exclusive_seconds is not None and max_exclusive_seconds > SECONDS_LIMIT:
        violations.append(f"整卡独占单次训练 {max_exclusive_seconds:.1f} s > {SECONDS_LIMIT:.0f} s")
    document["within"] = not violations
    if violations:
        document["eligible"] = False
        document["reason"] = "；".join(violations) + "，超限不阻断落库，不进入判定"
    elif max_exclusive_seconds is None and max_seconds is not None:
        document["reason"] = "仅含 gpu_slots == 1 并发采样，单次训练时长只记录不判超限"
    return document


def _ledger(variant: dict[tuple[str, int], ArmRun], totals: Totals) -> dict:
    runs = list(variant.values())
    declared = next((run.measured.ledger for run in runs if run.measured.ledger is not None), None)
    estimated = {
        key: number(declared.get(key)) if declared is not None else None for key in LEDGER_KEYS
    }
    measured = {
        "parameters": totals.parameters,
        "flops": totals.flops,
        "memory_bytes": totals.gpu_bytes,
        "seconds": totals.total_seconds,
    }
    missing_keys = [key for key in LEDGER_KEYS if estimated[key] is None]
    rows = [
        {
            "key": key,
            "label": LEDGER_LABELS[key],
            "estimated": estimated[key],
            "measured": measured[key],
            "deviation_percent": _deviation_percent(estimated[key], measured[key]),
            "exact": _exact(key, estimated[key], measured[key]),
        }
        for key in LEDGER_KEYS
    ]
    if declared is None:
        reason = "算不了账本校验：变体没有声明 LEDGER（metrics.json 的 config.ledger 为空）"
    elif missing_keys:
        reason = (
            f"算不了账本校验：LEDGER 缺 {', '.join(missing_keys)}，"
            f"标准键是 {', '.join(LEDGER_KEYS)}"
        )
    else:
        reason = ""
    reductions = {
        "parameters": _reduction(totals.parameters, BASELINE_PARAMETERS),
        "flops": _reduction(totals.flops, BASELINE_FLOPS),
    }
    for key, value in reductions.items():
        value["threshold_percent"] = X
        value["met"] = None if value["percent"] is None else value["percent"] >= X
    return {
        "computable": not missing_keys,
        "reason": reason,
        "estimated": estimated,
        "measured": measured,
        "rows": rows,
        "reductions": reductions,
        "note": totals.note,
    }


def _exact(key: str, estimated: float | None, measured: float | None) -> bool | None:
    if key not in EXACT_LEDGER_KEYS or estimated is None or measured is None:
        return None
    return estimated == measured


def _reduction(value: int | None, baseline: int) -> dict:
    if value is None:
        return {
            "baseline": baseline,
            "measured": None,
            "percent": None,
            "absolute": None,
            "met": None,
        }
    return {
        "baseline": baseline,
        "measured": value,
        "percent": (1 - value / baseline) * 100,
        "absolute": baseline - value,
        "met": None,
    }


def _spec(variant: dict[tuple[str, int], ArmRun]) -> tuple[str, str]:
    runs = list(variant.values())
    version = next((run.measured.spec_version for run in runs if run.measured.spec_version), None)
    commit = next((run.measured.spec_commit for run in runs if run.measured.spec_commit), None)
    return SPEC_VERSION if version is None else version, spec_commit() if commit is None else commit


def _timing(variant: dict[tuple[str, int], ArmRun]) -> dict:
    anchored_runs = [run for _key, run in sorted(variant.items()) if anchored(run.measured)]
    fields = list(ANCHOR_FIELDS)
    if not anchored_runs:
        return {
            "applicable": False,
            "stat": None,
            "met": None,
            "runs": 0,
            "anchor_epochs": [],
            "anchor_seconds": [],
            "anchor_total_seconds": None,
            "summary": {"count": 0, "min": None, "median": None, "max": None},
            "trajectory": [],
            "per_run": [],
            "f_percent": F,
            "fields": fields,
            "note": (
                "不适用：变体臂没有齐全的锚点字段（"
                + " / ".join(f"timing.{field}" for field in fields)
                + "），算不了 stat；这不是判失败，跑一次带 --anchor-interval 的训练即可补齐"
            ),
        }
    per_run = [_run_timing(run) for run in anchored_runs]
    stats = [item["stat"] for item in per_run if item["stat"] is not None]
    stat = float(np.median(stats)) if stats else None
    seconds = [second for run in anchored_runs for second in run.measured.anchor_seconds]
    totals = [run.measured.anchor_total_seconds for run in anchored_runs]
    return {
        "applicable": True,
        "stat": stat,
        "met": saving_reached(stat),
        "runs": len(anchored_runs),
        "anchor_epochs": sorted(
            {epoch for run in anchored_runs for epoch in run.measured.anchor_epochs}
        ),
        "anchor_seconds": seconds,
        "anchor_total_seconds": float(sum(item for item in totals if item is not None)),
        "summary": {
            "count": len(seconds),
            "min": min(seconds),
            "median": float(np.median(seconds)),
            "max": max(seconds),
        },
        "trajectory": _trajectory(anchored_runs),
        "per_run": per_run,
        "f_percent": F,
        "fields": fields,
        "note": (
            f"锚点 {len(seconds)} 条、{len(anchored_runs)} 次运行；stat 取各次运行 "
            "1 − median_e(V_e / A_k(e)) 的中位，A_k 是第 e 轮之前最近一次锚点轮时长"
            if stat is not None
            else ANCHOR_STAT_UNKNOWN
        ),
    }


def _run_timing(run: ArmRun) -> dict:
    return {
        "subject": run.subject,
        "seed": run.seed,
        "stat": _anchor_stat(run.measured),
        "anchors": len(run.measured.anchor_epochs),
        "anchor_total_seconds": run.measured.anchor_total_seconds,
        "total_seconds": run.measured.total_seconds,
    }


def _anchor_stat(measured: Measured) -> float | None:
    anchors = sorted(zip(measured.anchor_epochs, measured.anchor_seconds))
    if not anchors or not measured.epoch_seconds:
        return None
    ratios = []
    for epoch, seconds in enumerate(measured.epoch_seconds, start=1):
        anchor_seconds = _nearest_anchor_seconds(anchors, epoch)
        if anchor_seconds is None or anchor_seconds <= 0.0:
            continue
        ratios.append(seconds / anchor_seconds)
    if not ratios:
        return None
    return (1.0 - float(np.median(ratios))) * 100.0


def _nearest_anchor_seconds(anchors: list[tuple[int, float]], epoch: int) -> float | None:
    preceding = [seconds for anchor_epoch, seconds in anchors if anchor_epoch <= epoch]
    if preceding:
        return preceding[-1]
    return None if not anchors else anchors[0][1]


def _trajectory(runs: list[ArmRun]) -> list[dict]:
    grouped: dict[int, list[float]] = {}
    for run in runs:
        for epoch, seconds in zip(run.measured.anchor_epochs, run.measured.anchor_seconds):
            grouped.setdefault(epoch, []).append(seconds)
    return [
        {"epoch": epoch, "median_seconds": float(np.median(values))}
        for epoch, values in sorted(grouped.items())
    ]


def _gates(
    claim: Claim,
    stage: Stage,
    readings: dict[ReadingName, ReadingComparison],
    non_inferiority: NonInferiority,
    ledger: dict,
    timing: dict,
) -> tuple[Gate, ...]:
    main = readings[MAIN_READING]
    return (
        _main_gate(claim, stage, main, ledger, timing),
        _non_inferiority_gate(claim, non_inferiority),
        _reversal_gate(readings),
    )


def _main_gate(
    claim: Claim,
    stage: Stage,
    main: ReadingComparison,
    ledger: dict,
    timing: dict,
) -> Gate:
    if stage == "semi":
        return _semi_gate(claim, main)
    if claim == "lighter":
        rows = [_reduction_row(ledger)]
        label = "申报量"
    elif claim == "cheaper":
        rows = [_saving_row(timing)]
        label = "申报量"
    else:
        rows = [_main_reading_row(main)]
        label = "主读数"
    return Gate(code="G1", label=label, status=_combine(rows), rows=tuple(rows))


def _saving_row(timing: dict) -> GateRow:
    threshold = f"stat ≥ f = {F:.0f}%"
    if not timing["applicable"]:
        return GateRow(
            label="G1 申报量",
            status="incomplete",
            value="不适用",
            threshold=threshold,
            note=timing["note"],
        )
    stat = timing["stat"]
    met = saving_reached(stat)
    if stat is None or met is None:
        return GateRow(
            label="G1 申报量",
            status="incomplete",
            value=UNDECIDABLE,
            threshold=threshold,
            note=ANCHOR_STAT_UNKNOWN,
        )
    summary = timing["summary"]
    return GateRow(
        label="G1 申报量",
        status="pass" if met else "fail",
        value=f"stat = {_percent_text(stat)}",
        threshold=threshold,
        note=(
            f"{timing['runs']} 次运行的锚点归一化节省取中位；锚点轮时长 "
            f"min / median / max = {summary['min']:.3f} / {summary['median']:.3f} / "
            f"{summary['max']:.3f} s"
        ),
        numbers=(stat,),
    )


def _semi_gate(claim: Claim, main: ReadingComparison) -> Gate:
    threshold = B_SEMI_ACCURATE if claim == "accurate" else B_SEMI_CHEAP
    mean = main.mean
    if mean is None:
        row = GateRow(
            label="G1 初筛",
            status="incomplete",
            value="—",
            threshold=f"mean(d) ≥ {threshold:.2f} 点",
            note="没有可配对的运行",
        )
    else:
        row = GateRow(
            label="G1 初筛",
            status="pass" if mean >= threshold else "fail",
            value=f"mean(d) = {_signed(mean)} 点",
            threshold=f"mean(d) ≥ {threshold:.2f} 点",
            note="半全量只判是否进全量，不是终判",
            numbers=(mean,),
        )
    return Gate(code="G1", label="初筛", status=row.status, rows=(row,))


def _main_reading_row(main: ReadingComparison) -> GateRow:
    mean = main.mean
    if mean is None:
        return GateRow(
            label="G1 主读数",
            status="incomplete",
            value="—",
            threshold=f"mean(d) ≥ b = {B:.2f} 点",
            note="没有可配对的运行",
        )
    passed = mean >= B
    return GateRow(
        label="G1 主读数",
        status="pass" if passed else "fail",
        value=f"mean(d) = {_signed(mean)} 点",
        threshold=f"mean(d) ≥ b = {B:.2f} 点",
        note=f"{len(main.differences)} 人配对均值，SD = {_number_text(main.sd)} 点",
        numbers=(mean,),
    )


def _reduction_row(ledger: dict) -> GateRow:
    reductions = ledger["reductions"]
    met = [key for key in ("parameters", "flops") if reductions[key]["met"] is True]
    unknown = [key for key in ("parameters", "flops") if reductions[key]["met"] is None]
    percents = tuple(
        percent
        for key in ("parameters", "flops")
        if (percent := reductions[key]["percent"]) is not None
    )
    value = "；".join(
        f"{LEDGER_LABELS[key]} {_percent_text(reductions[key]['percent'])}"
        for key in ("parameters", "flops")
    )
    if met:
        return GateRow(
            label="G1 申报量",
            status="pass",
            value=value,
            threshold=f"参数或 FLOPs 降幅 ≥ X = {X:.0f}%",
            note=f"达标项：{', '.join(LEDGER_LABELS[key] for key in met)}（判定用实测，预估只作校验）",
            numbers=percents,
        )
    if unknown:
        return GateRow(
            label="G1 申报量",
            status="incomplete",
            value=value,
            threshold=f"参数或 FLOPs 降幅 ≥ X = {X:.0f}%",
            note=f"实测缺 {', '.join(LEDGER_LABELS[key] for key in unknown)}，算不了申报量",
            numbers=percents,
        )
    return GateRow(
        label="G1 申报量",
        status="fail",
        value=value,
        threshold=f"参数或 FLOPs 降幅 ≥ X = {X:.0f}%",
        note="参数与 FLOPs 降幅都没到 X",
        numbers=percents,
    )


def _non_inferiority_gate(claim: Claim, non_inferiority: NonInferiority) -> Gate:
    if claim == "accurate":
        row = GateRow(
            label="G3 非劣",
            status="not_applicable",
            value="—",
            threshold=f"p < {SIGNIFICANCE:.2f}（H₀: mean(d) ≤ −a = −{A:.2f}）",
            note="更准类不判非劣",
        )
        return Gate(code="G3", label="非劣", status="not_applicable", rows=(row,))
    if non_inferiority.passed is None or non_inferiority.p is None:
        row = GateRow(
            label="G3 非劣",
            status="incomplete",
            value="—",
            threshold=f"p < {SIGNIFICANCE:.2f}（H₀: mean(d) ≤ −a = −{A:.2f}）",
            note="少于 2 个受试者配对差，算不了单侧配对 t 检验",
        )
    else:
        row = GateRow(
            label="G3 非劣",
            status="pass" if non_inferiority.passed else "fail",
            value=f"p = {non_inferiority.p:.4f}，mean(d) = {_signed(non_inferiority.mean)} 点",
            threshold=f"p < {SIGNIFICANCE:.2f}（H₀: mean(d) ≤ −a = −{A:.2f}）",
            note="非劣 = 未被检出变差，不是证明没变差",
            numbers=tuple(
                value
                for value in (non_inferiority.p, non_inferiority.mean)
                if value is not None
            ),
        )
    return Gate(code="G3", label="非劣", status=row.status, rows=(row,))


def _reversal_gate(readings: dict[ReadingName, ReadingComparison]) -> Gate:
    rows = []
    for name in SECONDARY_READINGS:
        reading = readings[name]
        if reading.reversed is None:
            status: GateStatus = "incomplete"
            value = "—"
            note = "合并 SD 算不出来（需要同受试者至少 2 个种子的基准读数）"
            numbers: tuple[float, ...] = ()
        else:
            status = "fail" if reading.reversed else "pass"
            value = f"mean(d) = {_signed(reading.mean)} 点"
            note = f"合并 SD = {_number_text(reading.pooled_sd)} 点，容差 = {_number_text(reading.tolerance)} 点"
            numbers = () if reading.mean is None else (reading.mean,)
        rows.append(
            GateRow(
                label=f"G2 反转（{READING_LABELS[name]}）",
                status=status,
                value=value,
                threshold=f"mean(d) ≥ −容差，容差 = q × 合并 SD = {Q:.1f} × SD（不叠 a）",
                note=note,
                numbers=numbers,
            )
        )
    return Gate(code="G2", label="反转", status=_combine(rows), rows=tuple(rows))


def _combine(rows: Sequence[GateRow]) -> GateStatus:
    if any(row.status == "fail" for row in rows):
        return "fail"
    if any(row.status == "incomplete" for row in rows):
        return "incomplete"
    return "pass"


def _verdict(
    claim: Claim,
    stage: Stage,
    gates: tuple[Gate, ...],
    environment: dict,
    missing: tuple[tuple[str, int], ...],
    spec_version: str,
    spec_hash: str,
) -> Verdict:
    judged = tuple(gate for gate in gates if stage != "semi" or gate.code == "G1")
    failing = [gate for gate in judged if gate.status == "fail"]
    unjudged = tuple(f"{gate.code} {gate.label}" for gate in judged if gate.status == "incomplete")
    earliest = None if not failing else f"{failing[0].code} {failing[0].label}"
    if not environment["eligible"]:
        status: VerdictStatus = "excluded"
        detail = environment["reason"]
    elif missing:
        status = "incomplete"
        detail = f"缺 {len(missing)} 条本阶段应有的配对（{_missing_text(missing)}）"
    elif failing:
        status = "failed"
        detail = f"最早失败 {earliest}"
    elif unjudged:
        status = "incomplete"
        detail = f"未判门：{'、'.join(unjudged)}"
    else:
        status = "passed"
        detail = "全部门通过" if claim == "accurate" else "未被检出变差（非劣）"
    sentence = (
        f"判定：{VERDICT_LABELS[status]}（{detail}；claim = {CLAIM_LABELS[claim]}；"
        f"阶段 = {STAGE_LABELS[stage]}）。阈值 {spec_version}（spec 提交 {spec_hash}）：{THRESHOLD_TEXT}。"
    )
    if stage == "semi":
        sentence += "半全量只判 G1 申报量（决定是否进全量）；G3 非劣与 G2 反转在此阶段只作信息，不作判定。"
    if stage == "pilot":
        sentence += "Pilot 只验工程五项，本判定不作数。"
    return Verdict(status=status, sentence=sentence, earliest_failure=earliest, unjudged=unjudged)


def _pilot(
    claim: Claim,
    stage: Stage,
    pairs: tuple[tuple[str, int], ...],
    missing: tuple[tuple[str, int], ...],
    ledger: dict,
    environment: dict,
    main: ReadingComparison,
    timing: dict,
) -> dict:
    expected = expected_pairs(stage)
    rows = [
        {
            "criterion": "跑通",
            "applicable": True,
            "met": not missing,
            "value": f"{len(pairs)}/{len(expected)} 次运行齐全",
            "threshold": f"{len(expected)} 次运行 metrics.json 与 curve.csv 齐全，compare 能出表",
            "note": "" if not missing else f"缺 {_missing_text(missing)}",
        },
        _ledger_criterion(ledger),
        _environment_criterion(environment),
        _crash_criterion(main),
        _saving_criterion(claim, timing, ledger),
    ]
    applicable = [row for row in rows if row["applicable"]]
    if any(row["met"] is False for row in applicable):
        passed: bool | None = False
    elif any(row["met"] is None for row in applicable):
        passed = None
    else:
        passed = True
    return {"passed": passed, "rows": rows}


def _ledger_criterion(ledger: dict) -> dict:
    rows = {row["key"]: row for row in ledger["rows"]}
    exact = [rows[key]["exact"] for key in EXACT_LEDGER_KEYS]
    if not ledger["computable"]:
        met: bool | None = None
        note = ledger["reason"]
    else:
        met = all(value is True for value in exact)
        note = "" if met else "参数量或 FLOPs 与预估不逐位相等"
    value = "；".join(
        f"{LEDGER_LABELS[key]} 预估 {_count_text(rows[key]['estimated'])} / 实测 {_count_text(rows[key]['measured'])}"
        for key in EXACT_LEDGER_KEYS
    )
    return {
        "criterion": "账本一致",
        "applicable": True,
        "met": met,
        "value": value,
        "threshold": "参数量与 FLOPs 与预估逐位相等（容差 0）",
        "note": note,
    }


def _environment_criterion(environment: dict) -> dict:
    value = (
        f"显存峰值 {_mib(environment['max_gpu_bytes'])}、"
        f"单次 {_seconds_limit_value(environment)}、"
        f"gpu_slots {_slots_text(environment['gpu_slots'])}、"
        f"exclusive_window {_windows_text(environment['exclusive_window'])}"
    )
    return {
        "criterion": "环境极限",
        "applicable": True,
        "met": environment["within"],
        "value": value,
        "threshold": "显存 ≤ 3 GB（扣除锚点，全部合法采样）、单次 ≤ 2820 s（仅整卡独占窗口，更省须全独占）",
        "note": environment["reason"],
    }


def _crash_criterion(main: ReadingComparison) -> dict:
    mean = main.mean
    return {
        "criterion": "读数不崩",
        "applicable": True,
        "met": None if mean is None else mean >= CRASH_LINE,
        "value": "—" if mean is None else f"mean(d) = {_signed(mean)} 点",
        "threshold": f"主读数配对均值 ≥ {CRASH_LINE:.2f} 点",
        "note": "没有可配对的运行" if mean is None else "",
    }


def _saving_criterion(claim: Claim, timing: dict, ledger: dict) -> dict:
    threshold = f"stat ≥ f = {F:.0f}%"
    if claim != "cheaper":
        return {
            "criterion": "更省专有（锚点比值）",
            "applicable": False,
            "met": None,
            "value": "不适用",
            "threshold": threshold,
            "note": "非更省类，不判锚点比值",
        }
    if not timing["applicable"]:
        return {
            "criterion": "更省专有（锚点比值）",
            "applicable": True,
            "met": None,
            "value": "不适用",
            "threshold": threshold,
            "note": timing["note"],
        }
    stat = timing["stat"]
    deviation = next(
        (row["deviation_percent"] for row in ledger["rows"] if row["key"] == "seconds"), None
    )
    met = saving_reached(stat)
    return {
        "criterion": "更省专有（锚点比值）",
        "applicable": True,
        "met": met,
        "value": (
            f"stat = {_percent_text(stat)}；total_seconds 偏差 {_percent_text(deviation)}"
        ),
        "threshold": threshold,
        "note": timing["note"] if stat is not None else ANCHOR_STAT_UNKNOWN,
    }


def _pair_documents(
    pairs: tuple[tuple[str, int], ...],
    baseline: dict[tuple[str, int], ArmRun],
    variant: dict[tuple[str, int], ArmRun],
) -> list[dict]:
    return [
        {
            "subject": subject,
            "seed": seed,
            "baseline_best": baseline[(subject, seed)].readings.best,
            "variant_best": variant[(subject, seed)].readings.best,
            **{
                f"d_{name}": variant[(subject, seed)].readings.value(name)
                - baseline[(subject, seed)].readings.value(name)
                for name in READING_NAMES
            },
        }
        for subject, seed in pairs
    ]


def _subject_documents(
    pairs: tuple[tuple[str, int], ...],
    baseline: dict[tuple[str, int], ArmRun],
    variant: dict[tuple[str, int], ArmRun],
    readings: dict[ReadingName, ReadingComparison],
) -> list[dict]:
    subjects = [difference.subject for difference in readings[MAIN_READING].differences]
    documents = []
    for index, subject in enumerate(subjects):
        seeds = readings[MAIN_READING].differences[index].seeds
        keys = [(name, seed) for name, seed in pairs if name == subject]
        documents.append(
            {
                "subject": subject,
                "seeds": list(seeds),
                "baseline_best": float(np.mean([baseline[key].readings.best for key in keys])),
                "variant_best": float(np.mean([variant[key].readings.best for key in keys])),
                **{f"d_{name}": readings[name].differences[index].mean for name in READING_NAMES},
            }
        )
    return documents


def _self_check(
    pairs: tuple[tuple[str, int], ...],
    baseline: dict[tuple[str, int], ArmRun],
    variant: dict[tuple[str, int], ArmRun],
) -> dict:
    mismatches = []
    checked = 0
    for label, arm in (("基准臂", baseline), ("变体臂", variant)):
        for key, run in sorted(arm.items()):
            subject, seed = key
            if run.recorded_best is None or run.recorded_last is None:
                continue
            checked += 1
            if abs(run.readings.best / 100 - run.recorded_best) > ACCURACY_TOLERANCE:
                mismatches.append(
                    f"{label} {subject}/seed-{seed} 最高点：现算 {run.readings.best:.4f} 点，"
                    f"metrics.json {run.recorded_best * 100:.4f} 点"
                )
            if run.recorded_best_epoch is not None and run.recorded_best_epoch != run.readings.best_epoch:
                mismatches.append(
                    f"{label} {subject}/seed-{seed} 最高点轮次：现算第 {run.readings.best_epoch} 轮，"
                    f"metrics.json 第 {run.recorded_best_epoch} 轮"
                )
            if abs(run.readings.last / 100 - run.recorded_last) > ACCURACY_TOLERANCE:
                mismatches.append(
                    f"{label} {subject}/seed-{seed} 末轮：现算 {run.readings.last:.4f} 点，"
                    f"metrics.json {run.recorded_last * 100:.4f} 点"
                )
    return {"runs": checked, "pairs": len(pairs), "mismatches": mismatches}


def _markdown(document: dict) -> str:
    lines = [
        "# compare",
        "",
        f"基准臂 `{document['baseline']}`；变体臂 `{document['variant']}`；"
        f"阶段 {document['stage_label']}；claim {document['claim_label']}；"
        f"阈值 {document['spec_version']}（spec 提交 {document['spec_commit']}）。",
        "",
        f"四读数一律从 `{CURVE_FILE}` 现算，单位是点（百分点）；最高点并列取最早。"
        f"判定统计量是 9 人 × 种子 0/1/2 配对均值：每受试者先对种子取均值，再对受试者取均值。",
        "",
        "## 判定",
        "",
        document["verdict"]["sentence"],
    ]
    if document["verdict"]["missing_pairs"]:
        lines += ["", f"本阶段缺少的配对：{', '.join(document['verdict']['missing_pairs'])}。"]
    lines += [
        "",
        *_pair_section(document),
        "",
        *_main_section(document),
        "",
        *_reversal_section(document),
        "",
        *_environment_section(document),
        "",
        *_timing_section(document),
        "",
        *_ledger_section(document),
    ]
    if document["pilot"] is not None:
        lines += ["", *_pilot_section(document["pilot"])]
    lines.append("")
    return "\n".join(lines)


def _pair_section(document: dict) -> list[str]:
    check = document["self_check"]
    if check["mismatches"]:
        self_check = f"读数自检：{len(check['mismatches'])} 处与 metrics.json 快照不一致 —— " + "；".join(
            check["mismatches"]
        )
    else:
        self_check = (
            f"读数自检：两个臂共 {check['runs']} 条曲线的最高点（含轮次）与末轮"
            "与各自 metrics.json 快照逐位一致"
        )
    header = (
        "| 受试者 | 种子 | 基准 最高点 | 变体 最高点 | d 最高点 | d 末轮 | d 逐轮平均 | d 平台读数 |"
    )
    lines = [
        "## 配对表",
        "",
        self_check + "。",
        "",
        header,
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for pair in document["pairs"]:
        lines.append(
            f"| {pair['subject']} | {pair['seed']}"
            f" | {_points(pair['baseline_best'])} | {_points(pair['variant_best'])}"
            f" | {_signed(pair['d_best'])} | {_signed(pair['d_last'])}"
            f" | {_signed(pair['d_mean'])} | {_signed(pair['d_plateau'])} |"
        )
    for subject in document["subjects"]:
        seeds = ", ".join(str(seed) for seed in subject["seeds"])
        lines.append(
            f"| {subject['subject']} | 均值（种子 {seeds}）"
            f" | {_points(subject['baseline_best'])} | {_points(subject['variant_best'])}"
            f" | {_signed(subject['d_best'])} | {_signed(subject['d_last'])}"
            f" | {_signed(subject['d_mean'])} | {_signed(subject['d_plateau'])} |"
        )
    readings = document["readings"]
    lines.append(
        f"| {readings['best']['subjects']} 人 | 均值"
        f" | — | —"
        + "".join(f" | {_signed(readings[name]['mean'])}" for name in READING_NAMES)
        + " |"
    )
    return lines


def _main_section(document: dict) -> list[str]:
    lines = [
        "## 主读数判定",
        "",
        document["verdict"]["sentence"],
        "",
    ]
    if document["claim"] != "accurate" and document["stage"] != "semi":
        lines += [_information_row(document), ""]
    lines += [
        "| 门 | 判据 | 实测 | 阈值 | 结果 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for gate in document["gates"]:
        for row in gate["rows"]:
            lines.append(
                f"| {row['label']} | {row['note']} | {row['value']} | {row['threshold']}"
                f" | {GATE_STATUS_LABELS[row['status']]} |"
            )
    lines += [
        "",
        "门禁顺序 G1 → G3 → G2；同时失败记最早失败的那一门。"
        f"阈值版本 {document['spec_version']}（spec 提交 {document['spec_commit']}）：{THRESHOLD_TEXT}。",
    ]
    if document["verdict"]["earliest_failure"]:
        lines.append(f"最早失败的门：{document['verdict']['earliest_failure']}。")
    if document["verdict"]["unjudged"]:
        lines.append(f"未判的门：{'、'.join(document['verdict']['unjudged'])}。")
    return lines


def _information_row(document: dict) -> str:
    readings = document["readings"]
    main = readings[MAIN_READING]
    secondary = "、".join(
        f"{READING_LABELS[name]} {_signed(readings[name]['mean'])}" for name in SECONDARY_READINGS
    )
    return (
        f"信息行（不进 G1）：主读数 mean(d) = {_signed(main['mean'])} 点，"
        f"SD = {_number_text(main['sd'])} 点；次读数 mean(d)：{secondary}。"
    )


def _reversal_section(document: dict) -> list[str]:
    lines = [
        "## 反转检查",
        "",
        "容差 = q × 该读数的合并 SD（基准臂同受试者换种子的合并 SD），不叠 a；"
        "任一次读数向不利方向超过容差即反转。",
        "",
        "| 次读数 | mean(d) | 合并 SD | 容差 q × SD | 反转 | 结果 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name in SECONDARY_READINGS:
        reading = document["readings"][name]
        reversed = reading["reversed"]
        lines.append(
            f"| {READING_LABELS[name]} | {_signed(reading['mean'])}"
            f" | {_number_text(reading['pooled_sd'])} | {_number_text(reading['tolerance'])}"
            f" | {'未判' if reversed is None else ('是' if reversed else '否')}"
            f" | {GATE_STATUS_LABELS[_reversal_status(reversed)]} |"
        )
    return lines


def _reversal_status(reversed: bool | None) -> GateStatus:
    if reversed is None:
        return "incomplete"
    return "fail" if reversed else "pass"


def _environment_section(document: dict) -> list[str]:
    environment = document["environment"]
    lines = [
        "## 环境极限",
        "",
        "显存峰值（扣除锚点后）覆盖全部合法采样（gpu_slots == 1 并发或整卡独占窗口 exclusive_window = true）；"
        "单次训练时长 ≤ 2820 s 仅对整卡独占窗口采样卡控，并发放大时长只记录不判超限；"
        "「更省」方向必须全部处于整卡独占窗口；超限或不满足采样口径不阻断落库，判「不进入判定」。",
        "",
        "| 项 | 实测 | 极限 | 结果 |",
        "| --- | --- | --- | --- |",
        f"| 显存峰值（扣除锚点） | {_mib(environment['max_gpu_bytes'])} | ≤ 3 GB |"
        f" {_limit_mark(environment, 'gpu')} |",
        f"| 单次训练时长 | {_seconds_limit_value(environment)} | ≤ 2820 s（仅整卡独占） |"
        f" {_limit_mark(environment, 'seconds')} |",
        f"| 采样口径 | gpu_slots {_slots_text(environment['gpu_slots'])}、"
        f"exclusive_window {_windows_text(environment['exclusive_window'])} |"
        f" gpu_slots = 1 或整卡独占 | {_sampling_mark(environment)} |",
        "",
        f"是否可用于判定：{'是' if environment['eligible'] else '否'}"
        + ("" if environment["eligible"] else f"（{environment['reason']}）"),
    ]
    if environment["eligible"] and environment["reason"]:
        lines.append(f"备注：{environment['reason']}。")
    return lines


def _timing_section(document: dict) -> list[str]:
    timing = document["timing"]
    lines = [
        "## 计时",
        "",
        "锚点 = 冻结基准模型在变体进程内原样跑一轮（独立模型 / 优化器 / RNG），"
        "耗时不计入 `epoch_seconds`，`total_seconds` 已扣掉锚点开销；"
        "stat = 1 − median_e(V_e / A_k(e))，A_k 是第 e 轮之前最近一次锚点轮时长。",
        "",
    ]
    if not timing["applicable"]:
        lines.append(f"{timing['note']}。")
        return lines
    summary = timing["summary"]
    lines += [
        f"stat = {_percent_text(timing['stat'])}（门槛 f = {F:.0f}%：{_met_text(timing['met'])}）；"
        f"锚点 {summary['count']} 条、{timing['runs']} 次运行；"
        f"锚点轮时长 min / median / max = {summary['min']:.3f} / {summary['median']:.3f} / "
        f"{summary['max']:.3f} s；锚点总耗时 {timing['anchor_total_seconds']:.1f} s。",
        "",
        "状态轨迹（各锚点轮跨运行中位，s）："
        + "、".join(f"{item['median_seconds']:.3f}" for item in timing["trajectory"])
        + "。",
    ]
    if timing.get("warning"):
        lines += ["", f"注意：{timing['warning']}。"]
    return lines


def _met_text(met: bool | None) -> str:
    return "未判" if met is None else ("达标" if met else "未达标")


def _ledger_section(document: dict) -> list[str]:
    ledger = document["ledger"]
    lines = ["## 账本校验", ""]
    if ledger["reason"]:
        lines += [ledger["reason"] + "。", ""]
    else:
        lines += ["预估取变体声明的 LEDGER，实测取 metrics.json；参数量与 FLOPs 容差 0。", ""]
    lines += [
        "单次训练总时长只作信息行（预估 vs 实测 `timing.total_seconds` 最大值，已扣锚点开销），"
        "不进判定；更省类判锚点 stat，见「计时」块。",
        "",
    ]
    lines += [
        "| 项 | 预估 | 实测 | 偏差 | 一致 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in ledger["rows"]:
        exact = row["exact"]
        lines.append(
            f"| {row['label']} | {_ledger_text(row['key'], row['estimated'])}"
            f" | {_ledger_text(row['key'], row['measured'])}"
            f" | {_percent_text(row['deviation_percent'])}"
            f" | {'—' if exact is None else ('是' if exact else '否')} |"
        )
    reductions = ledger["reductions"]
    if document["claim"] == "lighter":
        lines += [
            "",
            f"申报量（更轻：参数或 FLOPs 任一降幅 ≥ X = {X:.0f}%）："
            f"参数 {_percent_text(reductions['parameters']['percent'])}"
            f"（{_absolute_text(reductions['parameters']['absolute'])}）、"
            f"FLOPs {_percent_text(reductions['flops']['percent'])}"
            f"（{_absolute_text(reductions['flops']['absolute'])}）。",
        ]
    if ledger["note"]:
        lines.append(f"备注：{ledger['note']}。")
    return lines


def _pilot_section(pilot: dict) -> list[str]:
    passed = pilot["passed"]
    summary = "未判完" if passed is None else ("通过" if passed else "未通过")
    lines = [
        "## 工程判据（Pilot）",
        "",
        f"Pilot 只验工程五项、不判效应；合计：{summary}。",
        "",
        "| 判据 | 数值 | 门槛 | 结果 | 备注 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in pilot["rows"]:
        if not row["applicable"]:
            result = "不适用"
        elif row["met"] is None:
            result = "未判"
        else:
            result = "通过" if row["met"] else "未通过"
        lines.append(
            f"| {row['criterion']} | {row['value']} | {row['threshold']} | {result} | {row['note']} |"
        )
    return lines


def _seconds_limit_value(environment: dict) -> str:
    exclusive = environment["max_exclusive_total_seconds"]
    total = environment["max_total_seconds"]
    if exclusive is not None:
        if total is not None and total > exclusive:
            return f"独占 {_seconds_text(exclusive)}（并发 {_seconds_text(total)}，仅记录）"
        return _seconds_text(exclusive)
    if total is not None:
        return f"{_seconds_text(total)}（并发，仅记录）"
    return _seconds_text(None)


def _limit_mark(environment: dict, item: str) -> str:
    if item == "gpu":
        value = environment["max_gpu_bytes"]
        return "未记录" if value is None else ("满足" if value <= GPU_LIMIT_BYTES else "超限")
    exclusive = environment["max_exclusive_total_seconds"]
    if exclusive is None:
        return "仅记录（并发不判超限）" if environment["max_total_seconds"] is not None else "未记录"
    return "满足" if exclusive <= SECONDS_LIMIT else "超限"


def _sampling_mark(environment: dict) -> str:
    if not environment["gpu_slots"]:
        return "不适用"
    samplings = environment["sampling"]
    if not samplings:
        return "不满足"
    return "满足（" + " / ".join(SAMPLING_LABELS[item] for item in samplings) + "）"


def _slots_text(slots: Sequence[int]) -> str:
    return "未记录" if not slots else ", ".join(str(slot) for slot in slots)


def _windows_text(windows: Sequence[bool]) -> str:
    return "未记录" if not windows else ", ".join("true" if item else "false" for item in windows)


def _missing_text(missing: tuple[tuple[str, int], ...]) -> str:
    return ", ".join(f"{subject}/seed-{seed}" for subject, seed in missing)


def _number_text(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def _signed(value: float | None) -> str:
    return "—" if value is None else f"{value:+.2f}"


def _points(value: float) -> str:
    return f"{value:.2f}"


def _percent_text(value: float | None) -> str:
    return "—" if value is None else f"{value:+.2f}%"


def _absolute_text(value: float | None) -> str:
    return "—" if value is None else f"{value:+.0f}"


def _count_text(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f}"


def _ledger_text(key: str, value: float | None) -> str:
    if value is None:
        return "—"
    if key == "memory_bytes":
        return _mib(int(value))
    if key == "seconds":
        return f"{value:.1f} s"
    return f"{value:.0f}"


def _mib(value: int | None) -> str:
    return "未记录" if value is None else f"{value / 2**20:.1f} MiB"


def _seconds_text(value: float | None) -> str:
    return "未记录" if value is None else f"{value:.1f} s"


def _deviation_percent(estimated: float | None, measured: float | None) -> float | None:
    if estimated is None or measured is None or estimated == 0:
        return None
    return (measured - estimated) / estimated * 100


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    tiny = 1e-30
    total = a + b
    plus = a + 1.0
    minus = a - 1.0
    c = 1.0
    d = 1.0 - total * x / plus
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        twice = 2 * m
        numerator = m * (b - m) * x / ((minus + twice) * (a + twice))
        d = 1.0 + numerator * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + numerator / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        numerator = -(a + m) * (total + m) * x / ((a + twice) * (plus + twice))
        d = 1.0 + numerator * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + numerator / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def nested(mapping: dict, path: tuple[str, ...]) -> object:
    value: object = mapping
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _numbers(value: object) -> list[float]:
    if not isinstance(value, list):
        return []
    numbers: list[float] = []
    for entry in value:
        item = number(entry)
        if item is not None:
            numbers.append(item)
    return numbers


def _integers(value: object) -> list[int]:
    return [int(item) for item in _numbers(value)]


def integer(value: object) -> int | None:
    item = number(value)
    return None if item is None else int(item)


def text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None
