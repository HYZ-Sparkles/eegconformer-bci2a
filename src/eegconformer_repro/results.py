import csv
import json
from dataclasses import dataclass
from pathlib import Path

from eegconformer_repro.bciciv2a import SUBJECTS
from eegconformer_repro.metrics import Reading
from eegconformer_repro.train import CURVE_FILE, METRICS_FILE

SEED_DIR_PREFIX = "seed-"


@dataclass(frozen=True)
class Run:
    subject: str
    seed: int
    metrics_file: Path
    best: Reading
    last: Reading
    total_seconds: float
    max_gpu_bytes: int | None
    epochs_completed: int
    data_source: str

    @property
    def curve_file(self) -> Path:
        return self.metrics_file.with_name(CURVE_FILE)


@dataclass(frozen=True)
class Curve:
    epoch: list[int]
    train_loss: list[float]
    train_accuracy: list[float]
    test_accuracy: list[float]


def collect_runs(root: Path) -> list[Run]:
    runs = []
    for subject in SUBJECTS:
        for seed, run_dir in _seed_dirs(root / subject):
            metrics_path = run_dir / METRICS_FILE
            if metrics_path.exists():
                runs.append(_read_run(subject, seed, metrics_path))
    return runs


def read_curve(path: Path) -> Curve:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return Curve(
        epoch=[int(row["epoch"]) for row in rows],
        train_loss=[float(row["train_loss"]) for row in rows],
        train_accuracy=[float(row["train_accuracy"]) for row in rows],
        test_accuracy=[float(row["test_accuracy"]) for row in rows],
    )


def _seed_dirs(subject_dir: Path) -> list[tuple[int, Path]]:
    found = []
    for run_dir in subject_dir.glob(f"{SEED_DIR_PREFIX}*"):
        suffix = run_dir.name.removeprefix(SEED_DIR_PREFIX)
        if run_dir.is_dir() and suffix.isdigit():
            found.append((int(suffix), run_dir))
    return sorted(found)


def _read_run(subject: str, seed: int, metrics_path: Path) -> Run:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    memory = metrics["memory"]
    return Run(
        subject=subject,
        seed=seed,
        metrics_file=metrics_path,
        best=Reading(**metrics["best"]),
        last=Reading(**metrics["last"]),
        total_seconds=float(metrics["timing"]["total_seconds"]),
        max_gpu_bytes=memory["max_gpu_bytes"],
        epochs_completed=int(metrics["epochs_completed"]),
        data_source=str(metrics.get("data", {}).get("source", "unspecified")),
    )
