from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
import scipy.io
import scipy.signal
import torch
from torch import Tensor

from eegconformer_repro.data import Split, Windows

SFREQ = 250.0
N_EEG_CHANNELS = 22
N_TRIALS = 288
WINDOW_OFFSET_SAMPLES = 500
WINDOW_SAMPLES = 1000
TRIAL_START_EVENT = "768"
CUE_EVENTS = ("769", "770", "771", "772")
CUE_CLASSES = ("左手", "右手", "双脚", "舌")
EOG_PREFIX = "EOG"
PASSBAND_HZ = (4.0, 40.0)
FILTER_ORDER = 6
FILTER_STOPBAND_DB = 60
N_EOG_CHANNELS = 3
N_CHANNELS = N_EEG_CHANNELS + N_EOG_CHANNELS
TRIALS_PER_CLASS = N_TRIALS // len(CUE_EVENTS)
SUBJECTS = tuple(f"S{index:02d}" for index in range(1, 10))
GDF_DIR = "BCICIV_2a_gdf"
LABEL_DIR = "true_labels"
SESSION_SUFFIXES = {"train": "T", "test": "E"}
SESSION_LABELS = {"train": "会话 1", "test": "会话 2"}
DATA_SOURCE = "bciciv2a"
GDF_URL = "https://www.bbci.de/competition/download/competition_iv/BCICIV_2a_gdf.zip"
LABEL_URL = "https://www.bbci.de/competition/iv/results/ds2a/true_labels.zip"
MISSING_DATA_GUIDANCE = f"""\
数据不完整。获取顺序：
1. 官方源直接下载：
   GDF（420 MB）{GDF_URL}
        解压到 <数据根目录>/{GDF_DIR}/（默认 data/），得到 A01T.gdf … A09E.gdf
   评估会话标签（7 KB）{LABEL_URL}
        解压到 <数据根目录>/{LABEL_DIR}/，得到 A01T.mat … A09E.mat
   GDF 只含会话 1 的类别 cue，会话 2 的标签只在这份官方标签文件里。
2. 直连失败时走代理重试同一 URL。
3. 仍失败时请人工下载后放到上述目录，再运行 eegconformer-repro data check。"""


@dataclass(frozen=True)
class Standardization:
    mean: float
    std: float


@dataclass(frozen=True)
class Session:
    raw: mne.io.BaseRaw
    labels: np.ndarray


def trial_onsets(raw: mne.io.BaseRaw) -> np.ndarray:
    positions, descriptions = _annotations(raw)
    return positions[descriptions == TRIAL_START_EVENT]


def cue_labels(raw: mne.io.BaseRaw, onsets: np.ndarray) -> np.ndarray:
    _, descriptions = _annotations(raw)
    labels = np.full(len(onsets), -1, dtype=np.int64)
    trial = 0
    for description in descriptions:
        if description == TRIAL_START_EVENT:
            trial += 1
        elif description in CUE_EVENTS:
            if trial == 0:
                raise ValueError("cue 事件出现在任何试次起始事件之前")
            labels[trial - 1] = CUE_EVENTS.index(description)
    if (labels < 0).any():
        raise ValueError("有试次缺少类别 cue 事件")
    return labels


def windows_from_session(session: Session) -> Split:
    onsets = trial_onsets(session.raw)
    if len(onsets) != len(session.labels):
        raise ValueError(
            f"试次起始事件 {len(onsets)} 个，标签 {len(session.labels)} 个，数量不一致"
        )
    picks = np.array([name for name in session.raw.ch_names if not name.startswith(EOG_PREFIX)])
    if len(picks) != N_EEG_CHANNELS:
        raise ValueError(f"通道 {len(picks)} 个，应为 {N_EEG_CHANNELS} 个")
    signal = np.asarray(session.raw.get_data(picks=picks))
    starts = onsets + WINDOW_OFFSET_SAMPLES
    if starts.max() + WINDOW_SAMPLES > signal.shape[1]:
        raise ValueError("时间窗超出录制末尾")
    windows = np.stack([signal[:, start : start + WINDOW_SAMPLES] for start in starts])
    windows = np.nan_to_num(windows, nan=0.0)
    return Split(
        x=torch.from_numpy(windows),
        y=torch.from_numpy(np.asarray(session.labels, dtype=np.int64)),
    )


def passband_normalized() -> list[float]:
    return [PASSBAND_HZ[0] * 2 / SFREQ, PASSBAND_HZ[1] * 2 / SFREQ]


def bandpass(x: Tensor) -> Tensor:
    b, a = scipy.signal.cheby2(
        FILTER_ORDER, FILTER_STOPBAND_DB, passband_normalized(), btype="bandpass"
    )
    return torch.from_numpy(np.ascontiguousarray(scipy.signal.filtfilt(b, a, x.numpy(), axis=-1)))


def standardization(x: Tensor) -> Standardization:
    return Standardization(mean=float(x.mean()), std=float(x.std(unbiased=False)))


def standardize(x: Tensor, stats: Standardization) -> Tensor:
    return (x - stats.mean) / stats.std


def _annotations(raw: mne.io.BaseRaw) -> tuple[np.ndarray, np.ndarray]:
    positions = np.rint(raw.annotations.onset * raw.info["sfreq"]).astype(np.int64)
    descriptions = np.asarray(raw.annotations.description)
    order = np.argsort(positions, kind="stable")
    return positions[order], descriptions[order]


@dataclass(frozen=True)
class SessionFiles:
    gdf: Path
    labels: Path


@dataclass(frozen=True)
class FileCheck:
    path: Path
    present: bool
    valid: bool
    detail: str


@dataclass(frozen=True)
class DatasetCheck:
    root: Path
    files: tuple[FileCheck, ...]

    @property
    def ok(self) -> bool:
        return all(item.valid for item in self.files)

    def problems(self) -> tuple[FileCheck, ...]:
        return tuple(item for item in self.files if not item.valid)


@dataclass(frozen=True)
class PreparedSubject:
    windows: Windows
    report: dict


def session_files(root: Path, subject: str) -> dict[str, SessionFiles]:
    index = int(subject[1:])
    return {
        session: SessionFiles(
            gdf=root / GDF_DIR / f"A{index:02d}{suffix}.gdf",
            labels=root / LABEL_DIR / f"A{index:02d}{suffix}.mat",
        )
        for session, suffix in SESSION_SUFFIXES.items()
    }


def check_dataset(root: Path) -> DatasetCheck:
    files = [item for subject in SUBJECTS for item in check_subject(root, subject).files]
    return DatasetCheck(root=root, files=tuple(files))


def check_subject(root: Path, subject: str) -> DatasetCheck:
    files = [
        item
        for session in session_files(root, subject).values()
        for item in (_check_gdf(session.gdf), _check_labels(session.labels))
    ]
    return DatasetCheck(root=root, files=tuple(files))


def read_session(path: Path) -> mne.io.BaseRaw:
    return mne.io.read_raw_gdf(path, preload=True, verbose="ERROR")


def read_labels(path: Path) -> np.ndarray:
    labels = np.asarray(scipy.io.loadmat(path)["classlabel"]).ravel().astype(np.int64)
    if labels.min() < 1 or labels.max() > len(CUE_CLASSES):
        raise ValueError(f"{path} 的类别标签不在 1–{len(CUE_CLASSES)} 之间")
    return labels - 1


def load_windows(root: Path, subject: str) -> PreparedSubject:
    sessions = read_sessions(root, subject)
    return prepare_subject(sessions["train"], sessions["test"], subject=subject)


def read_sessions(root: Path, subject: str) -> dict[str, Session]:
    return {
        name: Session(raw=read_session(files.gdf), labels=read_labels(files.labels))
        for name, files in session_files(root, subject).items()
    }


def prepare_subject(train: Session, test: Session, subject: str = "S01") -> PreparedSubject:
    train_split = windows_from_session(train)
    test_split = windows_from_session(test)
    train_x = bandpass(train_split.x)
    test_x = bandpass(test_split.x)
    stats = standardization(train_x)
    windows = Windows(
        train=Split(x=standardize(train_x, stats).float(), y=train_split.y),
        test=Split(x=standardize(test_x, stats).float(), y=test_split.y),
    )
    report = {
        "source": DATA_SOURCE,
        "subject": subject,
        "sessions": {
            "train": _session_report(train_split.y, _cue_agreement(train)),
            "test": _session_report(test_split.y, _cue_agreement(test)),
        },
        "bandpass": {
            "passband_hz": list(PASSBAND_HZ),
            "type": "cheby2",
            "order": FILTER_ORDER,
            "stopband_db": FILTER_STOPBAND_DB,
            "phase": "zero",
        },
        "standardization": {
            "mean": stats.mean,
            "std": stats.std,
            "source": "会话 1 全部试次、全部通道、全部采样点",
        },
    }
    return PreparedSubject(windows=windows, report=report)


def _session_report(labels: Tensor, cue_agreement: float | None) -> dict:
    counts = torch.bincount(labels, minlength=len(CUE_CLASSES))
    return {
        "trials": int(len(labels)),
        "class_counts": {name: int(count) for name, count in zip(CUE_CLASSES, counts)},
        "cue_agreement": cue_agreement,
    }


def _cue_agreement(session: Session) -> float | None:
    try:
        return float((cue_labels(session.raw, trial_onsets(session.raw)) == session.labels).mean())
    except ValueError:
        return None


def _check_gdf(path: Path) -> FileCheck:
    if not path.exists():
        return FileCheck(path=path, present=False, valid=False, detail="缺失")
    try:
        raw = mne.io.read_raw_gdf(path, preload=False, verbose="ERROR")
        trials = len(trial_onsets(raw))
    except Exception as error:
        return FileCheck(path=path, present=True, valid=False, detail=f"无法读取：{error}")
    problems = []
    if raw.info["sfreq"] != SFREQ:
        problems.append(f"采样率 {raw.info['sfreq']}")
    if len(raw.ch_names) != N_CHANNELS:
        problems.append(f"通道 {len(raw.ch_names)}")
    if trials != N_TRIALS:
        problems.append(f"试次 {trials}")
    detail = f"{len(raw.ch_names)} 通道、{raw.info['sfreq']:.0f} Hz、{trials} 试次"
    return FileCheck(path=path, present=True, valid=not problems, detail="；".join(problems) or detail)


def _check_labels(path: Path) -> FileCheck:
    if not path.exists():
        return FileCheck(path=path, present=False, valid=False, detail="缺失")
    try:
        labels = read_labels(path)
    except Exception as error:
        return FileCheck(path=path, present=True, valid=False, detail=f"无法读取：{error}")
    counts = np.bincount(labels, minlength=len(CUE_CLASSES))
    problems = []
    if len(labels) != N_TRIALS:
        problems.append(f"标签 {len(labels)}")
    if (counts != TRIALS_PER_CLASS).any():
        problems.append(f"类别分布 {counts.tolist()}")
    detail = f"{len(labels)} 个标签，每类 {TRIALS_PER_CLASS}"
    return FileCheck(path=path, present=True, valid=not problems, detail="；".join(problems) or detail)
