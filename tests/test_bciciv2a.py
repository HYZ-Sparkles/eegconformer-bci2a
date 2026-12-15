from pathlib import Path

import numpy as np
import pytest
import torch

import mne

from eegconformer_repro.bciciv2a import (
    CUE_EVENTS,
    MISSING_DATA_GUIDANCE,
    N_EEG_CHANNELS,
    N_TRIALS,
    SFREQ,
    WINDOW_OFFSET_SAMPLES,
    WINDOW_SAMPLES,
    Session,
    bandpass,
    check_dataset,
    check_subject,
    cue_labels,
    prepare_subject,
    read_labels,
    session_files,
    standardization,
    standardize,
    trial_onsets,
    windows_from_session,
)

TRIAL_SPACING = 2500
FIRST_TRIAL_ONSET = 1000


def synthetic_raw(
    n_trials: int = N_TRIALS, ramp: bool = False, scale: float = 1.0
) -> mne.io.RawArray:
    n_samples = FIRST_TRIAL_ONSET + n_trials * TRIAL_SPACING + TRIAL_SPACING
    if ramp:
        signal = np.tile(np.arange(n_samples, dtype=float), (25, 1))
    else:
        signal = np.random.default_rng(0).standard_normal((25, n_samples))
    signal = signal * scale
    ch_names = [f"EEG-{index}" for index in range(N_EEG_CHANNELS)] + [
        "EOG-left",
        "EOG-central",
        "EOG-right",
    ]
    ch_types = ["eeg"] * N_EEG_CHANNELS + ["eog"] * 3
    raw = mne.io.RawArray(signal, mne.create_info(ch_names, SFREQ, ch_types), verbose="ERROR")
    onsets = [FIRST_TRIAL_ONSET + index * TRIAL_SPACING for index in range(n_trials)]
    descriptions = []
    positions = []
    for index, onset in enumerate(onsets):
        positions += [onset, onset + WINDOW_OFFSET_SAMPLES]
        descriptions += ["768", CUE_EVENTS[index % len(CUE_EVENTS)]]
    raw.set_annotations(
        mne.Annotations(
            onset=[position / SFREQ for position in positions],
            duration=0.0,
            description=descriptions,
        )
    )
    return raw


def synthetic_labels(n_trials: int = N_TRIALS) -> np.ndarray:
    return (np.arange(n_trials) % len(CUE_EVENTS)).astype(np.int64)


def synthetic_session(n_trials: int = N_TRIALS, ramp: bool = False, scale: float = 1.0) -> Session:
    return Session(
        raw=synthetic_raw(n_trials=n_trials, ramp=ramp, scale=scale),
        labels=synthetic_labels(n_trials=n_trials),
    )


def test_window_drops_eog_channels():
    split = windows_from_session(synthetic_session())
    assert split.x.shape == (N_TRIALS, N_EEG_CHANNELS, WINDOW_SAMPLES)


def test_window_starts_500_samples_after_trial_start():
    session = synthetic_session(ramp=True)
    split = windows_from_session(session)
    first_onset = trial_onsets(session.raw)[0]
    assert split.x[0, 0, 0] == first_onset + WINDOW_OFFSET_SAMPLES
    assert split.x[0, 0, -1] == first_onset + WINDOW_OFFSET_SAMPLES + WINDOW_SAMPLES - 1
    assert split.x[-1, 0, 0] == trial_onsets(session.raw)[-1] + WINDOW_OFFSET_SAMPLES


def test_cue_events_map_to_left_hand_right_hand_feet_tongue():
    raw = synthetic_raw(n_trials=8)
    assert cue_labels(raw, trial_onsets(raw)).tolist() == [0, 1, 2, 3, 0, 1, 2, 3]


def test_labels_are_kept_with_the_window_they_belong_to():
    session = synthetic_session()
    split = windows_from_session(session)
    assert split.y.tolist() == session.labels.tolist()


def test_trial_count_must_match_label_count():
    with pytest.raises(ValueError):
        windows_from_session(Session(synthetic_raw(n_trials=4), synthetic_labels(n_trials=3)))


def test_passband_normalization_follows_author_formula():
    from eegconformer_repro.bciciv2a import passband_normalized

    assert passband_normalized() == pytest.approx([4 * 2 / 250, 40 * 2 / 250])


def test_bandpass_keeps_motor_rhythm_and_removes_out_of_band_drift():
    time = torch.arange(WINDOW_SAMPLES, dtype=torch.float64) / SFREQ
    motor = torch.sin(2 * torch.pi * 10.0 * time)
    drift = torch.sin(2 * torch.pi * 0.5 * time)
    signal = torch.stack([motor, drift]).unsqueeze(0)
    filtered = bandpass(signal)
    assert torch.std(filtered[0, 0, 200:-200]) > 0.8 * torch.std(motor[200:-200])
    assert torch.std(filtered[0, 1, 200:-200]) < 0.05 * torch.std(drift[200:-200])


def test_standardization_is_population_statistics():
    x = torch.arange(24, dtype=torch.float64).reshape(2, 3, 4)
    stats = standardization(x)
    assert stats.mean == pytest.approx(float(np.mean(x.numpy())))
    assert stats.std == pytest.approx(float(np.std(x.numpy())))


def test_session_one_is_standardized_to_zero_mean_and_unit_std():
    train = torch.randn(16, N_EEG_CHANNELS, WINDOW_SAMPLES, dtype=torch.float64) * 3 + 7
    standardized = standardize(train, standardization(train))
    assert float(standardized.mean()) == pytest.approx(0.0, abs=1e-12)
    assert float(standardized.std(unbiased=False)) == pytest.approx(1.0, abs=1e-12)


def test_session_two_is_standardized_with_session_one_statistics():
    train = torch.zeros(4, 2, 4, dtype=torch.float64) + 10.0
    train[0, 0, 0] = 12.0
    train[1, 1, 1] = 8.0
    test = torch.zeros(2, 2, 4, dtype=torch.float64) + 20.0
    stats = standardization(train)
    standardized_test = standardize(test, stats)
    assert float(standardized_test.mean()) == pytest.approx((20.0 - float(train.mean())) / stats.std)
    assert float(standardized_test.std(unbiased=False)) == pytest.approx(0.0)


def test_session_files_point_at_official_layout(tmp_path):
    files = session_files(tmp_path, "S01")
    assert files["train"].gdf == tmp_path / "BCICIV_2a_gdf" / "A01T.gdf"
    assert files["train"].labels == tmp_path / "true_labels" / "A01T.mat"
    assert files["test"].gdf == tmp_path / "BCICIV_2a_gdf" / "A01E.gdf"
    assert files["test"].labels == tmp_path / "true_labels" / "A01E.mat"


def test_check_reports_every_missing_file_and_prints_guidance(tmp_path):
    check = check_dataset(tmp_path)
    assert not check.ok
    assert len(check.files) == 36
    assert all(not item.present for item in check.files)
    assert "bbci.de/competition/download/competition_iv/BCICIV_2a_gdf.zip" in MISSING_DATA_GUIDANCE
    assert "bbci.de/competition/iv/results/ds2a/true_labels.zip" in MISSING_DATA_GUIDANCE


def test_check_flags_unreadable_gdf(tmp_path):
    files = session_files(tmp_path, "S01")
    files["train"].gdf.parent.mkdir(parents=True)
    files["train"].gdf.write_bytes(b"not a gdf")
    check = check_dataset(tmp_path)
    train_gdf = next(item for item in check.files if item.path == files["train"].gdf)
    assert train_gdf.present
    assert not train_gdf.valid
    assert not check.ok


def test_check_subject_only_covers_one_subject(tmp_path):
    check = check_subject(tmp_path, "S02")
    assert len(check.files) == 4
    assert all("A02" in item.path.name for item in check.files)


def test_check_flags_wrong_label_count(tmp_path):
    import scipy.io

    files = session_files(tmp_path, "S01")
    files["train"].labels.parent.mkdir(parents=True)
    scipy.io.savemat(files["train"].labels, {"classlabel": np.arange(1, 288).reshape(-1, 1)})
    check = check_dataset(tmp_path)
    train_labels = next(item for item in check.files if item.path == files["train"].labels)
    assert train_labels.present
    assert not train_labels.valid


def test_labels_are_zero_based(tmp_path):
    import scipy.io

    path = tmp_path / "A01T.mat"
    scipy.io.savemat(path, {"classlabel": np.repeat([1, 2, 3, 4], 2).reshape(-1, 1)})
    assert read_labels(path).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


def test_prepare_subject_returns_288_trials_per_session_with_balanced_classes():
    prepared = prepare_subject(synthetic_session(), synthetic_session())
    train, test = prepared.windows.train, prepared.windows.test
    assert train.x.shape == (N_TRIALS, N_EEG_CHANNELS, WINDOW_SAMPLES)
    assert test.x.shape == (N_TRIALS, N_EEG_CHANNELS, WINDOW_SAMPLES)
    assert train.x.dtype == torch.float32
    assert prepared.report["source"] == "bciciv2a"
    assert prepared.report["sessions"]["train"]["trials"] == N_TRIALS
    assert prepared.report["sessions"]["train"]["class_counts"] == {
        "左手": 72,
        "右手": 72,
        "双脚": 72,
        "舌": 72,
    }


def test_prepare_subject_standardizes_with_session_one_statistics():
    prepared = prepare_subject(synthetic_session(), synthetic_session(scale=2.0))
    train_x = prepared.windows.train.x.double()
    test_x = prepared.windows.test.x.double()
    mean = prepared.report["standardization"]["mean"]
    std = prepared.report["standardization"]["std"]
    assert float(train_x.mean()) == pytest.approx(0.0, abs=1e-6)
    assert float(train_x.std(unbiased=False)) == pytest.approx(1.0, abs=1e-6)
    assert float(test_x.std(unbiased=False)) == pytest.approx(2.0, abs=1e-6)
    assert float(test_x.mean()) == pytest.approx(mean / std, abs=1e-6)
    assert prepared.report["standardization"]["source"] == "会话 1 全部试次、全部通道、全部采样点"


def test_prepare_subject_reports_bandpass_settings():
    prepared = prepare_subject(synthetic_session(n_trials=8), synthetic_session(n_trials=8))
    assert prepared.report["bandpass"]["passband_hz"] == [4.0, 40.0]
    assert prepared.report["bandpass"]["order"] == 6
    assert prepared.report["bandpass"]["stopband_db"] == 60
    assert prepared.report["sessions"]["train"]["cue_agreement"] == 1.0


def test_data_check_command_reports_missing_files_and_prints_guidance(tmp_path):
    import io

    from eegconformer_repro.cli import main

    output = io.StringIO()
    assert main(["data", "check", "--data-root", str(tmp_path)], output) == 1
    printed = output.getvalue()
    assert "缺失" in printed
    assert "true_labels.zip" in printed


def test_data_check_command_confirms_complete_data():
    import io

    data_root = Path(__file__).resolve().parents[1] / "data"
    if not (data_root / "BCICIV_2a_gdf" / "A09E.gdf").exists():
        pytest.skip("真实数据不在本机")

    from eegconformer_repro.cli import main

    output = io.StringIO()
    assert main(["data", "check"], output) == 0
    assert "数据完整" in output.getvalue()


def test_data_prepare_command_refuses_incomplete_data(tmp_path):
    import io

    from eegconformer_repro.cli import main

    output = io.StringIO()
    assert main(["data", "prepare", "--data-root", str(tmp_path)], output) == 1
    assert "true_labels.zip" in output.getvalue()


def test_train_command_points_at_guidance_when_data_is_missing(tmp_path):
    import io

    from eegconformer_repro.cli import main

    output = io.StringIO()
    exit_code = main(
        [
            "train",
            "--subject",
            "S01",
            "--seed",
            "0",
            "--epochs",
            "1",
            "--tiny-model",
            "--data-root",
            str(tmp_path),
            "--output",
            str(tmp_path / "out"),
        ],
        output,
    )
    assert exit_code == 1
    assert "true_labels.zip" in output.getvalue()


def test_train_command_points_at_guidance_when_strict_data_is_missing(tmp_path, monkeypatch):
    import io

    from eegconformer_repro import cli

    monkeypatch.setattr(cli, "repo_root", lambda: tmp_path)
    output = io.StringIO()
    exit_code = cli.main(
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
            str(tmp_path / "results"),
        ],
        output,
    )

    assert exit_code == 1
    text = output.getvalue()
    assert "data.sha256" not in text
    assert "缺 36 / 36 个文件" in text
    assert "true_labels.zip" in text
    assert not (tmp_path / "results").exists()


def test_train_command_rejects_unknown_subject(tmp_path):
    import io

    from eegconformer_repro.cli import main

    output = io.StringIO()
    exit_code = main(
        ["train", "--subject", "S10", "--seed", "0", "--epochs", "1", "--data-root", str(tmp_path)],
        output,
    )
    assert exit_code == 1
    assert "S10" in output.getvalue()
    assert "S09" in output.getvalue()


def test_load_windows_reads_real_gdf_for_s01():
    data_root = Path(__file__).resolve().parents[1] / "data"
    if not (data_root / "BCICIV_2a_gdf" / "A01T.gdf").exists():
        pytest.skip("真实数据不在本机")

    from eegconformer_repro.bciciv2a import load_windows

    prepared = load_windows(data_root, "S01")
    assert prepared.windows.train.x.shape == (N_TRIALS, N_EEG_CHANNELS, WINDOW_SAMPLES)
    assert prepared.windows.test.x.shape == (N_TRIALS, N_EEG_CHANNELS, WINDOW_SAMPLES)
    assert prepared.report["sessions"]["train"]["cue_agreement"] == 1.0
