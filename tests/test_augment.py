import numpy as np
import pytest
import torch

from eegconformer_repro.augment import METHOD, segment_and_recombine
from eegconformer_repro.data import Split

N_CHANS = 2
N_TIMES = 1000
SEGMENTS = 8
SEGMENT = N_TIMES // SEGMENTS
N_CLASSES = 4
BATCH = 72


def marked_trials(n_per_class: int = 10) -> Split:
    labels = torch.arange(N_CLASSES).repeat_interleave(n_per_class)
    x = torch.zeros(len(labels), N_CHANS, N_TIMES, dtype=torch.float64)
    for trial, category in enumerate(labels.tolist()):
        for segment in range(SEGMENTS):
            x[trial, :, segment * SEGMENT : (segment + 1) * SEGMENT] = (
                category * 1_000_000 + trial * 10 + segment
            )
    return Split(x=x, y=labels)


def recombined(split: Split, seed: int = 0, **overrides) -> Split:
    arguments = {"n_augmented": BATCH, "n_classes": N_CLASSES, "segments": SEGMENTS}
    arguments.update(overrides)
    return segment_and_recombine(split, rng=np.random.RandomState(seed), **arguments)


def decode(augmented: torch.Tensor) -> list[tuple[int, int, int]]:
    decoded = []
    for trial in range(len(augmented)):
        for segment in range(SEGMENTS):
            value = int(augmented[trial, 0, segment * SEGMENT])
            decoded.append((value // 1_000_000, value // 10 % 100_000, value % 10))
    return decoded


def test_augmented_batch_has_batch_size_trials_split_evenly_over_classes():
    augmented = recombined(marked_trials())

    assert len(augmented.x) == BATCH
    assert len(augmented.y) == BATCH
    assert torch.bincount(augmented.y, minlength=N_CLASSES).tolist() == [18, 18, 18, 18]


def test_augmented_trials_have_the_shape_of_the_source_trials():
    source = marked_trials()
    augmented = recombined(source)

    assert augmented.x.shape == (BATCH, N_CHANS, N_TIMES)
    assert augmented.x.dtype == source.x.dtype
    assert augmented.y.dtype == source.y.dtype


def test_each_segment_keeps_its_position_and_comes_from_a_trial_of_the_same_class():
    source = marked_trials()
    augmented = recombined(source)

    class_of_trial = {trial: category for trial, category in enumerate(source.y.tolist())}
    for row, (source_class, source_trial, source_segment) in enumerate(decode(augmented.x)):
        label = int(augmented.y[row // SEGMENTS])
        assert source_class == label
        assert class_of_trial[source_trial] == label
        assert source_segment == row % SEGMENTS


def test_augmented_trials_are_shuffled_across_classes():
    augmented = recombined(marked_trials())

    assert augmented.y.tolist() != sorted(augmented.y.tolist())


def test_same_seed_reproduces_the_augmented_batch():
    source = marked_trials()
    first = recombined(source, seed=7)
    second = recombined(source, seed=7)

    assert torch.equal(first.x, second.x)
    assert torch.equal(first.y, second.y)


def test_different_seeds_pick_different_segments():
    source = marked_trials()

    assert not torch.equal(recombined(source, seed=0).x, recombined(source, seed=1).x)


def test_single_trial_per_class_is_used_for_every_segment_of_its_class():
    augmented = recombined(marked_trials(n_per_class=1))

    for source_class, source_trial, source_segment in decode(augmented.x):
        assert source_trial == source_class
        assert source_segment in range(SEGMENTS)


def test_rejects_segment_count_that_does_not_divide_the_window():
    with pytest.raises(ValueError, match="1000"):
        recombined(marked_trials(), segments=7)


def test_rejects_augmented_batch_smaller_than_the_class_count():
    with pytest.raises(ValueError, match="3"):
        recombined(marked_trials(), n_augmented=3)


def test_rejects_classes_without_training_trials():
    source = marked_trials()
    with pytest.raises(ValueError, match="类别 1"):
        recombined(Split(x=source.x[:10], y=source.y[:10]))


def test_method_name_follows_the_glossary():
    assert METHOD == "segment-and-recombination"
