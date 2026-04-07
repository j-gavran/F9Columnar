from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from f9columnar.utils.pile_shuffler import PileShuffler, shuffle_pile


def _create_flat_pile(path: Path, n_events: int = 100) -> dict[str, np.ndarray]:
    """Create a pile with flat events + padded jagged datasets."""
    rng = np.random.default_rng(0)

    events_dtype = np.dtype([("label", "i4"), ("weight", "f4"), ("pt", "f4")])
    events = np.zeros(n_events, dtype=events_dtype)
    events["label"] = np.arange(n_events)  # unique IDs for tracking
    events["weight"] = rng.random(n_events).astype("f4")
    events["pt"] = rng.random(n_events).astype("f4")

    jets = rng.random((n_events, 6)).astype("f4")

    with h5py.File(path, "w") as f:
        f.create_dataset("events", data=events)
        f.create_dataset("jets", data=jets)

    return {"events": events, "jets": jets}


def _create_varlen_pile(path: Path, n_events: int = 100) -> dict[str, np.ndarray]:
    """Create a pile with flat events + varlen packed datasets."""
    rng = np.random.default_rng(0)

    events_dtype = np.dtype([("label", "i4"), ("weight", "f4")])
    events = np.zeros(n_events, dtype=events_dtype)
    events["label"] = np.arange(n_events)
    events["weight"] = rng.random(n_events).astype("f4")

    # Variable-length jets: 1-5 jets per event
    lengths = rng.integers(1, 6, size=n_events)
    culens = np.zeros(n_events + 1, dtype="i8")
    np.cumsum(lengths, out=culens[1:])
    total = int(culens[-1])
    packed = rng.random(total).astype("f4")

    with h5py.File(path, "w") as f:
        f.create_dataset("events", data=events)
        f.create_dataset("jets", data=packed, maxshape=(None,))
        f.create_dataset("jets_culens", data=culens, maxshape=(None,))

    return {"events": events, "jets": packed, "jets_culens": culens}


class TestShufflePileFlat:
    """Tests for shuffle_pile with flat + padded jagged data."""

    def test_all_events_preserved(self, tmp_path):
        original = _create_flat_pile(tmp_path / "p0.hdf5")
        shuffle_pile(tmp_path / "p0.hdf5", seed=42)

        with h5py.File(tmp_path / "p0.hdf5") as f:
            shuffled_events = f["events"][:]

        # Same set of labels
        assert set(original["events"]["label"]) == set(shuffled_events["label"])

    def test_order_changed(self, tmp_path):
        _create_flat_pile(tmp_path / "p0.hdf5")
        shuffle_pile(tmp_path / "p0.hdf5", seed=42)

        with h5py.File(tmp_path / "p0.hdf5") as f:
            shuffled_labels = f["events"]["label"]

        assert not np.array_equal(shuffled_labels, np.arange(100))

    def test_features_aligned_with_labels(self, tmp_path):
        original = _create_flat_pile(tmp_path / "p0.hdf5")
        shuffle_pile(tmp_path / "p0.hdf5", seed=42)

        with h5py.File(tmp_path / "p0.hdf5") as f:
            shuffled_events = f["events"][:]
            shuffled_jets = f["jets"][:]

        # For each shuffled event, check that jets match the original
        for i, label in enumerate(shuffled_events["label"]):
            np.testing.assert_array_equal(shuffled_jets[i], original["jets"][label])

    def test_deterministic_with_same_seed(self, tmp_path):
        _create_flat_pile(tmp_path / "p0.hdf5")
        _create_flat_pile(tmp_path / "p1.hdf5")

        shuffle_pile(tmp_path / "p0.hdf5", seed=42)
        shuffle_pile(tmp_path / "p1.hdf5", seed=42)

        with h5py.File(tmp_path / "p0.hdf5") as f0, h5py.File(tmp_path / "p1.hdf5") as f1:
            np.testing.assert_array_equal(f0["events"][:], f1["events"][:])


class TestShufflePileVarlen:
    """Tests for shuffle_pile with varlen packed data."""

    def test_all_events_preserved(self, tmp_path):
        original = _create_varlen_pile(tmp_path / "p0.hdf5")
        shuffle_pile(tmp_path / "p0.hdf5", seed=42)

        with h5py.File(tmp_path / "p0.hdf5") as f:
            shuffled_events = f["events"][:]

        assert set(original["events"]["label"]) == set(shuffled_events["label"])

    def test_culens_consistent(self, tmp_path):
        _create_varlen_pile(tmp_path / "p0.hdf5", n_events=50)
        shuffle_pile(tmp_path / "p0.hdf5", seed=42)

        with h5py.File(tmp_path / "p0.hdf5") as f:
            culens = f["jets_culens"][:]
            packed = f["jets"][:]

        # culens should start at 0 and end at len(packed)
        assert culens[0] == 0
        assert culens[-1] == len(packed)
        # culens should be monotonically non-decreasing
        assert np.all(np.diff(culens) >= 0)

    def test_varlen_data_aligned(self, tmp_path):
        original = _create_varlen_pile(tmp_path / "p0.hdf5", n_events=20)
        shuffle_pile(tmp_path / "p0.hdf5", seed=42)

        with h5py.File(tmp_path / "p0.hdf5") as f:
            shuffled_events = f["events"][:]
            shuffled_culens = f["jets_culens"][:]
            shuffled_packed = f["jets"][:]

        orig_culens = original["jets_culens"]
        orig_packed = original["jets"]

        for i, label in enumerate(shuffled_events["label"]):
            orig_jets = orig_packed[orig_culens[label] : orig_culens[label + 1]]
            shuf_jets = shuffled_packed[shuffled_culens[i] : shuffled_culens[i + 1]]
            np.testing.assert_array_equal(shuf_jets, orig_jets)


class TestPileShuffler:
    """Tests for the PileShuffler class."""

    def test_shuffles_all_piles(self, tmp_path):
        originals = {}
        for i in range(3):
            name = f"p{i}.hdf5"
            originals[name] = _create_flat_pile(tmp_path / name, n_events=50)

        shuffler = PileShuffler(str(tmp_path), seed=42, n_workers=1, overwrite=True)
        shuffler.run()

        for i in range(3):
            with h5py.File(tmp_path / f"p{i}.hdf5") as f:
                labels = f["events"]["label"]
                # Order should be changed
                assert not np.array_equal(labels, np.arange(50))
                # All events preserved
                assert set(labels) == set(range(50))
