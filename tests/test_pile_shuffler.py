from __future__ import annotations

import json
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import pytest
from f9columnar.utils.pile_shuffler import BUCKETS, COMPLETE, LAYOUT, PileShuffler


def _write_pile(path: Path, ids: np.ndarray, padded: bool = False, shuffle_filter: bool = True) -> None:
    """A pile as the pile writer writes it, of the events `ids`: event `id` has `id % 4` jets, which carry its id."""
    events = np.zeros(len(ids), dtype=[("id", "i8"), ("weight", "f4")])
    events["id"] = ids
    events["weight"] = 0.5
    n_jets = ids % 4

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        lz4 = {"compression": hdf5plugin.LZ4(), "shuffle": shuffle_filter}
        file.create_dataset("events", data=events, chunks=(64,), maxshape=(None,), **lz4)
        file["events"].attrs["note"] = "kept"

        if padded:
            jets = np.where(np.arange(4) < n_jets[:, None], ids[:, None], -1)
            file.create_dataset("jets", data=jets, chunks=(64, 4), maxshape=(None, 4), **lz4)
        else:
            culens = np.concatenate([[0], np.cumsum(n_jets)])
            file.create_dataset("jets", data=np.repeat(ids, n_jets), chunks=(64,), maxshape=(None,), **lz4)
            file.create_dataset("jets_culens", data=culens, chunks=(64,), maxshape=(None,), **lz4)

        file.create_dataset("metadata", data=json.dumps({"padded": padded}))


def _read_piles(folder: Path) -> dict[str, np.ndarray]:
    """The ids of the events of every pile of a folder, once checked that every event has its own jets."""
    ids = {}
    for path in sorted(folder.glob("p*.hdf5")):
        with h5py.File(path) as file:
            events, jets = file["events"][:], file["jets"][:]
            if "jets_culens" in file:
                culens = file["jets_culens"][:]
                assert culens[0] == 0 and culens[-1] == len(jets)
                jets_of = [jets[start:end] for start, end in zip(culens[:-1], culens[1:])]
            else:
                jets_of = [row[row >= 0] for row in jets]

        for event, its_jets in zip(events, jets_of):
            assert len(its_jets) == event["id"] % 4
            assert np.all(its_jets == event["id"])

        ids[path.name] = events["id"]

    return ids


def _all(ids: dict[str, np.ndarray]) -> list[int]:
    return sorted(np.concatenate(list(ids.values())).tolist())


@pytest.mark.parametrize("padded", [False, True])
def test_every_pile_is_a_sample_of_the_folder(tmp_path: Path, padded: bool) -> None:
    sizes = [400, 120, 3, 77]  # pile 2 has fewer events than there are piles
    originals = [1000 * i + np.arange(size) for i, size in enumerate(sizes)]  # the thousands tell the pile
    for i, ids in enumerate(originals):
        _write_pile(tmp_path / f"p{i}.hdf5", ids, padded)

    PileShuffler(str(tmp_path), seed=1, n_workers=2).run()

    mixed = _read_piles(tmp_path)
    assert _all(mixed) == sorted(np.concatenate(originals).tolist())
    for ids in mixed.values():
        # an equal share of every old pile
        assert np.all(np.abs(np.bincount(ids // 1000, minlength=4) - np.array(sizes) / 4) < 1)
        assert not np.all(np.diff(ids) > 0)  # and shuffled

    assert not (tmp_path / BUCKETS).exists()


def test_folds_mix_on_their_own(tmp_path: Path) -> None:
    for fold in range(2):
        for i in range(3):
            _write_pile(tmp_path / f"fold_{fold}" / f"p{i}.hdf5", 10_000 * fold + 1000 * i + np.arange(50))

    PileShuffler(str(tmp_path), n_workers=2, glob_pattern="fold_*/p*.hdf5").run()

    for fold in range(2):
        mixed = _read_piles(tmp_path / f"fold_{fold}")
        assert _all(mixed) == sorted((10_000 * fold + 1000 * np.arange(3)[:, None] + np.arange(50)).ravel().tolist())
        for ids in mixed.values():
            assert set(ids % 10_000 // 1000) == {0, 1, 2}


def test_same_seed_same_mix(tmp_path: Path) -> None:
    for folder, seed in (("a", 7), ("b", 7), ("c", 8)):
        for i in range(3):
            _write_pile(tmp_path / folder / f"p{i}.hdf5", 1000 * i + np.arange(40))

        PileShuffler(str(tmp_path / folder), seed=seed, n_workers=2).run()

    a, b, c = (_read_piles(tmp_path / folder) for folder in "abc")
    assert all(np.array_equal(a[name], b[name]) for name in a)
    assert not all(np.array_equal(a[name], c[name]) for name in a)


def test_mix_keeps_the_layout_and_metadata(tmp_path: Path) -> None:
    for i in range(2):
        _write_pile(tmp_path / f"p{i}.hdf5", 1000 * i + np.arange(100))

    PileShuffler(str(tmp_path), n_workers=1).run()

    with h5py.File(tmp_path / "p0.hdf5") as file:
        assert json.loads(file["metadata"][()]) == {"padded": False}
        events = file["events"]
        assert events.chunks == (64,) and events.maxshape == (None,) and events.shuffle
        assert events.attrs["note"] == "kept"
        plist = events.id.get_create_plist()
        assert hdf5plugin.LZ4.filter_id in [plist.get_filter(k)[0] for k in range(plist.get_nfilters())]


def test_leftovers_of_a_stopped_run_are_cleared(tmp_path: Path) -> None:
    for i in range(2):
        _write_pile(tmp_path / f"p{i}.hdf5", 1000 * i + np.arange(30))

    # a run that stopped in the scatter
    (tmp_path / BUCKETS).mkdir()
    (tmp_path / BUCKETS / "p0.hdf5").write_text("written in part")

    PileShuffler(str(tmp_path), n_workers=1).run()

    assert _all(_read_piles(tmp_path)) == list(range(30)) + list(range(1000, 1030))
    assert not (tmp_path / BUCKETS).exists()


def test_a_run_stopped_in_the_gather_gathers_again(tmp_path: Path) -> None:
    # every bucket and the layout written, p0 written over in part, p1 not yet
    for i in range(2):
        _write_pile(tmp_path / BUCKETS / f"p{i}.hdf5", 1000 * i + np.arange(30))

    _write_pile(tmp_path / BUCKETS / LAYOUT, np.arange(0))
    (tmp_path / BUCKETS / COMPLETE).touch()
    (tmp_path / "p0.hdf5").write_text("written in part")
    _write_pile(tmp_path / "p1.hdf5", 5000 + np.arange(10))

    PileShuffler(str(tmp_path), n_workers=1).run()

    mixed = _read_piles(tmp_path)
    assert _all(mixed) == list(range(30)) + list(range(1000, 1030))
    assert all(len(ids) == 30 for ids in mixed.values())
    assert not (tmp_path / BUCKETS).exists()


@pytest.mark.parametrize("shuffle_filter", [False, True])
def test_the_mix_keeps_the_shuffle_filter_of_the_piles(tmp_path: Path, shuffle_filter: bool) -> None:
    for i in range(2):
        _write_pile(tmp_path / f"p{i}.hdf5", 1000 * i + np.arange(30), shuffle_filter=shuffle_filter)

    PileShuffler(str(tmp_path), n_workers=1).run()

    assert _all(_read_piles(tmp_path)) == list(range(30)) + list(range(1000, 1030))
    with h5py.File(tmp_path / "p0.hdf5") as file:
        assert all(file[name].shuffle == shuffle_filter for name in ("events", "jets", "jets_culens"))


def test_piles_of_other_datasets_stay_as_they_were(tmp_path: Path) -> None:
    _write_pile(tmp_path / "p0.hdf5", np.arange(20))
    _write_pile(tmp_path / "p1.hdf5", 1000 + np.arange(20), padded=True)

    with pytest.raises(ValueError, match="same datasets"):
        PileShuffler(str(tmp_path), n_workers=1).run()

    old = _read_piles(tmp_path)
    np.testing.assert_array_equal(old["p0.hdf5"], np.arange(20))
    np.testing.assert_array_equal(old["p1.hdf5"], 1000 + np.arange(20))
    assert not (tmp_path / BUCKETS / COMPLETE).exists()  # so the next run starts from the piles
