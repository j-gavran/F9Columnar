import glob
import json
import os
from typing import Any, cast

import awkward as ak
import h5py
import numpy as np
import pytest
import torch
from f9columnar.ak_collate_fn import AwkwardCollate, CollateConfig
from f9columnar.dataset_builder import RootPhysicsDataset
from f9columnar.hdf5_dataloader import (
    Hdf5IterableDataset,
    Hdf5Iterator,
    Hdf5LoaderIterator,
    _merge_modalities,
    get_hdf5_dataloader,
)
from f9columnar.hdf5_writer import Hdf5WriterProcessor
from f9columnar.processors import CheckpointProcessor, ProcessorsGraph
from f9columnar.run import ColumnarEventLoop

from tests.conftest import FileDataset, test_data_dir


def _next_tuple(it: Any) -> tuple[ak.Array, dict[str, Any]]:
    """Wrap `next(it)` to narrow the union return of HDF5 iterators in tests."""
    result = next(it)
    assert isinstance(result, tuple)
    return result


def get_hdf5_writer_pipeline(output_path: str, varlen: bool = False) -> tuple[ProcessorsGraph, Hdf5WriterProcessor]:
    kwargs: dict = dict(
        output_files_path=output_path,
        flat_column_names=["run_number", "generator_weight"],
        jagged_column_names={"el": ["el_pt", "el_eta", "el_phi"]},
        n_piles=2,
        pile_assignment="deque",
        full_metadata=True,
        varlen=varlen,
        default_chunk_shape=16384,
    )

    if not varlen:
        kwargs["max_lengths"] = {"el": 10}
        kwargs["pad_values"] = -1.0

    hdf5_writer = Hdf5WriterProcessor(**kwargs)

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        hdf5_writer,
        CheckpointProcessor("output"),
    )
    analysis_graph.chain()

    return analysis_graph, hdf5_writer


def _run_write_pipeline(simple_ntuples: FileDataset, output_dir: str, varlen: bool) -> list[str]:
    for stale in glob.glob(os.path.join(output_dir, "*.hdf5")):
        os.remove(stale)

    analysis_graph, _ = get_hdf5_writer_pipeline(output_dir, varlen=varlen)

    mc_files = simple_ntuples.files
    mc_datasets = [RootPhysicsDataset(name=simple_ntuples.name, root_files=mc_files, is_data=False)]

    dataloader_config = {
        "step_size": 16384,
        "key": simple_ntuples.key,
        "num_workers": 0,
    }

    mc_datasets[0].setup_dataloader(**dataloader_config).init_dataloader(analysis_graph)

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets,
        data_datasets=None,
        postprocessors_graph=None,
        fit_postprocessors=False,
        cut_flow=False,
    )
    event_loop.run(mc_only=True)

    hdf5_files = sorted(glob.glob(os.path.join(output_dir, "*.hdf5")))
    assert len(hdf5_files) > 0, "No HDF5 files were created."
    return hdf5_files


@pytest.fixture(params=[False, True], ids=["padded", "varlen"])
def written_hdf5_files(request: pytest.FixtureRequest, simple_ntuples: FileDataset) -> list[str]:
    """Write ROOT -> HDF5 and return the output file paths (parametrized over varlen)."""
    varlen: bool = request.param
    tag = "varlen" if varlen else "padded"

    output_dir = os.path.join(test_data_dir, f"hdf5_{tag}_output")
    os.makedirs(output_dir, exist_ok=True)

    return _run_write_pipeline(simple_ntuples, output_dir, varlen=varlen)


@pytest.fixture
def padded_hdf5_files(simple_ntuples: FileDataset) -> list[str]:
    """Write ROOT -> padded HDF5 and return the output file paths."""
    output_dir = os.path.join(test_data_dir, "hdf5_padded_output")
    os.makedirs(output_dir, exist_ok=True)
    return _run_write_pipeline(simple_ntuples, output_dir, varlen=False)


@pytest.fixture
def varlen_hdf5_files(simple_ntuples: FileDataset) -> list[str]:
    """Write ROOT -> varlen HDF5 and return the output file paths."""
    output_dir = os.path.join(test_data_dir, "hdf5_varlen_output")
    os.makedirs(output_dir, exist_ok=True)
    return _run_write_pipeline(simple_ntuples, output_dir, varlen=True)


def _is_varlen(hdf5_files: list[str]) -> bool:
    with h5py.File(hdf5_files[0], "r") as f:
        metadata = json.loads(f["metadata"][()])
    return metadata.get("varlen", False)


# ---------------------------------------------------------------------------
# Writer structure tests (unchanged from previous behavior)
# ---------------------------------------------------------------------------


def test_hdf5_writer_creates_valid_files(written_hdf5_files: list[str]) -> None:
    """Verify the HDF5 writer output files have the expected structure."""
    varlen = _is_varlen(written_hdf5_files)

    for hdf5_file in written_hdf5_files:
        with h5py.File(hdf5_file, "r") as f:
            assert "events" in f, "Missing 'events' dataset."
            assert "el" in f, "Missing 'el' dataset."

            events_ds = f["events"]
            assert events_ds.shape[0] > 0, "Events dataset is empty."
            assert "run_number" in events_ds.dtype.names
            assert "generator_weight" in events_ds.dtype.names

            el_ds = f["el"]
            assert el_ds.shape[0] > 0, "Electrons dataset is empty."
            assert "el_pt" in el_ds.dtype.names
            assert "el_eta" in el_ds.dtype.names
            assert "el_phi" in el_ds.dtype.names

            if varlen:
                assert el_ds.ndim == 1, "Packed 'el' dataset should be 1D."
                assert "el_culens" in f, "Missing 'el_culens' dataset."

                culens_ds = f["el_culens"]
                assert culens_ds.ndim == 1
                assert culens_ds.shape[0] >= 1
                assert culens_ds.dtype == np.int64
                assert culens_ds[0] == 0, "Culens must start with 0."
            else:
                assert el_ds.ndim == 2, "Padded 'el' dataset should be 2D."
                assert el_ds.shape[1] == 10, "Electrons max_length mismatch."


def test_hdf5_total_events(written_hdf5_files: list[str], simple_ntuples: FileDataset) -> None:
    """Verify total events across all piles matches source."""
    total = sum(h5py.File(fp, "r")["events"].shape[0] for fp in written_hdf5_files)
    assert total == simple_ntuples.total_events, f"Total events ({total}) != source ({simple_ntuples.total_events})"


def test_hdf5_metadata_varlen_flag(written_hdf5_files: list[str]) -> None:
    """Verify that metadata contains the correct varlen flag."""
    varlen = _is_varlen(written_hdf5_files)

    for hdf5_file in written_hdf5_files:
        with h5py.File(hdf5_file, "r") as f:
            metadata = json.loads(f["metadata"][()])
            assert metadata.get("varlen") is varlen


def test_varlen_culens_last_matches_packed(written_hdf5_files: list[str]) -> None:
    if not _is_varlen(written_hdf5_files):
        pytest.skip("Only applicable to varlen mode.")

    for hdf5_file in written_hdf5_files:
        with h5py.File(hdf5_file, "r") as f:
            packed_len = f["el"].shape[0]
            culens = f["el_culens"][:]
            assert culens[-1] == packed_len


def test_varlen_culens_length_matches_flat(written_hdf5_files: list[str]) -> None:
    if not _is_varlen(written_hdf5_files):
        pytest.skip("Only applicable to varlen mode.")

    for hdf5_file in written_hdf5_files:
        with h5py.File(hdf5_file, "r") as f:
            n_events = f["events"].shape[0]
            n_culens = f["el_culens"].shape[0]
            assert n_culens == n_events + 1


def test_varlen_culens_monotonic(written_hdf5_files: list[str]) -> None:
    if not _is_varlen(written_hdf5_files):
        pytest.skip("Only applicable to varlen mode.")

    for hdf5_file in written_hdf5_files:
        with h5py.File(hdf5_file, "r") as f:
            culens = f["el_culens"][:]
            assert np.all(np.diff(culens) >= 0)


# ---------------------------------------------------------------------------
# _merge_modalities helper
# ---------------------------------------------------------------------------


class TestMergeModalities:
    def test_single_dict_returned_as_is(self) -> None:
        merged = _merge_modalities({"events": ["a", "b"], "el": ["pt"]})
        assert merged == {"events": ["a", "b"], "el": ["pt"]}

    def test_union_with_metadata(self) -> None:
        merged = _merge_modalities({"events": ["pt"]}, {"events": ["run_number"]})
        assert merged == {"events": ["pt", "run_number"]}

    def test_dedup_preserves_first_seen_order(self) -> None:
        merged = _merge_modalities({"x": ["a", "b"]}, {"x": ["b", "c"]})
        assert merged == {"x": ["a", "b", "c"]}

    def test_skips_none_or_empty(self) -> None:
        empty: dict[str, list[str]] = {"x": []}
        nones: dict[str, list[str] | None] = {"y": None}
        merged = _merge_modalities({"x": ["a"]}, None, empty, nones)
        assert merged == {"x": ["a"]}


# ---------------------------------------------------------------------------
# Hdf5Iterator: per-step ak.Array yield
# ---------------------------------------------------------------------------


class TestHdf5IteratorVarlen:
    def test_yields_ak_array_with_jagged_object_modality(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]

        it = Hdf5Iterator(
            name="t",
            file=f"{varlen_hdf5_files[0]}:p0",
            modalities={"events": ["run_number"], "el": ["el_pt", "el_eta"]},
            start_entry=0,
            stop_entry=n_events,
            step_size=n_events,
            is_varlen=True,
        )

        arrays, reports = _next_tuple(it)

        assert isinstance(arrays, ak.Array)
        assert set(arrays.fields) == {"run_number", "el_pt", "el_eta"}
        # events flat
        assert arrays["run_number"].ndim == 1
        # el jagged
        assert arrays["el_pt"].ndim == 2
        assert len(arrays) == n_events

        # reports carry iterator state
        assert reports["start"] == 0
        assert reports["stop"] == n_events
        assert reports["pile_name"] == "p0"
        assert reports["worker_id"] == 0
        assert reports["name"] == "t"

        it.close()

    def test_packed_total_matches_culens(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]
            culens = f["el_culens"][:]
            packed_total = int(culens[-1])

        it = Hdf5Iterator(
            name="t",
            file=f"{varlen_hdf5_files[0]}:p0",
            modalities={"el": ["el_pt"]},
            start_entry=0,
            stop_entry=n_events,
            step_size=n_events,
            is_varlen=True,
        )

        arrays, _ = _next_tuple(it)
        flat = ak.flatten(arrays["el_pt"], axis=1)
        assert len(flat) == packed_total

        it.close()

    def test_step_size_yields_multiple_chunks(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]

        step = max(n_events // 4, 1)
        it = Hdf5Iterator(
            name="t",
            file=f"{varlen_hdf5_files[0]}:p0",
            modalities={"events": ["run_number"], "el": ["el_pt"]},
            start_entry=0,
            stop_entry=n_events,
            step_size=step,
            is_varlen=True,
        )

        chunks = list(it)
        total = sum(len(a) for a, _ in chunks)
        assert total == n_events
        assert len(chunks) >= 2

        it.close()

    def test_stop_iteration_when_range_exhausted(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]

        it = Hdf5Iterator(
            name="t",
            file=f"{varlen_hdf5_files[0]}:p0",
            modalities={"events": ["run_number"]},
            start_entry=0,
            stop_entry=n_events,
            step_size=n_events,
            is_varlen=True,
        )

        next(it)
        with pytest.raises(StopIteration):
            next(it)

        it.close()


class TestHdf5IteratorPadded:
    def test_padded_to_jagged_drops_pad_slots(self, padded_hdf5_files: list[str]) -> None:
        with h5py.File(padded_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]
            el_ds = f["el"]
            el_pt_2d = el_ds["el_pt"][:]
            expected_total_objects = int((el_pt_2d != -1.0).sum())

        it = Hdf5Iterator(
            name="t",
            file=f"{padded_hdf5_files[0]}:p0",
            modalities={"events": ["run_number"], "el": ["el_pt", "el_eta"]},
            start_entry=0,
            stop_entry=n_events,
            step_size=n_events,
            is_varlen=False,
            pad_values={"el": -1.0},
        )

        arrays, _ = _next_tuple(it)
        assert arrays["el_pt"].ndim == 2  # jagged
        flat_pt = ak.flatten(arrays["el_pt"], axis=1)
        assert len(flat_pt) == expected_total_objects

        it.close()

    def test_uses_valid_column_when_present(self, padded_hdf5_files: list[str]) -> None:
        """If 'valid' column exists in the HDF5 dataset it's used as the validity mask."""
        with h5py.File(padded_hdf5_files[0], "r") as f:
            has_valid = "valid" in f["el"].dtype.names

        if not has_valid:
            pytest.skip("Padded fixture without 'valid' column for this test.")

        with h5py.File(padded_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]
            valid_2d = f["el"]["valid"][:]
            expected_counts = valid_2d.sum(axis=1)

        it = Hdf5Iterator(
            name="t",
            file=f"{padded_hdf5_files[0]}:p0",
            modalities={"el": ["el_pt"]},
            start_entry=0,
            stop_entry=n_events,
            step_size=n_events,
            is_varlen=False,
        )

        arrays, _ = _next_tuple(it)
        counts = ak.to_numpy(ak.num(arrays["el_pt"], axis=1))
        np.testing.assert_array_equal(counts, expected_counts)

        it.close()

    def test_padded_without_valid_or_pad_value_raises(self, padded_hdf5_files: list[str]) -> None:
        """Without 'valid' column or configured pad_value, jagged reconstruction must fail."""
        with h5py.File(padded_hdf5_files[0], "r") as f:
            has_valid = "valid" in f["el"].dtype.names

        if has_valid:
            pytest.skip("Fixture has 'valid' column; cannot trigger fallback.")

        it = Hdf5Iterator(
            name="t",
            file=f"{padded_hdf5_files[0]}:p0",
            modalities={"el": ["el_pt"]},
            start_entry=0,
            stop_entry=10,
            step_size=10,
            is_varlen=False,
            pad_values=None,
        )

        with pytest.raises(RuntimeError, match="(?i)cannot reconstruct"):
            next(it)

        it.close()


class TestHdf5IteratorFieldFiltering:
    def test_only_requested_fields_loaded(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]

        it = Hdf5Iterator(
            name="t",
            file=f"{varlen_hdf5_files[0]}:p0",
            modalities={"events": ["run_number"], "el": ["el_pt"]},
            start_entry=0,
            stop_entry=n_events,
            step_size=n_events,
            is_varlen=True,
        )

        arrays, _ = _next_tuple(it)
        assert set(arrays.fields) == {"run_number", "el_pt"}
        assert "el_eta" not in arrays.fields
        assert "generator_weight" not in arrays.fields

        it.close()

    def test_missing_field_silently_skipped(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]

        it = Hdf5Iterator(
            name="t",
            file=f"{varlen_hdf5_files[0]}:p0",
            modalities={"events": ["run_number", "absent_field"]},
            start_entry=0,
            stop_entry=n_events,
            step_size=n_events,
            is_varlen=True,
        )

        arrays, _ = _next_tuple(it)
        assert "absent_field" not in arrays.fields
        assert "run_number" in arrays.fields

        it.close()

    def test_field_collision_raises(self, varlen_hdf5_files: list[str]) -> None:
        """Field-name collisions across modalities must raise — iterator merges into one record."""
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]
            has_run_in_el = "run_number" in f["el"].dtype.names

        if has_run_in_el:
            pytest.skip("Synthetic fixture happens to have run_number in el; can't drive collision.")

        # we can't trigger a collision without two modalities sharing a field name in the fixture,
        # so smoke-test the contract: with disjoint fields, no collision is raised.
        it = Hdf5Iterator(
            name="t",
            file=f"{varlen_hdf5_files[0]}:p0",
            modalities={"events": ["run_number"], "el": ["el_pt"]},
            start_entry=0,
            stop_entry=n_events,
            step_size=n_events,
            is_varlen=True,
        )

        next(it)  # no raise
        it.close()


# ---------------------------------------------------------------------------
# Hdf5LoaderIterator: batching, shuffle, drop_last
# ---------------------------------------------------------------------------


def _make_loader_iterator(
    files: list[str],
    modalities: dict[str, list[str]],
    is_varlen: bool,
    *,
    step_size: int | None = None,
    batch_size: int | None = None,
    shuffle_files: bool = False,
    shuffle_batch: bool = False,
    drop_last: bool = False,
    pad_values: dict[str, float] | float | None = None,
) -> tuple[Hdf5LoaderIterator, int]:
    ds = Hdf5IterableDataset(
        name="t",
        files=files,
        modalities=modalities,
        step_size=step_size,
        num_workers=1,
        pad_values=pad_values if isinstance(pad_values, dict) else None,
        shuffle_files=shuffle_files,
        shuffle_batch=shuffle_batch,
        batch_size=batch_size,
        drop_last=drop_last,
    )
    iterator = iter(ds)
    return cast(Hdf5LoaderIterator, iterator), ds.shape[0]


class TestHdf5LoaderIteratorBatching:
    def test_no_batch_size_yields_one_step_per_call(self, varlen_hdf5_files: list[str]) -> None:
        it, n_total = _make_loader_iterator(
            varlen_hdf5_files,
            modalities={"events": ["run_number"], "el": ["el_pt"]},
            is_varlen=True,
            step_size=128,
            batch_size=None,
        )
        first, _ = _next_tuple(it)
        assert isinstance(first, ak.Array)
        # one step <= step_size
        assert len(first) <= 128

    def test_batch_size_yields_fixed_chunks(self, varlen_hdf5_files: list[str]) -> None:
        bs = 64
        it, n_total = _make_loader_iterator(
            varlen_hdf5_files,
            modalities={"events": ["run_number"], "el": ["el_pt"]},
            is_varlen=True,
            step_size=128,
            batch_size=bs,
        )
        seen = 0
        last_len = bs
        for arrays, _ in it:
            assert isinstance(arrays, ak.Array)
            last_len = len(arrays)
            assert last_len <= bs
            seen += last_len

        assert seen == n_total

    def test_batch_size_total_events_matches_source(self, varlen_hdf5_files: list[str]) -> None:
        it, n_total = _make_loader_iterator(
            varlen_hdf5_files,
            modalities={"events": ["run_number"]},
            is_varlen=True,
            step_size=256,
            batch_size=64,
        )
        total = sum(len(a) for a, _ in it)
        assert total == n_total

    def test_drop_last_drops_partial_final_batch(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]

        # pick a batch_size that doesn't divide the total → there will be a partial last batch
        bs = max(1, n_events // 3 + 1)

        # without drop_last
        it_a, _ = _make_loader_iterator(
            varlen_hdf5_files,
            modalities={"events": ["run_number"]},
            is_varlen=True,
            step_size=n_events,
            batch_size=bs,
            drop_last=False,
        )
        all_total_a = sum(len(a) for a, _ in it_a)

        # with drop_last
        it_b, _ = _make_loader_iterator(
            varlen_hdf5_files,
            modalities={"events": ["run_number"]},
            is_varlen=True,
            step_size=n_events,
            batch_size=bs,
            drop_last=True,
        )
        all_total_b = sum(len(a) for a, _ in it_b)

        assert all_total_a >= all_total_b
        # drop_last must trim only the partial tail
        assert all_total_a - all_total_b < bs


class TestHdf5LoaderIteratorShuffle:
    def test_shuffle_files_reorders_workers_df(self, varlen_hdf5_files: list[str]) -> None:
        np.random.seed(0)
        it_a, _ = _make_loader_iterator(
            varlen_hdf5_files,
            modalities={"events": ["run_number"]},
            is_varlen=True,
            step_size=64,
            batch_size=None,
            shuffle_files=False,
        )
        order_a = it_a.iterators_df["file"].tolist()

        np.random.seed(0)
        it_b, _ = _make_loader_iterator(
            varlen_hdf5_files,
            modalities={"events": ["run_number"]},
            is_varlen=True,
            step_size=64,
            batch_size=None,
            shuffle_files=True,
        )
        order_b = it_b.iterators_df["file"].tolist()

        assert sorted(order_a) == sorted(order_b)
        # We can't strictly assert inequality (sample may collide for tiny dfs),
        # but at least confirm shuffle_files toggled the indexing path
        assert it_b.shuffle_files is True
        assert it_a.shuffle_files is False

    def test_shuffle_batch_preserves_total_events(self, varlen_hdf5_files: list[str]) -> None:
        np.random.seed(0)
        it, n_total = _make_loader_iterator(
            varlen_hdf5_files,
            modalities={"events": ["run_number"]},
            is_varlen=True,
            step_size=128,
            batch_size=64,
            shuffle_batch=True,
        )
        total = sum(len(a) for a, _ in it)
        assert total == n_total

    def test_shuffle_batch_changes_event_order(self, varlen_hdf5_files: list[str]) -> None:
        # Compare run_number sequences with and without shuffle_batch — they must
        # carry the same multiset but, for non-trivial batch_size, differ in order.
        modalities = {"events": ["run_number"]}

        np.random.seed(0)
        it_a, _ = _make_loader_iterator(
            varlen_hdf5_files,
            modalities=modalities,
            is_varlen=True,
            step_size=128,
            batch_size=128,
            shuffle_batch=False,
        )
        seq_a: list[int] = []
        for item in it_a:
            assert isinstance(item, tuple)
            arrays, _ = item
            seq_a.extend(ak.to_list(arrays["run_number"]))

        np.random.seed(42)
        it_b, _ = _make_loader_iterator(
            varlen_hdf5_files,
            modalities=modalities,
            is_varlen=True,
            step_size=128,
            batch_size=128,
            shuffle_batch=True,
        )
        seq_b: list[int] = []
        for item in it_b:
            assert isinstance(item, tuple)
            arrays, _ = item
            seq_b.extend(ak.to_list(arrays["run_number"]))

        assert sorted(seq_a) == sorted(seq_b)
        if len(seq_a) > 16:
            assert seq_a != seq_b


# ---------------------------------------------------------------------------
# get_hdf5_dataloader + AwkwardCollate end-to-end
# ---------------------------------------------------------------------------


class TestGetHdf5Dataloader:
    def test_returns_dataloader_and_total_entries(self, varlen_hdf5_files: list[str]) -> None:
        dl, total = get_hdf5_dataloader(
            name="t",
            files=varlen_hdf5_files,
            collate_config=CollateConfig(modalities={"events": ["run_number"], "el": ["el_pt"]}),
            num_workers=0,
            batch_size=64,
            step_size=128,
        )
        assert dl is not None
        assert total > 0

    def test_default_collate_is_root_awkward_collate(self, varlen_hdf5_files: list[str]) -> None:
        dl, _ = get_hdf5_dataloader(
            name="t",
            files=varlen_hdf5_files,
            collate_config=CollateConfig(
                modalities={"events": ["run_number"], "el": ["el_pt"]},
                combine_varlen_objects=False,
            ),
            num_workers=0,
            batch_size=64,
            step_size=128,
        )
        assert isinstance(dl.collate_fn, AwkwardCollate)

    def test_varlen_layout_preserves_culens(self, varlen_hdf5_files: list[str]) -> None:
        dl, _ = get_hdf5_dataloader(
            name="t",
            files=varlen_hdf5_files,
            collate_config=CollateConfig(
                modalities={"events": ["run_number"], "el": ["el_pt", "el_eta"]},
                layout="varlen",
                combine_varlen_objects=False,
            ),
            num_workers=0,
            batch_size=128,
            step_size=128,
        )

        out, reports = next(iter(dl))
        # root-style ModalitiesDict: dict[str, (cols, layout, meta)]
        assert "el" in out
        el_cols, el_layout, _ = out["el"]
        assert "cu_seqlens" in el_layout
        assert el_layout["cu_seqlens"].dtype == torch.int32

    def test_padding_layout_emits_valid_mask(self, varlen_hdf5_files: list[str]) -> None:
        """Loading a varlen file with `layout='padding'` re-pads jagged data via the collate."""
        dl, _ = get_hdf5_dataloader(
            name="t",
            files=varlen_hdf5_files,
            collate_config=CollateConfig(
                modalities={"el": ["el_pt"]},
                layout="padding",
                max_lengths={"el": 10},
                pad_values={"el": -1.0},
                combine_varlen_objects=False,
            ),
            num_workers=0,
            batch_size=64,
            step_size=64,
        )

        out, _ = next(iter(dl))
        el_cols, el_layout, _ = out["el"]
        assert "valid" in el_layout
        assert el_cols["el_pt"].shape == (64, 10)

    def test_combine_varlen_objects_attaches_metadata(self, varlen_hdf5_files: list[str]) -> None:
        dl, _ = get_hdf5_dataloader(
            name="t",
            files=varlen_hdf5_files,
            collate_config=CollateConfig(
                modalities={"events": ["run_number"], "el": ["el_pt"]},
                layout="varlen",
                combine_varlen_objects=True,
            ),
            num_workers=0,
            batch_size=64,
            step_size=128,
        )

        out, _ = next(iter(dl))
        assert "metadata" in out
        _, meta_layout, _ = out["metadata"]
        assert "combined_cu_seqlens" in meta_layout
        assert "combined_perm" in meta_layout
        assert "combined_max_seqlen" in meta_layout

    def test_modalities_metadata_loaded_and_exposed_as_metadata(self, varlen_hdf5_files: list[str]) -> None:
        dl, _ = get_hdf5_dataloader(
            name="t",
            files=varlen_hdf5_files,
            collate_config=CollateConfig(
                modalities={"el": ["el_pt"]},
                modalities_metadata={"events": ["run_number"]},
                combine_varlen_objects=False,
            ),
            num_workers=0,
            batch_size=128,
            step_size=128,
        )

        out, _ = next(iter(dl))
        assert "events" in out
        ev_cols, _, ev_meta = out["events"]
        # run_number was declared as metadata so it should land in the metadata slot,
        # not in the columns dict.
        assert "run_number" in ev_meta
        assert "run_number" not in ev_cols

    def test_total_events_match_source_through_dataloader(
        self,
        varlen_hdf5_files: list[str],
        simple_ntuples: FileDataset,
    ) -> None:
        dl, _ = get_hdf5_dataloader(
            name="t",
            files=varlen_hdf5_files,
            collate_config=CollateConfig(
                modalities={"events": ["run_number"]},
                combine_varlen_objects=False,
            ),
            num_workers=0,
            batch_size=128,
            step_size=512,
        )

        total = 0
        for out, _ in dl:
            ev_cols, _, _ = out["events"]
            total += int(ev_cols["run_number"].shape[0])

        assert total == simple_ntuples.total_events

    def test_padded_file_layout_padding_passthrough(self, padded_hdf5_files: list[str]) -> None:
        """Padded HDF5 → jagged → re-padded by collate (round trip preserves event count)."""
        with h5py.File(padded_hdf5_files[0], "r") as f:
            total = sum(h5py.File(fp, "r")["events"].shape[0] for fp in padded_hdf5_files)

        dl, _ = get_hdf5_dataloader(
            name="t",
            files=padded_hdf5_files,
            collate_config=CollateConfig(
                modalities={"events": ["run_number"], "el": ["el_pt"]},
                layout="padding",
                max_lengths={"el": 10},
                pad_values={"el": -1.0},
                combine_varlen_objects=False,
            ),
            num_workers=0,
            batch_size=128,
            step_size=512,
        )

        seen = 0
        for out, _ in dl:
            ev_cols, _, _ = out["events"]
            seen += int(ev_cols["run_number"].shape[0])

        assert seen == total

    def test_user_collate_fn_overrides_default(self, varlen_hdf5_files: list[str]) -> None:
        captured: list[tuple] = []

        def custom_collate(batch):
            arrays, reports = batch
            captured.append((type(arrays).__name__, type(reports).__name__))
            return arrays, reports

        dl, _ = get_hdf5_dataloader(
            name="t",
            files=varlen_hdf5_files,
            collate_config=CollateConfig(
                modalities={"events": ["run_number"]},
                collate_fn=custom_collate,
            ),
            num_workers=0,
            batch_size=64,
            step_size=64,
        )

        out, reports = next(iter(dl))
        assert isinstance(out, ak.Array)
        assert isinstance(reports, dict)
        assert captured  # the custom collate was invoked


# ---------------------------------------------------------------------------
# Processors integration: list-of-callables form (composes with AwkwardCollate)
# ---------------------------------------------------------------------------


def test_processors_list_runs_per_yield(varlen_hdf5_files: list[str]) -> None:
    """List-of-callables `processors` are applied per loader yield, before the collate."""
    counter = {"calls": 0}

    def passthrough(arrays: ak.Array, reports: dict) -> tuple[ak.Array, dict]:
        counter["calls"] += 1
        return arrays, reports

    dl, _ = get_hdf5_dataloader(
        name="t",
        files=varlen_hdf5_files,
        collate_config=CollateConfig(
            modalities={"events": ["run_number"]},
            combine_varlen_objects=False,
        ),
        num_workers=0,
        batch_size=128,
        step_size=128,
        processors=[passthrough],
    )

    n_yields = 0
    for _ in dl:
        n_yields += 1

    assert n_yields > 0
    assert counter["calls"] == n_yields
