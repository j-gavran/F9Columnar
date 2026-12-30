import glob
import json
import os
from pathlib import Path
from typing import Any, cast

import awkward as ak
import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader
from f9columnar.ml.collate import AwkwardCollate, CollateConfig
from f9columnar.pipeline.dataloader import (
    ChunkIterableDataset,
    ChunkLoaderIterator,
    PartitionedChunkLoaderIterator,
    PartitionedConfig,
    get_chunk_dataloader,
    merge_pile_modalities,
    pile_varlen,
    prepare_file_entries,
    resolve_pile_files,
)
from f9columnar.pipeline.planner import ChunkPlanner
from f9columnar.pipeline.readers import PileChunkReader, get_chunk_reader
from f9columnar.analysis.dataset_builder import RootPhysicsDataset
from f9columnar.ml.lightning_data_module import LightningCombinedSourcesDataModule
from f9columnar.ml.sources import BaseSourcesBuilder, CombinedSourcesBuilder, SourcesConfigBuilder
from f9columnar.pipeline.pile_writer import (
    HDF5_CHUNK_MAX_ROWS,
    HDF5_CHUNK_MIN_ROWS,
    HDF5_CHUNK_TARGET_BYTES,
    ArraysPileWriter,
    PileWriterProcessor,
)
from f9columnar.pipeline.processors import CheckpointProcessor, ProcessorsGraph
from f9columnar.analysis.run import ColumnarEventLoop
from f9columnar.utils.helpers import INVALID_CATEG_TOKEN, sanitize_invalid

from tests.conftest import FileDataset, test_data_dir


def _pile_dataloader(
    name: str,
    files: str | list[str],
    collate_config: CollateConfig,
    **kwargs: Any,
) -> tuple[DataLoader, int]:
    """Build a pile loader the way training does: the reader from the collate config, then the loader."""
    pile_files = resolve_pile_files(files)
    pad_values = collate_config.pad_values

    reader = get_chunk_reader(
        PileChunkReader.name,
        modalities=merge_pile_modalities(collate_config.modalities, collate_config.modalities_metadata),
        varlen=pile_varlen(pile_files),
        pad_values=pad_values if isinstance(pad_values, dict) else None,
    )

    result = get_chunk_dataloader(
        name,
        pile_files,
        reader,
        kwargs.pop("step_size", None),
        kwargs.pop("num_workers", 0),
        collate_config=collate_config,
        **kwargs,
    )

    if result is None:
        raise RuntimeError(f"Dataset {name!r}: no piles with entries found!")

    dataloader, total_num_entries, _ = result

    return dataloader, total_num_entries


def _next_tuple(it: Any) -> tuple[ak.Array, dict[str, Any]]:
    """Wrap `next(it)` to narrow the union return of HDF5 iterators in tests."""
    result = next(it)
    assert isinstance(result, tuple)
    return result


def get_hdf5_writer_pipeline(output_path: str, varlen: bool = False) -> tuple[ProcessorsGraph, PileWriterProcessor]:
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

    hdf5_writer = PileWriterProcessor(**kwargs)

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

    mc_datasets[0].setup_dataloader(step_size=16384, key=simple_ntuples.key, num_workers=0).init_dataloader(
        analysis_graph
    )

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
        merged = merge_pile_modalities({"events": ["a", "b"], "el": ["pt"]})
        assert merged == {"events": ["a", "b"], "el": ["pt"]}

    def test_union_with_metadata(self) -> None:
        merged = merge_pile_modalities({"events": ["pt"]}, {"events": ["run_number"]})
        assert merged == {"events": ["pt", "run_number"]}

    def test_dedup_preserves_first_seen_order(self) -> None:
        merged = merge_pile_modalities({"x": ["a", "b"]}, {"x": ["b", "c"]})
        assert merged == {"x": ["a", "b", "c"]}

    def test_skips_none_or_empty(self) -> None:
        empty: dict[str, list[str]] = {"x": []}
        nones: dict[str, list[str] | None] = {"y": None}
        merged = merge_pile_modalities({"x": ["a"]}, None, empty, nones)
        assert merged == {"x": ["a"]}


# ---------------------------------------------------------------------------
# PileChunkReader: the rows of one pile as an ak.Array
# ---------------------------------------------------------------------------


def _read_pile(
    file_path: str,
    modalities: dict[str, list[str]],
    is_varlen: bool,
    start: int,
    stop: int,
    pad_values: dict[str, float] | float | None = None,
) -> ak.Array:
    reader = PileChunkReader(modalities, is_varlen, pad_values=pad_values)
    reader.open(file_path)
    try:
        return reader.read(start, stop)
    finally:
        reader.close()


class TestPileChunkReaderVarlen:
    def test_yields_ak_array_with_jagged_object_modality(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]

        reader = PileChunkReader({"events": ["run_number"], "el": ["el_pt", "el_eta"]}, True)
        assert reader.num_entries(varlen_hdf5_files[0]) == n_events

        reader.open(varlen_hdf5_files[0])
        arrays = reader.read(0, n_events)
        reader.close()

        assert isinstance(arrays, ak.Array)
        assert set(arrays.fields) == {"run_number", "el_pt", "el_eta"}
        # events flat
        assert arrays["run_number"].ndim == 1
        # el jagged
        assert arrays["el_pt"].ndim == 2
        assert len(arrays) == n_events

    def test_packed_total_matches_culens(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]
            culens = f["el_culens"][:]
            packed_total = int(culens[-1])

        arrays = _read_pile(varlen_hdf5_files[0], {"el": ["el_pt"]}, True, 0, n_events)

        flat = ak.flatten(arrays["el_pt"], axis=1)
        assert len(flat) == packed_total

    def test_row_window_slices_events_and_objects(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]
            culens = f["el_culens"][:]

        window = min(8, n_events)
        arrays = _read_pile(varlen_hdf5_files[0], {"events": ["run_number"], "el": ["el_pt"]}, True, 1, 1 + window)

        assert len(arrays) == window
        expected_objects = int(culens[1 + window] - culens[1])
        assert len(ak.flatten(arrays["el_pt"], axis=1)) == expected_objects

    def test_modality_without_dataset_reads_events(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]
            expected = f["events"]["generator_weight"][:]

        # an event token has no dataset of its own, its fields are in `events`
        modalities = {"events": ["run_number"], "weight_token": ["generator_weight"], "el": ["el_pt"]}
        arrays = _read_pile(varlen_hdf5_files[0], modalities, True, 0, n_events)

        assert set(arrays.fields) == {"run_number", "generator_weight", "el_pt"}
        np.testing.assert_array_equal(ak.to_numpy(arrays["generator_weight"]), expected)


class TestPileChunkReaderPadded:
    def test_padded_to_jagged_drops_pad_slots(self, padded_hdf5_files: list[str]) -> None:
        with h5py.File(padded_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]
            el_pt_2d = f["el"]["el_pt"][:]
            expected_total_objects = int((el_pt_2d != -1.0).sum())

        arrays = _read_pile(
            padded_hdf5_files[0],
            {"events": ["run_number"], "el": ["el_pt", "el_eta"]},
            False,
            0,
            n_events,
            pad_values={"el": -1.0},
        )

        assert arrays["el_pt"].ndim == 2  # jagged
        assert len(ak.flatten(arrays["el_pt"], axis=1)) == expected_total_objects

    def test_uses_valid_column_when_present(self, padded_hdf5_files: list[str]) -> None:
        """If 'valid' column exists in the HDF5 dataset it's used as the validity mask."""
        with h5py.File(padded_hdf5_files[0], "r") as f:
            has_valid = "valid" in f["el"].dtype.names

        if not has_valid:
            pytest.skip("Padded fixture without 'valid' column for this test.")

        with h5py.File(padded_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]
            expected_counts = f["el"]["valid"][:].sum(axis=1)

        arrays = _read_pile(padded_hdf5_files[0], {"el": ["el_pt"]}, False, 0, n_events)

        counts = ak.to_numpy(ak.num(arrays["el_pt"], axis=1))
        np.testing.assert_array_equal(counts, expected_counts)

    def test_padded_without_valid_or_pad_value_raises(self, padded_hdf5_files: list[str]) -> None:
        """Without 'valid' column or configured pad_value, jagged reconstruction must fail."""
        with h5py.File(padded_hdf5_files[0], "r") as f:
            has_valid = "valid" in f["el"].dtype.names

        if has_valid:
            pytest.skip("Fixture has 'valid' column; cannot trigger fallback.")

        with pytest.raises(RuntimeError, match="no 'valid' column and no pad_value"):
            _read_pile(padded_hdf5_files[0], {"el": ["el_pt"]}, False, 0, 10, pad_values=None)


class TestPileChunkReaderFieldFiltering:
    def test_only_requested_fields_loaded(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]

        arrays = _read_pile(varlen_hdf5_files[0], {"events": ["run_number"], "el": ["el_pt"]}, True, 0, n_events)

        assert set(arrays.fields) == {"run_number", "el_pt"}
        assert "el_eta" not in arrays.fields
        assert "generator_weight" not in arrays.fields

    def test_missing_field_silently_skipped(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]

        arrays = _read_pile(varlen_hdf5_files[0], {"events": ["run_number", "absent_field"]}, True, 0, n_events)

        assert "absent_field" not in arrays.fields
        assert "run_number" in arrays.fields

    def test_missing_modality_is_skipped(self, varlen_hdf5_files: list[str]) -> None:
        with h5py.File(varlen_hdf5_files[0], "r") as f:
            n_events = f["events"].shape[0]

        arrays = _read_pile(varlen_hdf5_files[0], {"events": ["run_number"], "absent": ["x"]}, True, 0, n_events)

        assert arrays.fields == ["run_number"]


# ---------------------------------------------------------------------------
# Pile loading: batching, shuffle, drop_last through the generic chunk dataset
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
) -> tuple[ChunkLoaderIterator, int]:
    reader = PileChunkReader(modalities, is_varlen, pad_values=pad_values if isinstance(pad_values, dict) else None)
    entries = prepare_file_entries(reader, files, 1)

    plan = ChunkPlanner(
        "t",
        entries.entry_ranges_dct,
        step_size if step_size is not None else entries.total_num_entries,
        1,
    ).make()

    ds = ChunkIterableDataset(
        "t",
        plan,
        reader,
        shuffle_chunks=shuffle_files,
        shuffle_batch=shuffle_batch,
        batch_size=batch_size,
        drop_last=drop_last,
    )
    return cast(ChunkLoaderIterator, iter(ds)), entries.total_num_entries


class TestPileLoaderBatching:
    def test_reports_name_the_pile_and_the_row(self, varlen_hdf5_files: list[str]) -> None:
        it, _ = _make_loader_iterator(
            varlen_hdf5_files[:1],
            modalities={"events": ["run_number"], "el": ["el_pt"]},
            is_varlen=True,
            step_size=128,
        )
        arrays, reports = _next_tuple(it)

        assert reports["name"] == "t"
        assert reports["worker_id"] == 0
        assert reports["pile_name"] == "p0"
        assert reports["file"] == os.path.basename(varlen_hdf5_files[0])
        assert reports["start"] == 0
        assert reports["stop"] == len(arrays)
        assert reports["step_size"] == 128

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


class TestPileLoaderShuffle:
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
        # but at least confirm the shuffle toggled the indexing path
        assert it_b.shuffle_chunks is True
        assert it_a.shuffle_chunks is False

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
# pile loading + AwkwardCollate end-to-end
# ---------------------------------------------------------------------------


class TestGetHdf5Dataloader:
    def test_returns_dataloader_and_total_entries(self, varlen_hdf5_files: list[str]) -> None:
        dl, total = _pile_dataloader(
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
        dl, _ = _pile_dataloader(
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
        dl, _ = _pile_dataloader(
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
        dl, _ = _pile_dataloader(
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
        dl, _ = _pile_dataloader(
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
        assert "combined_num_pairs" in meta_layout

    def test_modalities_metadata_loaded_and_exposed_as_metadata(self, varlen_hdf5_files: list[str]) -> None:
        dl, _ = _pile_dataloader(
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
        dl, _ = _pile_dataloader(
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

        dl, _ = _pile_dataloader(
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

        dl, _ = _pile_dataloader(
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

    dl, _ = _pile_dataloader(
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


# ---------------------------------------------------------------------------
# Stage splitting of piles by pile index, through the combined data module
# ---------------------------------------------------------------------------


def _pile_source_config(files: list[str], stage_split_piles: dict[str, Any] | None) -> dict[str, Any]:
    data: dict[str, Any] = {"reader": "piles", "paths": files, "step_size": 64, "num_workers": 0}
    if stage_split_piles is not None:
        data["stage_split_piles"] = stage_split_piles

    return {
        "sources": [
            {
                "name": "piles",
                "id": 0,
                "data": data,
                "collate": {"modalities": {"events": ["run_number"]}, "layout": "varlen"},
                "sampling": {"batch_size": 32},
                "processors": {
                    "start_graph": {"chain": ["CheckpointProcessor"], "CheckpointProcessor": {"name": "input"}}
                },
            }
        ],
        "mixing": {"weight_strategy": "user_specified", "combined_mode": "max_size"},
    }


def test_a_piles_reader_reads_the_extra_fields_from_events(varlen_hdf5_files: list[str]) -> None:
    raw = _pile_source_config(varlen_hdf5_files, None)["sources"][0]
    raw["collate"] = {"modalities": {"el": ["el_pt"]}}
    source = SourcesConfigBuilder.build_source(raw)

    reader = BaseSourcesBuilder.reader_for_source(source, extra_fields=["generator_weight"])
    reader.open(varlen_hdf5_files[0])
    arrays = reader.read(0, 4)

    assert sorted(arrays.fields) == ["el_pt", "generator_weight"]


def _events_of(loader: Any) -> int:
    seen = 0
    for batch in loader:
        seen += len(batch[0]["piles"][0]["events"][0]["run_number"])

    return seen


def test_pile_index_split_gives_every_stage_its_own_piles(varlen_hdf5_files: list[str]) -> None:
    assert len(varlen_hdf5_files) == 2, "the fixture writes two piles"

    split = LightningCombinedSourcesDataModule("t", _pile_source_config(varlen_hdf5_files, {"train": [0], "val": [1]}))
    both = LightningCombinedSourcesDataModule("t", _pile_source_config(varlen_hdf5_files, {"train": [0, 1]}))

    train_events = _events_of(split.train_dataloader())
    val_events = _events_of(split.val_dataloader())

    assert train_events > 0 and val_events > 0
    # every event is read once, by exactly one stage
    assert train_events + val_events == _events_of(both.train_dataloader())


def test_stage_paths_read_piles_with_other_names(varlen_hdf5_files: list[str], tmp_path: Path) -> None:
    """The files of a rucio dataset have unique names, so they do not start with the pile index."""
    renamed = []
    for path in varlen_hdf5_files:
        target = tmp_path / f"dataset.fold_0.{Path(path).name}"
        target.symlink_to(path)
        renamed.append(str(target))

    config = _pile_source_config(renamed, None)
    data = config["sources"][0]["data"]
    del data["paths"]
    data["stage_paths"] = {"train": [renamed[0]], "val": [renamed[1]]}

    by_index = LightningCombinedSourcesDataModule(
        "t", _pile_source_config(varlen_hdf5_files, {"train": [0], "val": [1]})
    )
    by_path = LightningCombinedSourcesDataModule("t", config)

    assert _events_of(by_path.train_dataloader()) == _events_of(by_index.train_dataloader()) > 0


def test_pile_index_split_reads_the_names_of_a_rucio_dataset(varlen_hdf5_files: list[str], tmp_path: Path) -> None:
    renamed = []
    for path in varlen_hdf5_files:
        target = tmp_path / f"v4.r1.fold_0.{Path(path).name}"
        target.symlink_to(path)
        renamed.append(str(target))

    split: dict[str, Any] = {"train": [0], "val": [1]}
    expected = LightningCombinedSourcesDataModule("t", _pile_source_config(varlen_hdf5_files, split))
    module = LightningCombinedSourcesDataModule("t", _pile_source_config(renamed, split))

    assert _events_of(module.train_dataloader()) == _events_of(expected.train_dataloader()) > 0
    assert _events_of(module.val_dataloader()) == _events_of(expected.val_dataloader()) > 0


def test_pile_index_split_needs_an_index(varlen_hdf5_files: list[str], tmp_path: Path) -> None:
    target = tmp_path / "events.hdf5"
    target.symlink_to(varlen_hdf5_files[0])

    with pytest.raises(ValueError, match="needs files named"):
        _events_of(
            LightningCombinedSourcesDataModule(
                "t", _pile_source_config([str(target)], {"train": [0], "val": [1]})
            ).train_dataloader()
        )


def test_pile_index_split_is_only_for_piles(varlen_hdf5_files: list[str]) -> None:
    config = _pile_source_config(varlen_hdf5_files, {"train": [0], "val": [1]})
    config["sources"][0]["data"]["reader"] = "parquet"

    with pytest.raises(ValueError, match="only works for the piles reader"):
        SourcesConfigBuilder.from_config(config).build()


# ---------------------------------------------------------------------------
# varlen batches carry the exact packed values + on-disk chunk sizing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["user_specified", "proportional_to_size"])
def test_the_ranks_divide_the_batch(
    varlen_hdf5_files: list[str], strategy: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    raw = _pile_source_config(varlen_hdf5_files, None)  # a batch has 32 events
    raw["mixing"] = {"weight_strategy": strategy, "combined_mode": "max_size", "total_batch_size": 32}

    monkeypatch.setenv("F9_DDP_WORLD_SIZE", "4")
    for rank in range(4):
        monkeypatch.setenv("F9_DDP_RANK", str(rank))
        batch, _, _ = next(iter(CombinedSourcesBuilder(raw, equalize_ranks=False).build()))
        assert len(batch["piles"][0]["events"][0]["run_number"]) == 8

    assert "8 events per GPU on 4 GPUs" in caplog.text


def test_a_rank_without_an_event_per_batch_is_refused(
    varlen_hdf5_files: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F9_DDP_WORLD_SIZE", "64")
    monkeypatch.setenv("F9_DDP_RANK", "0")
    with pytest.raises(ValueError, match="'piles' has less than one event per batch for 64 GPUs"):
        CombinedSourcesBuilder(_pile_source_config(varlen_hdf5_files, None)).build()


def _write_coded_piles(output_dir: Any, n_events: int = 3000, **writer_kwargs: Any) -> tuple[list[str], np.ndarray]:
    """Piles whose jagged slot `j` of global event `g` holds `g * 64 + j` (exact in float32)."""
    rng = np.random.default_rng(7)
    counts = rng.integers(1, 60, n_events).astype(np.int64)
    gids = np.arange(n_events, dtype=np.int64)
    flat_code = np.repeat(gids, counts) * 64 + np.concatenate([np.arange(c) for c in counts])
    arrays = ak.Array(
        {
            "event_id": gids.astype(np.float32),
            "part_code": ak.values_astype(ak.unflatten(flat_code, counts), np.float32),
        }
    )

    writer = PileWriterProcessor(
        output_files_path=str(output_dir),
        flat_column_names=["event_id"],
        jagged_column_names={"part": ["part_code"]},
        default_chunk_shape=128,
        n_piles=2,
        pile_assignment="random",
        varlen=True,
        **writer_kwargs,
    )
    writer.reports = {"worker_id": 0, "file": "coded"}
    writer.run(arrays[: n_events // 2])
    writer.run(arrays[n_events // 2 :])
    writer.close()

    return sorted(glob.glob(os.path.join(str(output_dir), "*.hdf5"))), counts


def test_varlen_batches_carry_exact_packed_values(tmp_path: Any) -> None:
    """A batch size that does not divide the step size makes the loader slice and concatenate the
    chunks, and the packed columns of every batch must still line up with `cu_seqlens` event by event."""
    files, counts = _write_coded_piles(tmp_path)

    dl, _ = _pile_dataloader(
        name="coded",
        files=files,
        collate_config=CollateConfig(
            modalities={"events": ["event_id"], "part": ["part_code"]},
            layout="varlen",
            combine_varlen_objects=True,
        ),
        num_workers=0,
        batch_size=700,
        step_size=1000,
    )

    n_seen = 0
    for out, _ in dl:
        part_cols, part_layout, _ = out["part"]
        event_cols, _, _ = out["events"]

        cu = part_layout["cu_seqlens"].numpy().astype(np.int64)
        code = part_cols["part_code"].numpy().astype(np.int64)
        gids = event_cols["event_id"].numpy().astype(np.int64)

        assert len(cu) == len(gids) + 1
        assert cu[-1] == len(code)

        for i, g in enumerate(gids):
            assert np.array_equal(code[cu[i] : cu[i + 1]], g * 64 + np.arange(counts[g]))

        n_seen += len(gids)

    assert n_seen == len(counts)


@pytest.mark.parametrize("max_length", [None, 4])
def test_filled_batches_have_one_size_on_all_ranks(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, max_length: int | None
) -> None:
    files, counts = _write_coded_piles(tmp_path)
    collate = CollateConfig(
        modalities={"events": ["event_id"], "part": ["part_code"]}, max_lengths=max_length, fill=True
    )
    longest = max_length or counts.max()

    sizes = set()
    monkeypatch.setenv("F9_DDP_WORLD_SIZE", "3")
    for rank in range(3):
        monkeypatch.setenv("F9_DDP_RANK", str(rank))
        loader, _ = _pile_dataloader("coded", files, collate, batch_size=40, shuffle_batch=True, base_seed=rank)
        for out, _ in loader:
            combined = out["metadata"][1]
            sizes.add((len(out["part"][0]["part_code"]), combined["combined_num_pairs"]))
            assert combined["combined_max_seqlen"] == longest + 2

    assert len(sizes) == 1


def test_hdf5_chunk_rows_target_one_chunk_size(tmp_path: Any) -> None:
    files, _ = _write_coded_piles(tmp_path)

    with h5py.File(files[0], "r") as f:
        for name in ("events", "part", "part_culens"):
            row_nbytes = f[name].dtype.itemsize
            expected = max(HDF5_CHUNK_MIN_ROWS, min(HDF5_CHUNK_MAX_ROWS, HDF5_CHUNK_TARGET_BYTES // row_nbytes))
            assert f[name].chunks == (expected,)


def test_hdf5_chunk_shape_explicit_override(tmp_path: Any) -> None:
    files, _ = _write_coded_piles(tmp_path, hdf5_chunk_shape=512)

    with h5py.File(files[0], "r") as f:
        for name in ("events", "part", "part_culens"):
            assert f[name].chunks == (512,)


def test_all_columns_are_stored_in_one_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A write per column would compress and store the same chunks once per column."""
    writes = []
    write = h5py.Dataset.__setitem__

    def counted_write(dataset: h5py.Dataset, index: Any, value: Any) -> None:
        writes.append(index)
        write(dataset, index, value)

    monkeypatch.setattr(h5py.Dataset, "__setitem__", counted_write)

    columns = {"pt": np.arange(5, dtype="f4"), "eta": -np.arange(5, dtype="f4"), "charge": np.arange(5) % 3 - 1}
    dtype = np.dtype([("pt", "f4"), ("eta", "f4"), ("charge", "i1")])

    writer = ArraysPileWriter(str(tmp_path / "p0.hdf5"))
    writer.create_datasets("part", shape=(0,), maxshape=(None,), dtype=dtype)
    writer.add_data(columns, "part", idx=(0, 5), resize=(5,))
    writer._close_write_handle()

    assert len(writes) == 1
    with h5py.File(tmp_path / "p0.hdf5") as f:
        for name, column in columns.items():
            assert np.array_equal(f["part"][name], column)


def _leftover_waste(buffered: ak.Array, field: str = "part_code") -> float:
    """Content the leftover holds, over the part of that content it actually addresses.

    A packed leftover scores 1.0. An unpacked one keeps the whole buffer it was sliced from, so its
    score climbs with every round.
    """
    layout = buffered[field].layout
    offsets = np.asarray(layout.offsets.data)
    content = np.asarray(layout.content.data)
    addressed = int(offsets[-1]) - int(offsets[0])

    return content.shape[0] / max(addressed, 1)


def _chunk_rows(reader: Any, files: list[str], step_size: int, partition: str | None = None) -> pd.DataFrame:
    """The chunk plan that reads every file of `files` in windows of `step_size` events."""
    rows = []
    for path in files:
        total = reader.num_entries(path)
        assert total is not None
        for start in range(0, total, step_size):
            row: dict[str, Any] = {
                "worker_id": 0,
                "file": path,
                "start": start,
                "stop": min(start + step_size, total),
                "step_size": step_size,
            }
            if partition is not None:
                row["partition"] = partition
            rows.append(row)

    return pd.DataFrame(rows)


def _coded_pile_reader() -> PileChunkReader:
    return cast(
        PileChunkReader,
        get_chunk_reader(
            PileChunkReader.name,
            modalities={"events": ["event_id"], "part": ["part_code"]},
            varlen=True,
        ),
    )


def test_a_small_integer_column_refuses_invalid_values() -> None:
    column = np.array([1.0, np.nan], dtype=np.float32)

    assert sanitize_invalid(column, np.dtype("int32")).tolist() == [1, INVALID_CATEG_TOKEN]
    assert sanitize_invalid(column[:1], np.dtype("int8")).tolist() == [1]
    with pytest.raises(ValueError, match="does not fit into int8"):
        sanitize_invalid(column, np.dtype("int8"))


def test_batch_leftover_does_not_retain_the_whole_buffer(tmp_path: Any) -> None:
    """A batch size that leaves a remainder makes the loader slice its buffer and concatenate the
    next chunk onto it. An awkward slice keeps the content buffer of the array it came from, so
    without packing the leftover every round copies a longer and longer dead prefix."""
    files, _ = _write_coded_piles(tmp_path, n_events=9000)
    reader = _coded_pile_reader()

    # 512 into chunks of 700 always leaves a remainder, so the leftover path runs every round
    it = ChunkLoaderIterator("leftover", _chunk_rows(reader, files, 700), reader, batch_size=512)

    waste = []
    for n, _ in enumerate(it):
        if it._buffer_arrays is not None:
            waste.append(_leftover_waste(it._buffer_arrays))
        if n >= 40:
            break

    assert waste, "the loader never carried a leftover, the test would prove nothing"
    # a packed leftover holds exactly what it addresses, an unpacked one drags the whole batch along
    assert max(waste) < 2.0, f"leftover keeps unaddressed content, held/addressed = {max(waste):.1f}"


def test_partitioned_batch_leftover_does_not_retain_the_whole_buffer(tmp_path: Any) -> None:
    """The partitioned path carries its leftover the same way, and must pack it the same way."""
    files, _ = _write_coded_piles(tmp_path, n_events=9000)
    reader = _coded_pile_reader()

    config = PartitionedConfig(
        partitions={"only": [r".*"]},
        partition_mode="max_size",
        shuffle_partitions=False,
        partition_batch_size=512,
        partition_drop_last_batch=False,
        equalize_partition_chunks=False,
    )
    it = PartitionedChunkLoaderIterator(
        "leftover",
        _chunk_rows(reader, files, 700, partition="only"),
        config,
        reader,
    )

    waste = []
    for n, _ in enumerate(it):
        if it._buffer_arrays is not None:
            waste.append(_leftover_waste(it._buffer_arrays))
        if n >= 40:
            break

    assert waste, "the loader never carried a leftover, the test would prove nothing"
    assert max(waste) < 2.0, f"leftover keeps unaddressed content, held/addressed = {max(waste):.1f}"
