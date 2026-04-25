import glob
import json
import os

import awkward as ak
import h5py
import numpy as np
import pytest
from f9columnar.dataset_builder import Hdf5PhysicsDataset, RootPhysicsDataset
from f9columnar.hdf5_writer import Hdf5WriterProcessor
from f9columnar.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.run import ColumnarEventLoop

from tests.conftest import FileDataset, test_data_dir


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


def _is_varlen(hdf5_files: list[str]) -> bool:
    with h5py.File(hdf5_files[0], "r") as f:
        metadata = json.loads(f["metadata"][()])
    return metadata.get("varlen", False)


# structure tests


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
                assert culens_ds.ndim == 1, "Culens dataset should be 1D."
                assert culens_ds.shape[0] >= 1, "Culens dataset is empty."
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


# varlen-specific tests


def test_varlen_culens_last_matches_packed(written_hdf5_files: list[str]) -> None:
    """Verify that the last culens entry equals the length of the packed dataset."""
    if not _is_varlen(written_hdf5_files):
        pytest.skip("Only applicable to varlen mode.")

    for hdf5_file in written_hdf5_files:
        with h5py.File(hdf5_file, "r") as f:
            packed_len = f["el"].shape[0]
            culens = f["el_culens"][:]
            assert culens[-1] == packed_len, f"Last culens ({culens[-1]}) != packed length ({packed_len})"


def test_varlen_culens_length_matches_flat(written_hdf5_files: list[str]) -> None:
    """Verify that culens has N+1 entries for N events."""
    if not _is_varlen(written_hdf5_files):
        pytest.skip("Only applicable to varlen mode.")

    for hdf5_file in written_hdf5_files:
        with h5py.File(hdf5_file, "r") as f:
            n_events = f["events"].shape[0]
            n_culens = f["el_culens"].shape[0]
            assert n_culens == n_events + 1, f"Culens length ({n_culens}) != events + 1 ({n_events + 1})"


def test_varlen_culens_monotonic(written_hdf5_files: list[str]) -> None:
    """Verify that culens is monotonically non-decreasing."""
    if not _is_varlen(written_hdf5_files):
        pytest.skip("Only applicable to varlen mode.")

    for hdf5_file in written_hdf5_files:
        with h5py.File(hdf5_file, "r") as f:
            culens = f["el_culens"][:]
            assert np.all(np.diff(culens) >= 0), "Culens is not monotonically non-decreasing."


# padded-specific read-back test


def test_hdf5_read_el_pt(written_hdf5_files: list[str], simple_ntuples: FileDataset) -> None:
    """Write ROOT -> HDF5, read back with Hdf5PhysicsDataset, and verify el_pt."""
    is_varlen = _is_varlen(written_hdf5_files)

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        CheckpointProcessor("output"),
    )
    analysis_graph.chain()

    hdf5_dataset = Hdf5PhysicsDataset(
        name="test_hdf5",
        hdf5_files=written_hdf5_files,
        column_names=["run_number", "el_pt"],
    )

    hdf5_dataset.setup_dataloader(num_workers=12, batch_size=512).init_dataloader(processors=analysis_graph)

    assert hdf5_dataset.num_entries > 0, "No entries loaded from HDF5 files."
    if not is_varlen:
        assert hdf5_dataset.num_entries == simple_ntuples.total_events

    total_batches = 0
    assert hdf5_dataset.dataloader is not None
    for batch in hdf5_dataset.dataloader:
        total_batches += 1
        assert batch is not None, "Batch is None."

    assert total_batches > 0, "No batches yielded from HDF5 dataloader."


# append tests


def _get_append_pipeline(output_path: str, varlen: bool) -> tuple[ProcessorsGraph, Hdf5WriterProcessor]:
    kwargs: dict = dict(
        output_files_path=output_path,
        flat_column_names=["run_number", "generator_weight"],
        jagged_column_names={"el": ["el_pt", "el_eta", "el_phi"]},
        n_piles=1,
        full_metadata=True,
        varlen=varlen,
        append=True,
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


@pytest.fixture(params=[False, True], ids=["padded", "varlen"])
def appended_hdf5_files(request: pytest.FixtureRequest, simple_ntuples: FileDataset) -> list[str]:
    """Write ROOT -> HDF5 twice with append=True and return file paths."""
    varlen: bool = request.param
    tag = "varlen" if varlen else "padded"
    output_dir = os.path.join(test_data_dir, f"hdf5_{tag}_append_output")
    os.makedirs(output_dir, exist_ok=True)

    # clean up
    for stale in glob.glob(os.path.join(output_dir, "*.hdf5")):
        os.remove(stale)

    mc_files = simple_ntuples.files
    dataloader_config = {"step_size": 16384, "key": simple_ntuples.key, "num_workers": 0}

    # first write (creates fresh files since append=True but no file exists yet)
    graph1, _ = _get_append_pipeline(output_dir, varlen=varlen)
    ds1 = [RootPhysicsDataset(name=simple_ntuples.name, root_files=mc_files, is_data=False)]
    ds1[0].setup_dataloader(**dataloader_config).init_dataloader(graph1)
    ColumnarEventLoop(
        mc_datasets=ds1, data_datasets=None, postprocessors_graph=None, fit_postprocessors=False, cut_flow=False
    ).run(mc_only=True)

    # second write (appends to existing files)
    graph2, _ = _get_append_pipeline(output_dir, varlen=varlen)
    ds2 = [RootPhysicsDataset(name=simple_ntuples.name, root_files=mc_files, is_data=False)]
    ds2[0].setup_dataloader(**dataloader_config).init_dataloader(graph2)
    ColumnarEventLoop(
        mc_datasets=ds2, data_datasets=None, postprocessors_graph=None, fit_postprocessors=False, cut_flow=False
    ).run(mc_only=True)

    hdf5_files = sorted(glob.glob(os.path.join(output_dir, "*.hdf5")))
    assert len(hdf5_files) > 0
    return hdf5_files


def test_append_doubles_events(appended_hdf5_files: list[str], simple_ntuples: FileDataset) -> None:
    """After two identical writes with append, total events should be 2x source."""
    total = sum(h5py.File(fp, "r")["events"].shape[0] for fp in appended_hdf5_files)
    expected = 2 * simple_ntuples.total_events
    assert total == expected, f"Total events ({total}) != 2 * source ({expected})"


# step_size tests


@pytest.fixture
def padded_hdf5_files(simple_ntuples: FileDataset) -> list[str]:
    """Write ROOT -> padded HDF5 and return the output file paths."""
    output_dir = os.path.join(test_data_dir, "hdf5_padded_output")
    os.makedirs(output_dir, exist_ok=True)
    return _run_write_pipeline(simple_ntuples, output_dir, varlen=False)


def _count_batches_and_events(
    hdf5_files: list[str],
    step_size: int | None,
    batch_size: int | None = None,
) -> tuple[int, int]:
    """Helper: load padded HDF5 files with given step_size/batch_size, return (n_batches, n_events)."""
    ds_kwargs: dict = {}
    if batch_size is not None:
        ds_kwargs["batch_size"] = batch_size

    hdf5_dataset = Hdf5PhysicsDataset(
        name="test_step_size",
        hdf5_files=hdf5_files,
        column_names=["el_pt"],
        dataset_kwargs=ds_kwargs if ds_kwargs else None,
    )
    hdf5_dataset.setup_dataloader(num_workers=0, step_size=step_size).init_dataloader()

    total_batches, total_events = 0, 0
    assert hdf5_dataset.dataloader is not None
    for batch in hdf5_dataset.dataloader:
        weighted_dataset_batch, _ = batch
        el_batch = weighted_dataset_batch["el"]
        total_events += el_batch.X.shape[0]
        total_batches += 1

    return total_batches, total_events


def test_step_size_none_loads_all(padded_hdf5_files: list[str], simple_ntuples: FileDataset) -> None:
    """step_size=None should load all entries from each file at once."""
    _, total_events = _count_batches_and_events(padded_hdf5_files, step_size=None)
    assert total_events == simple_ntuples.total_events


def test_step_size_smaller_than_total(padded_hdf5_files: list[str], simple_ntuples: FileDataset) -> None:
    """step_size smaller than total entries should still yield all events across multiple steps."""
    _, total_events = _count_batches_and_events(padded_hdf5_files, step_size=128)
    assert total_events == simple_ntuples.total_events


def test_step_size_larger_than_total(padded_hdf5_files: list[str], simple_ntuples: FileDataset) -> None:
    """step_size larger than total entries should be clamped and still yield all events."""
    _, total_events = _count_batches_and_events(padded_hdf5_files, step_size=10_000_000)
    assert total_events == simple_ntuples.total_events


def test_step_size_with_batch_size(padded_hdf5_files: list[str], simple_ntuples: FileDataset) -> None:
    """step_size controls memory loading; batch_size controls yield chunking. All events must be yielded."""
    n_batches, total_events = _count_batches_and_events(
        padded_hdf5_files,
        step_size=1024,
        batch_size=256,
    )
    assert total_events == simple_ntuples.total_events
    assert n_batches > 1, "Expected multiple batches with batch_size < step_size."


def test_step_size_equals_batch_size(padded_hdf5_files: list[str], simple_ntuples: FileDataset) -> None:
    """When step_size == batch_size, each step yields exactly one batch."""
    _, total_events = _count_batches_and_events(
        padded_hdf5_files,
        step_size=512,
        batch_size=512,
    )
    assert total_events == simple_ntuples.total_events


# culens / varlen readback tests


@pytest.fixture
def varlen_hdf5_files(simple_ntuples: FileDataset) -> list[str]:
    """Write ROOT -> varlen HDF5 and return the output file paths."""
    output_dir = os.path.join(test_data_dir, "hdf5_varlen_output")
    os.makedirs(output_dir, exist_ok=True)
    return _run_write_pipeline(simple_ntuples, output_dir, varlen=True)


def _iter_varlen_batches(
    hdf5_files: list[str],
    step_size: int | None = None,
    batch_size: int | None = None,
) -> list[tuple]:
    """Helper: iterate varlen HDF5, return list of (events_batch, el_batch) per batch."""
    ds_kwargs: dict = {}
    if batch_size is not None:
        ds_kwargs["batch_size"] = batch_size

    hdf5_dataset = Hdf5PhysicsDataset(
        name="test_varlen",
        hdf5_files=hdf5_files,
        column_names=["run_number", "el_pt"],
        dataset_kwargs=ds_kwargs if ds_kwargs else None,
    )
    hdf5_dataset.setup_dataloader(num_workers=0, step_size=step_size).init_dataloader()

    batches = []
    assert hdf5_dataset.dataloader is not None
    for batch in hdf5_dataset.dataloader:
        weighted_dataset_batch, _ = batch
        batches.append((weighted_dataset_batch["events"], weighted_dataset_batch["el"]))

    return batches


def _get_total_packed_particles(hdf5_files: list[str]) -> int:
    """Sum the packed el dataset length across all HDF5 files."""
    total = 0
    for fp in hdf5_files:
        with h5py.File(fp, "r") as f:
            total += f["el"].shape[0]
    return total


def test_varlen_culens_present_in_batches(varlen_hdf5_files: list[str]) -> None:
    """Varlen el batches must have culens; events batches must not."""
    batches = _iter_varlen_batches(varlen_hdf5_files)
    assert len(batches) > 0

    for events_batch, el_batch in batches:
        assert events_batch.culens is None, "events should not have culens."
        assert el_batch.culens is not None, "varlen el batch must have culens."


def test_varlen_culens_valid_per_batch(varlen_hdf5_files: list[str]) -> None:
    """Each batch culens must start at 0, be monotonic, and match packed X length."""
    batches = _iter_varlen_batches(varlen_hdf5_files, batch_size=512)

    for _, el_batch in batches:
        culens = el_batch.culens.numpy()
        assert culens[0] == 0, "culens must start at 0."
        assert np.all(np.diff(culens) >= 0), "culens must be monotonically non-decreasing."
        assert culens[-1] == el_batch.X.shape[0], (
            f"culens[-1] ({culens[-1]}) must equal packed X length ({el_batch.X.shape[0]})."
        )


def test_varlen_total_events(varlen_hdf5_files: list[str], simple_ntuples: FileDataset) -> None:
    """Total events across all varlen batches must match source."""
    batches = _iter_varlen_batches(varlen_hdf5_files)
    total_events = sum(events_batch.X.shape[0] for events_batch, _ in batches)
    assert total_events == simple_ntuples.total_events


def test_varlen_total_particles(varlen_hdf5_files: list[str]) -> None:
    """Total packed particles across all batches must match the HDF5 files."""
    expected = _get_total_packed_particles(varlen_hdf5_files)

    batches = _iter_varlen_batches(varlen_hdf5_files, batch_size=512)
    total_particles = sum(el_batch.X.shape[0] for _, el_batch in batches)
    assert total_particles == expected, f"Total particles ({total_particles}) != expected ({expected})"


def test_varlen_culens_n_events_matches_events_batch(varlen_hdf5_files: list[str]) -> None:
    """Number of events implied by culens (len - 1) must match events batch size."""
    batches = _iter_varlen_batches(varlen_hdf5_files, batch_size=512)

    for events_batch, el_batch in batches:
        n_events_from_culens = el_batch.culens.shape[0] - 1
        n_events = events_batch.X.shape[0]
        assert n_events_from_culens == n_events, (
            f"culens implies {n_events_from_culens} events but events batch has {n_events}."
        )


def test_varlen_step_size_with_culens(varlen_hdf5_files: list[str], simple_ntuples: FileDataset) -> None:
    """step_size with varlen must still yield all events with valid culens."""
    batches = _iter_varlen_batches(varlen_hdf5_files, step_size=1024, batch_size=256)

    total_events = 0
    for events_batch, el_batch in batches:
        culens = el_batch.culens.numpy()
        assert culens[0] == 0
        assert culens[-1] == el_batch.X.shape[0]
        total_events += events_batch.X.shape[0]

    assert total_events == simple_ntuples.total_events


def test_padded_no_culens(padded_hdf5_files: list[str]) -> None:
    """Padded el batches must not have culens."""
    ds = Hdf5PhysicsDataset(
        name="test_padded_no_culens",
        hdf5_files=padded_hdf5_files,
        column_names=["el_pt"],
    )
    ds.setup_dataloader(num_workers=0).init_dataloader()

    assert ds.dataloader is not None
    for batch in ds.dataloader:
        weighted_dataset_batch, _ = batch
        el_batch = weighted_dataset_batch["el"]
        assert el_batch.culens is None, "Padded el batch should not have culens."
        break  # one batch is enough


# append tests


# valid-column tests


class _AddElType(Processor):
    """Attach a synthetic `el_type` field cycling through 0, 1, 2 per electron slot."""

    def __init__(self) -> None:
        super().__init__(name="addElType")

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        arrays["el_type"] = ak.values_astype(ak.local_index(arrays["el_pt"]) % 3, np.int32)
        return {"arrays": arrays}


def _get_valid_writer_pipeline(
    output_path: str,
    valid: bool | dict[str, tuple[str, list[int]]],
    include_el_type: bool,
    varlen: bool = False,
) -> ProcessorsGraph:
    jagged_cols = ["el_pt", "el_eta", "el_phi"]
    if include_el_type:
        jagged_cols = jagged_cols + ["el_type"]

    kwargs: dict = dict(
        output_files_path=output_path,
        flat_column_names=["run_number", "generator_weight"],
        jagged_column_names={"el": jagged_cols},
        n_piles=1,
        pile_assignment="deque",
        full_metadata=True,
        varlen=varlen,
        default_chunk_shape=16384,
        valid=valid,
    )
    if not varlen:
        kwargs["max_lengths"] = {"el": 10}
        kwargs["pad_values"] = -1.0

    hdf5_writer = Hdf5WriterProcessor(**kwargs)

    graph = ProcessorsGraph()
    graph.add(
        CheckpointProcessor("input"),
        _AddElType(),
        hdf5_writer,
        CheckpointProcessor("output"),
    )
    graph.chain()
    return graph


def _run_valid_pipeline(
    simple_ntuples: FileDataset,
    output_dir: str,
    valid: bool | dict[str, tuple[str, list[int]]],
    include_el_type: bool,
    varlen: bool = False,
) -> list[str]:
    for stale in glob.glob(os.path.join(output_dir, "*.hdf5")):
        os.remove(stale)

    graph = _get_valid_writer_pipeline(output_dir, valid=valid, include_el_type=include_el_type, varlen=varlen)

    mc_datasets = [RootPhysicsDataset(name=simple_ntuples.name, root_files=simple_ntuples.files, is_data=False)]
    mc_datasets[0].setup_dataloader(
        step_size=16384,
        key=simple_ntuples.key,
        num_workers=0,
    ).init_dataloader(graph)

    ColumnarEventLoop(
        mc_datasets=mc_datasets,
        data_datasets=None,
        postprocessors_graph=None,
        fit_postprocessors=False,
        cut_flow=False,
    ).run(mc_only=True)

    files = sorted(glob.glob(os.path.join(output_dir, "*.hdf5")))
    assert len(files) > 0
    return files


def test_valid_bool_matches_padding(simple_ntuples: FileDataset) -> None:
    """With `valid=True`, the valid column is True iff the slot is not padding."""
    output_dir = os.path.join(test_data_dir, "hdf5_valid_bool_output")
    os.makedirs(output_dir, exist_ok=True)
    files = _run_valid_pipeline(simple_ntuples, output_dir, valid=True, include_el_type=False)

    for fp in files:
        with h5py.File(fp, "r") as f:
            el_ds = f["el"]
            assert "valid" in el_ds.dtype.names, "valid column missing in 'el' struct."
            assert el_ds.dtype["valid"] == np.bool_, "valid column must be bool."

            el_pt = el_ds["el_pt"][:]
            el_valid = el_ds["valid"][:]

            expected = el_pt != -1.0  # padding value
            assert np.array_equal(el_valid, expected), "valid mask does not match non-padded slots."


def test_valid_dict_keeps_only_requested_type_values(simple_ntuples: FileDataset) -> None:
    """With `valid={"el": ("el_type", [1, 2])}`, valid is True only for non-pad slots with el_type in {1, 2}."""
    output_dir = os.path.join(test_data_dir, "hdf5_valid_dict_output")
    os.makedirs(output_dir, exist_ok=True)
    files = _run_valid_pipeline(
        simple_ntuples,
        output_dir,
        valid={"el": ("el_type", [1, 2])},
        include_el_type=True,
    )

    for fp in files:
        with h5py.File(fp, "r") as f:
            el_ds = f["el"]
            assert "valid" in el_ds.dtype.names
            assert el_ds.dtype["valid"] == np.bool_

            el_pt = el_ds["el_pt"][:]
            el_type = el_ds["el_type"][:]
            el_valid = el_ds["valid"][:]

            not_padded = el_pt != -1.0
            type_mask = (el_type == 1) | (el_type == 2)
            expected = not_padded & type_mask

            assert np.array_equal(el_valid, expected), "valid mask does not match non-padded & type in keep_values."

            # padded slots must never be valid, regardless of the (uninitialised) type bytes there
            assert not np.any(el_valid & ~not_padded), "padded slots must not be valid."


def test_valid_varlen_bool_all_true(simple_ntuples: FileDataset) -> None:
    """In varlen mode every packed slot is a real particle, so `valid=True` yields an all-True column."""
    output_dir = os.path.join(test_data_dir, "hdf5_valid_varlen_bool_output")
    os.makedirs(output_dir, exist_ok=True)
    files = _run_valid_pipeline(simple_ntuples, output_dir, valid=True, include_el_type=False, varlen=True)

    for fp in files:
        with h5py.File(fp, "r") as f:
            el_ds = f["el"]
            assert el_ds.ndim == 1, "varlen 'el' dataset should be packed 1D."
            assert "valid" in el_ds.dtype.names
            assert el_ds.dtype["valid"] == np.bool_

            assert np.all(el_ds["valid"][:]), "All packed slots must be valid when valid=True in varlen mode."


def test_valid_varlen_dict_matches_type_mask(simple_ntuples: FileDataset) -> None:
    """In varlen mode `valid=dict` is True only for packed slots with el_type in keep_values."""
    output_dir = os.path.join(test_data_dir, "hdf5_valid_varlen_dict_output")
    os.makedirs(output_dir, exist_ok=True)
    files = _run_valid_pipeline(
        simple_ntuples,
        output_dir,
        valid={"el": ("el_type", [1, 2])},
        include_el_type=True,
        varlen=True,
    )

    for fp in files:
        with h5py.File(fp, "r") as f:
            el_ds = f["el"]
            el_type = el_ds["el_type"][:]
            el_valid = el_ds["valid"][:]

            expected = (el_type == 1) | (el_type == 2)
            assert np.array_equal(el_valid, expected), "varlen valid does not match packed type_mask."


def test_valid_reserved_column_name_raises() -> None:
    """Passing a user-supplied 'valid' jagged column along with valid=True must crash."""
    with pytest.raises(ValueError, match="reserved"):
        Hdf5WriterProcessor(
            output_files_path=os.path.join(test_data_dir, "hdf5_valid_reserved_output"),
            flat_column_names=["run_number"],
            jagged_column_names={"el": ["el_pt", "valid"]},
            max_lengths={"el": 10},
            pad_values=-1.0,
            valid=True,
        )


def test_append_varlen_culens_valid(appended_hdf5_files: list[str]) -> None:
    """After append, culens must start at 0, be monotonic, and end at packed length."""
    if not _is_varlen(appended_hdf5_files):
        pytest.skip("Only applicable to varlen mode.")

    for hdf5_file in appended_hdf5_files:
        with h5py.File(hdf5_file, "r") as f:
            culens = f["el_culens"][:]
            packed_len = f["el"].shape[0]
            n_events = f["events"].shape[0]

            assert culens[0] == 0, "Culens must start with 0."
            assert culens[-1] == packed_len, f"Last culens ({culens[-1]}) != packed length ({packed_len})"
            assert len(culens) == n_events + 1, f"Culens length ({len(culens)}) != events + 1 ({n_events + 1})"
            assert np.all(np.diff(culens) >= 0), "Culens is not monotonically non-decreasing."
