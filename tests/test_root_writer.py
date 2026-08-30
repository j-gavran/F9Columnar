import glob
import os
from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import pytest
import uproot
from f9columnar.analysis.dataset_builder import RootPhysicsDataset
from f9columnar.pipeline.processors import (
    CheckpointPostprocessor,
    CheckpointProcessor,
    PostprocessorsGraph,
    ProcessorsGraph,
)
from f9columnar.analysis.root_writer import RootWriterPostprocessor
from f9columnar.analysis.run import ColumnarEventLoop

from tests.conftest import FileDataset, test_data_dir


def get_root_writer_pipeline(
    output_path: str, events_per_file: int, save_file_prefix: str = ""
) -> tuple[ProcessorsGraph, PostprocessorsGraph]:
    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        CheckpointProcessor("output", save_arrays=True),
    )
    analysis_graph.chain()

    postprocessors_graph = PostprocessorsGraph()
    postprocessors_graph.add(
        CheckpointPostprocessor("postInput"),
        RootWriterPostprocessor(
            output_files_path=output_path,
            events_per_file=events_per_file,
            save_file_prefix=save_file_prefix,
            save_node="output",
            tree_name="physics",
        ),
    )
    postprocessors_graph.chain()

    return analysis_graph, postprocessors_graph


@pytest.mark.parametrize("events_per_file", [5000, 9000, 9001, 9999, 100001])
@pytest.mark.parametrize("num_workers", [0])
def test_root_writer(num_workers: int, events_per_file: int, simple_ntuples: FileDataset) -> None:
    cpu = os.cpu_count()
    if num_workers == -1 and (cpu is not None and cpu <= 1):
        pytest.skip("Requires more than 1 CPU core.")

    output_dir = os.path.join(test_data_dir, "root_writer_output")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, f"test_w{num_workers}_epf{events_per_file}.root")
    save_file_prefix = f"test_w{num_workers}_epf{events_per_file}_"

    for stale in glob.glob(os.path.join(output_dir, f"{save_file_prefix}*_output_*.root")):
        os.remove(stale)

    analysis_graph, postprocessors_graph = get_root_writer_pipeline(output_path, events_per_file, save_file_prefix)

    mc_files = simple_ntuples.files

    mc_datasets = [RootPhysicsDataset(name=simple_ntuples.name, root_files=mc_files, is_data=False)]

    mc_datasets[0].setup_dataloader(step_size=2**10, key=simple_ntuples.key, num_workers=num_workers).init_dataloader(
        analysis_graph
    )

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets,
        postprocessors_graph=postprocessors_graph,
        fit_postprocessors=True,
        cut_flow=False,
    )
    event_loop.run(mc_only=True)

    output_files = sorted(
        glob.glob(os.path.join(output_dir, f"{save_file_prefix}*_output_*.root")),
        key=lambda p: int(Path(p).stem.rsplit("_", 1)[1]),
    )

    assert len(output_files) > 0, "No output ROOT files were created."

    total_events_written = 0

    for f_path in output_files:
        with uproot.open(f_path) as f:
            tree = f["physics"]
            n_entries = tree.num_entries

            assert n_entries > 0, f"Empty tree in {f_path}"
            total_events_written += n_entries

    if num_workers == 1:
        assert total_events_written == simple_ntuples.total_events, (
            f"Total events written ({total_events_written}) does not match input ({simple_ntuples.total_events})."
        )

    for f_path in output_files[:-1]:
        with uproot.open(f_path) as f:
            assert f["physics"].num_entries == events_per_file, (
                f"Non-last file {f_path} has {f['physics'].num_entries} events, expected {events_per_file}."
            )

    with uproot.open(output_files[-1]) as f:
        last_n = f["physics"].num_entries
        assert last_n <= events_per_file, f"Last file has {last_n} events, exceeds events_per_file={events_per_file}."

    with uproot.open(output_files[0]) as f:
        tree = f["physics"]
        branch_names = tree.keys()

        assert len(branch_names) > 0, "No branches found in output ROOT file."

        expected_len = events_per_file if len(output_files) > 1 else tree.num_entries
        for branch_name in branch_names:
            arr = tree[branch_name].array()
            assert len(arr) == expected_len

    for f_path in output_files:
        os.remove(f_path)


def _jagged_chunk(n_events: int, seed: int) -> ak.Array:
    rng = np.random.default_rng(seed)
    counts = rng.integers(30, 50, n_events)
    offsets = np.zeros(n_events + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    jagged = ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(offsets),
            ak.contents.NumpyArray(rng.random(int(offsets[-1])).astype(np.float32)),
        )
    )

    return ak.Array({"jet_pt": rng.random(n_events).astype(np.float32), "part_pt": jagged})


def test_writer_remainder_does_not_retain_written_events(tmp_path: Any) -> None:
    """An `events_per_file` that does not divide the incoming chunks leaves a remainder every round.
    An awkward slice keeps the content buffer of the array it came from, so without packing the
    remainder the concatenate of the next round copies the already written events along again."""
    writer = RootWriterPostprocessor(output_files_path=str(tmp_path), events_per_file=512)
    writer.reports = {}

    waste = []
    for i in range(30):
        writer.run({"output": {"arrays": _jagged_chunk(700, i)}, "metadata": {"reports": {"name": "t"}}})

        if not writer._buffer_parts:
            continue

        layout = writer._buffer_parts[0]["part_pt"].layout
        offsets = np.asarray(layout.offsets.data)
        content = np.asarray(layout.content.data)
        addressed = int(offsets[-1]) - int(offsets[0])
        waste.append(content.shape[0] / max(addressed, 1))

    assert waste, "the writer never carried a remainder, the test would prove nothing"
    # a packed remainder holds exactly what it addresses, an unpacked one drags the written events along
    assert max(waste) < 2.0, f"remainder keeps written events, held/addressed = {max(waste):.1f}"
