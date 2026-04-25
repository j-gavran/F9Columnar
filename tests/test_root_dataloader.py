import os

import awkward as ak
import pytest
from f9columnar.dataset_builder import RootPhysicsDataset
from f9columnar.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.processors_collection import ProcessorsCollection, decorate_branches
from f9columnar.root_dataloader import get_root_dataloader
from f9columnar.run import ColumnarEventLoop

from tests.conftest import FileDataset, test_data_dir


def _filter_pt_branches(name: str) -> bool:
    return name in ["el_pt", "mu_pt", "jet_pt"]


@pytest.mark.parametrize("step_size", [2**10, 2**12])
@pytest.mark.parametrize("num_workers", [0, 1, -1])
def test_get_root_dataloader(step_size: int, num_workers: int, simple_ntuples: FileDataset) -> None:
    cpu = os.cpu_count()
    if num_workers == -1 and (cpu is not None and cpu <= 1):
        pytest.skip("Requires more than 1 CPU core.")

    result = get_root_dataloader(
        simple_ntuples.name,
        files=simple_ntuples.files,
        key=simple_ntuples.key,
        step_size=step_size,
        num_workers=num_workers,
        processors=None,
        filter_name=_filter_pt_branches,
    )
    assert result is not None
    dl, total, _ = result

    assert total == simple_ntuples.total_events

    total_dl = 0
    for batch in dl:
        arrays, _ = batch
        total_dl += len(arrays)

    assert total == total_dl


@decorate_branches("el_pt", "mu_pt", "jet_pt")
class DummyPtProcessor(Processor):
    el_pt: ak.Array
    mu_pt: ak.Array
    jet_pt: ak.Array

    def __init__(self, total_events: int | None = None) -> None:
        super().__init__(name="ptDummyProcessor")
        self.total_events = total_events
        self.count_events = 0

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        assert len(set(arrays.fields) - {self.el_pt, self.mu_pt, self.jet_pt}) == 0

        self.count_events += len(arrays)

        return {"arrays": arrays}

    def finalize(self) -> None:
        if self.total_events is not None:
            assert self.count_events == self.total_events


@pytest.mark.parametrize("step_size", [2**10, 2**12])
@pytest.mark.parametrize("num_workers", [1, -1])
def test_root_dataloader_pipeline(step_size: int, num_workers: int, simple_ntuples: FileDataset) -> None:
    cpu = os.cpu_count()
    if num_workers == -1 and (cpu is not None and cpu <= 1):
        pytest.skip("Requires more than 1 CPU core.")

    analysis_collection = ProcessorsCollection("analysisCollection")

    analysis_collection += DummyPtProcessor(simple_ntuples.total_events // 2 if num_workers == 1 else None)

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        *analysis_collection.as_list(),
        CheckpointProcessor("output"),
    )
    analysis_graph.chain()

    analysis_graph.draw(file_path="tests/data/graph.pdf")

    data_only, mc_only = False, False

    data_files, mc_files = [], []
    for i, f in enumerate(simple_ntuples.files):
        if i % 2 == 0:
            data_files.append(f)
        else:
            mc_files.append(f)

    data_datasets = [RootPhysicsDataset(name=simple_ntuples.name + "_data", root_files=data_files, is_data=True)]
    mc_datasets = [RootPhysicsDataset(name=simple_ntuples.name + "_mc", root_files=mc_files, is_data=False)]

    dataloader_config = {
        "step_size": step_size,
        "key": simple_ntuples.key,
        "num_workers": num_workers,
        "filter_name": analysis_collection.get_branch_name_filter(),
    }

    for root_dataset in data_datasets:
        root_dataset.setup_dataloader(**dataloader_config)
        root_dataset.init_dataloader(processors=analysis_graph)

    for root_dataset in mc_datasets:
        root_dataset.setup_dataloader(**dataloader_config)
        root_dataset.init_dataloader(processors=analysis_graph)

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets,
        data_datasets=data_datasets,
        postprocessors_graph=None,
        fit_postprocessors=False,
        cut_flow=False,
        save_path=test_data_dir,
    )
    event_loop.run(data_only=data_only, mc_only=mc_only)
