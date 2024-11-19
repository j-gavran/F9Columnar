import awkward as ak
import h5py
import numpy as np
import pytest

from f9columnar.dataset_builder import ROOTPhysicsDataset
from f9columnar.hdf5_writer import DatasetHDF5Writer
from f9columnar.processors import (
    CheckpointPostprocessor,
    CheckpointProcessor,
    PostprocessorsGraph,
    Processor,
    ProcessorsGraph,
)
from f9columnar.processors_collection import ProcessorsCollection
from f9columnar.run import ColumnarEventLoop


class DummyProcessor(Processor):
    branch_names = ["el_pt_NOSYS", "el_eta", "el_phi", "runNumber"]

    def __init__(self):
        super().__init__(name="dummyProcessor")

    def run(self, arrays):
        arrays = arrays[ak.num(arrays["el_pt_NOSYS"]) > 0]

        for branch_name in self.branch_names:
            if branch_name == "runNumber":
                continue
            else:
                arrays[branch_name] = ak.firsts(arrays[branch_name])

        return {"arrays": arrays}


def get_dummy_pipeline():
    analysis_collection = ProcessorsCollection("analysisCollection")

    analysis_collection += DummyProcessor()

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        *analysis_collection.as_list(),
        CheckpointProcessor("output", save_arrays=True),
    )
    analysis_graph.chain()

    return analysis_graph, analysis_collection


def get_hdf5_dataset_pipeline():
    postprocessors_graph = PostprocessorsGraph()
    postprocessors_graph += CheckpointPostprocessor("input")
    postprocessors_graph += DatasetHDF5Writer(
        "tests/data/test_dataset.h5",
        dataset_name="test",
        chunk_shape=10000,
        column_names=["el_pt_NOSYS", "el_eta", "el_phi"],
        name="dummyHDF5Writer",
    )
    postprocessors_graph.chain()

    return postprocessors_graph


@pytest.mark.parametrize("write_mode", ["dataset", "dataset_piles", "ntuple", "ntuple_piles"])
def test_hdf5_dataset_writer(write_mode, seesaw_fakes_mc16a_dataset):
    analysis_graph, analysis_collection = get_dummy_pipeline()

    data_files = [f for f in seesaw_fakes_mc16a_dataset.files if "physics_Main" in f]
    data_datasets = [ROOTPhysicsDataset(name=seesaw_fakes_mc16a_dataset.name, root_files=data_files, is_data=True)]

    mc_files = [f for f in seesaw_fakes_mc16a_dataset.files if "physics_Main" not in f]
    mc_datasets = [ROOTPhysicsDataset(name=seesaw_fakes_mc16a_dataset.name, root_files=mc_files, is_data=False)]

    dataloader_config = {
        "step_size": 2**17,
        "key": seesaw_fakes_mc16a_dataset.key,
        "num_workers": 1,
        "filter_name": analysis_collection.branch_name_filter,
    }

    data_datasets[0].setup_dataloader(**dataloader_config).init_dataloader(analysis_graph)
    mc_datasets[0].setup_dataloader(**dataloader_config).init_dataloader(analysis_graph)

    if write_mode == "dataset":
        postprocessors_graph = get_hdf5_dataset_pipeline()
    else:
        pytest.skip("Not implemented")

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets,
        data_datasets=data_datasets,
        postprocessors_graph=postprocessors_graph,
        fit_postprocessors=True,
        cut_flow=False,
    )
    event_loop.run()

    with h5py.File(f"tests/data/test_{write_mode}.h5", "r") as f:
        assert not np.any(np.ravel(f["test"][:]) == 0.0)
        assert f["test"].shape[1] == 3
