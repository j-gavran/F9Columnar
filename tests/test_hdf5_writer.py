import awkward as ak
import h5py
import numpy as np
import pytest

from f9columnar.dataset_builder import RootPhysicsDataset
from f9columnar.hdf5_writer import (
    DatasetHdf5PileWriter,
    DatasetHdf5Writer,
    NtupleHdf5PileWriter,
    NtupleHdf5Writer,
    PileShuffler,
)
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


def get_hdf5_pipeline(write_mode, write_mc=True, write_data=True, postfix=""):
    postprocessors_graph = PostprocessorsGraph()
    postprocessors_graph += CheckpointPostprocessor("input")

    column_names = ["el_pt_NOSYS", "el_eta", "el_phi"]

    if write_mode == "dataset":
        postprocessors_graph += DatasetHdf5Writer(
            f"tests/data/test_{write_mode}{postfix}.h5",
            dataset_name="test",
            chunk_shape=1000,
            column_names=column_names,
            name="dummyHDF5Writer",
        )
    elif write_mode == "dataset_piles":
        postprocessors_graph += DatasetHdf5PileWriter(
            f"tests/data/test_{write_mode}{postfix}.h5",
            dataset_name="test",
            n_piles=10,
            pile_assignment="random",
            chunk_shape=1000,
            column_names=column_names,
            name="dummyHDF5Writer",
        )
    elif write_mode == "ntuple":
        postprocessors_graph += NtupleHdf5Writer(
            f"tests/data/test_{write_mode}{postfix}.h5",
            mc_column_names=column_names,
            data_column_names=column_names,
            chunk_shape=1000,
            write_mc=write_mc,
            write_data=write_data,
            name="dummyHDF5Writer",
        )
    elif write_mode == "ntuple_piles":
        postprocessors_graph += NtupleHdf5PileWriter(
            f"tests/data/test_{write_mode}{postfix}.h5",
            n_piles=10,
            pile_assignment="deque",
            mc_column_names=column_names,
            data_column_names=column_names,
            chunk_shape=1000,
            write_mc=write_mc,
            write_data=write_data,
            name="dummyHDF5Writer",
        )
    else:
        pytest.skip("Not implemented")

    postprocessors_graph.chain()

    return postprocessors_graph


@pytest.mark.parametrize("write_mode", ["dataset", "dataset_piles", "ntuple", "ntuple_piles"])
def test_hdf5_dataset_writer(write_mode, seesaw_fakes_mc16a_dataset):
    analysis_graph, analysis_collection = get_dummy_pipeline()

    data_files = [f for f in seesaw_fakes_mc16a_dataset.files if "physics_Main" in f]
    data_datasets = [RootPhysicsDataset(name=seesaw_fakes_mc16a_dataset.name, root_files=data_files, is_data=True)]

    mc_files = [f for f in seesaw_fakes_mc16a_dataset.files if "physics_Main" not in f]
    mc_datasets = [RootPhysicsDataset(name=seesaw_fakes_mc16a_dataset.name, root_files=mc_files, is_data=False)]

    dataloader_config = {
        "step_size": 2**17,
        "key": seesaw_fakes_mc16a_dataset.key,
        "num_workers": 1,
        "filter_name": analysis_collection.branch_name_filter,
    }

    data_datasets[0].setup_dataloader(**dataloader_config).init_dataloader(analysis_graph)
    mc_datasets[0].setup_dataloader(**dataloader_config).init_dataloader(analysis_graph)

    postprocessors_graph = get_hdf5_pipeline(write_mode)

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets,
        data_datasets=data_datasets,
        postprocessors_graph=postprocessors_graph,
        fit_postprocessors=True,
        cut_flow=False,
    )
    event_loop.run()

    with h5py.File(f"tests/data/test_{write_mode}.h5", "r") as f:
        if write_mode == "dataset":
            assert not np.any(np.ravel(f["test"][:]) == 0.0)
            assert f["test"].shape[1] == 3
            total = f["test"].shape[0]

        elif write_mode == "dataset_piles":
            piles = list(f["test"].keys())
            assert len(piles) == 10

            total = 0
            for pile in piles:
                assert not np.any(np.ravel(f["test"][pile][:]) == 0.0)
                assert f["test"][pile].shape[1] == 3
                total += f["test"][pile].shape[0]

        elif write_mode == "ntuple":
            data, mc = f["data"], f["mc"]
            assert not np.any(np.ravel(data[:]) == 0.0)
            assert not np.any(np.ravel(mc[:]) == 0.0)

            assert data.shape[1] == 3
            assert mc.shape[1] == 3

            total = data.shape[0] + mc.shape[0]

        elif write_mode == "ntuple_piles":
            data, mc = f["data"], f["mc"]

            assert len(data.keys()) == 10
            assert len(mc.keys()) == 10

            total = 0
            for data_pile in data.keys():
                assert not np.any(np.ravel(data[data_pile][:]) == 0.0)
                assert data[data_pile].shape[1] == 3
                total += data[data_pile].shape[0]

            for mc_pile in mc.keys():
                assert not np.any(np.ravel(mc[mc_pile][:]) == 0.0)
                assert mc[mc_pile].shape[1] == 3
                total += mc[mc_pile].shape[0]

        assert total == 6279516


@pytest.mark.parametrize("write_mode", ["dataset_piles", "ntuple_piles"])
def test_pile_shuffler(write_mode):
    file = f"tests/data/test_{write_mode}.h5"

    if write_mode == "dataset_piles":
        pile_shuffler = PileShuffler(file, "test")
    else:
        pile_shuffler = PileShuffler(file, ["data", "mc"])

    with h5py.File(file, "r") as f:
        p0_before = f["test"]["p0"][:] if write_mode == "dataset_piles" else f["data"]["p0"][:]

    pile_shuffler.shuffle()

    with h5py.File(file, "r") as f:
        p0_after = f["test"]["p0"][:] if write_mode == "dataset_piles" else f["data"]["p0"][:]

    assert not np.all(p0_before == p0_after)
