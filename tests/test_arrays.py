import copy

import awkward as ak
import numpy as np
import pytest

from f9columnar.arrays import ArraysProcessor
from f9columnar.dataset_builder import RootPhysicsDataset
from f9columnar.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.processors_collection import ProcessorsCollection
from f9columnar.run import ColumnarEventLoop

TEST_BRANCH_NAMES = [
    "el_pt_NOSYS",
    "el_phi",
    "el_caloCluster_eta",
    "el_selected_NOSYS",
    "el_effSF_Reco_NOSYS",
    "el_effSF_Isol_Tight_FCLoose_NOSYS",
    "el_effSF_PID_Tight_NOSYS",
    "el_effSF_Chflip_Tight_FCLoose_NOSYS",
    "mu_pt_NOSYS",
    "mu_phi",
    "mu_eta",
    "mu_selected_NOSYS",
    "met_NOSYS",
    "met_phi_NOSYS",
    "jet_selected_NOSYS",
    "jet_FTag_DL1r_FixedCutBEff_77",
    "JVTEfficiency_NOSYS",
    "FTagEfficiency_DL1r_FixedCutBEff_77_NOSYS",
    "pileupWeight_NOSYS",
    "generatorWeight_NOSYS",
]


class DummyProcessor(Processor):
    branch_names = TEST_BRANCH_NAMES

    def __init__(self):
        super().__init__(name="dummyProcessor")
        pass

    def run(self, arrays):
        assert len(arrays.fields) == len(TEST_BRANCH_NAMES)

        # test fields
        assert set(arrays.flat_fields) == {
            "generatorWeight_NOSYS",
            "pileupWeight_NOSYS",
            "JVTEfficiency_NOSYS",
            "FTagEfficiency_DL1r_FixedCutBEff_77_NOSYS",
        }

        # test shape
        assert arrays.shape[0] != 0
        assert arrays.shape[1] == 4
        assert arrays.shape[2] == 16

        flat_array = copy.deepcopy(arrays["generatorWeight_NOSYS"])
        jagged_array = copy.deepcopy(arrays["el_pt_NOSYS"])

        # test deletion
        del arrays["generatorWeight_NOSYS"]
        del arrays["el_pt_NOSYS"]

        assert arrays.shape[1] == 3
        assert arrays.shape[2] == 15

        # test set item
        arrays["flat_new"] = flat_array
        arrays["jagged_new"] = jagged_array

        assert arrays.shape[1] == 4
        assert arrays.shape[2] == 16

        # test get item
        arrays_shape = copy.deepcopy(arrays.shape)

        slice_range = arrays[0:10]
        assert len(slice_range["flat_new"]) == 10
        assert len(slice_range["jagged_new"]) == 10

        slice_idx = arrays[0]
        assert type(slice_idx["flat_new"]) is np.float32
        assert type(slice_idx["jagged_new"]) is ak.Array

        slice_arr = arrays[np.array([1, 2, 3])]
        assert len(slice_arr["flat_new"]) == 3
        assert len(slice_arr["jagged_new"]) == 3

        assert arrays.shape == arrays_shape

        # test remove empty
        arrays.remove_empty(all_fields=False)
        assert arrays.shape[0] <= arrays_shape[0]

        arrays.remove_empty(all_fields=True)
        assert arrays.shape[0] <= arrays_shape[0]

        return {"arrays": arrays}


class DummyGroupsProcessor(Processor):
    branch_names = TEST_BRANCH_NAMES

    def __init__(self):
        super().__init__(name="dummyProcessor")
        pass

    def run(self, arrays):
        assert len(arrays.fields) == len(TEST_BRANCH_NAMES)

        # test set item
        met_new = ak.zeros_like(arrays["met_NOSYS"])
        arrays["met", "new"] = met_new
        assert ak.all(arrays["met_new"] == met_new)
        assert "met_new" in arrays["met"].fields
        assert "met_new" in arrays["met"].jagged_fields
        assert "met_new" in arrays.fields

        el_pt_new = ak.ones_like(arrays["el_pt_NOSYS"])
        arrays["el_new", "el_pt"] = el_pt_new
        assert arrays["el_new"].fields == ["el_new_el_pt"]

        weight_new = np.ones(len(arrays["generatorWeight_NOSYS"]))
        arrays["weight_new", "weight"] = weight_new
        assert ak.all(arrays["weight_new"]["weight_new_weight"] == 1.0)
        assert ak.all(arrays["weight_new", "weight_new_weight"] == 1.0)

        with pytest.raises(ValueError):
            arrays["el", None] = arrays["met"]

        with pytest.raises(ValueError):
            arrays["el"] = arrays["met"]

        # test get item
        arrays_shape = copy.deepcopy(arrays.shape)

        slice_range = arrays["el"][0:10]
        slice_range_group = arrays["el", 0:10]
        slice_range_all = arrays[None, 0:10]

        assert slice_range.shape[0] == 10
        assert slice_range_group.shape["el"][0] == 10
        assert all([v[0] == 10 for v in slice_range_all.shape.values()])

        slice_idx = arrays["el"][0]
        slice_idx_group = arrays["el", 0]
        slice_idx_all = arrays[None, 0]

        assert slice_idx.shape[0] == 1
        assert slice_idx_group.shape["el"][0] == 1
        assert all([v[0] == 1 for v in slice_idx_all.shape.values()])

        slice_arr = arrays["el"][np.array([1, 2, 3])]
        slice_arr_group = arrays["el", np.array([1, 2, 3])]
        slice_arr_all = arrays[None, np.array([1, 2, 3])]

        assert slice_arr.shape[0] == 3
        assert slice_arr_group.shape["el"][0] == 3
        assert all([v[0] == 3 for v in slice_arr_all.shape.values()])

        assert arrays.shape == arrays_shape

        # test deletion
        del arrays["el_new"]
        assert "el_new" not in arrays.groups

        del arrays["weight_new"]
        assert "weight_new" not in arrays.groups

        del arrays["mu_eta"]
        assert "mu_eta" not in arrays.fields

        # test remove empty
        arrays.remove_empty()
        assert arrays["el"].shape[0] <= arrays_shape["el"][0]
        assert len(arrays) != 0

        return {"arrays": arrays}


def get_dummy_arrays_pipeline(groups=None):
    analysis_collection = ProcessorsCollection("analysisCollection")

    if groups is not None:
        analysis_collection += ArraysProcessor(groups=groups)
        analysis_collection += DummyGroupsProcessor()
    else:
        analysis_collection += ArraysProcessor()
        analysis_collection += DummyProcessor()

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        *analysis_collection.as_list(),
        CheckpointProcessor("output"),
    )
    analysis_graph.chain()

    return analysis_graph, analysis_collection


@pytest.mark.parametrize("use_groups", [False, True])
def test_arrays_processor(use_groups, seesaw_fakes_mc16a_dataset):
    if use_groups:
        groups = ["el", "mu", "jet", "met"]
    else:
        groups = None

    analysis_graph, analysis_collection = get_dummy_arrays_pipeline(groups)

    mc_files = [f for f in seesaw_fakes_mc16a_dataset.files if "physics_Main" not in f]
    mc_datasets = [RootPhysicsDataset(name=seesaw_fakes_mc16a_dataset.name, root_files=mc_files, is_data=False)]

    dataloader_config = {
        "step_size": 2**17,
        "key": seesaw_fakes_mc16a_dataset.key,
        "num_workers": 1,
        "filter_name": analysis_collection.branch_name_filter,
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
