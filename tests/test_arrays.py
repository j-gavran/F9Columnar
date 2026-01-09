import copy
from typing import cast

import awkward as ak
import numpy as np
import pytest
from f9columnar.arrays import Arrays, ArraysProcessor, GroupArrays
from f9columnar.dataset_builder import RootPhysicsDataset
from f9columnar.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.processors_collection import ProcessorsCollection, decorate_branches
from f9columnar.run import ColumnarEventLoop

from tests.conftest import FileDataset


@decorate_branches("el_pt", "el_eta", "el_phi", "mu_pt", "mu_eta", "mu_phi", "jet_pt", "run_number")
class DummyProcessor(Processor):
    def __init__(self) -> None:
        super().__init__(name="dummyProcessor")

    def run(self, arrays: Arrays) -> dict[str, Arrays]:
        assert len(arrays.fields) == len(self.branches)

        # test fields
        assert set(arrays.flat_fields) == {"run_number"}

        # test shape
        assert arrays.shape[0] != 0
        assert arrays.shape[1] == 1
        assert arrays.shape[2] == 7

        flat_array = copy.deepcopy(arrays["run_number"])
        jagged_array = copy.deepcopy(arrays["el_pt"])

        # test deletion
        del arrays["run_number"]
        del arrays["el_pt"]

        assert arrays.shape[1] == 0
        assert arrays.shape[2] == 6

        # test set item
        arrays["flat_new"] = flat_array
        arrays["jagged_new"] = jagged_array

        assert arrays.shape[1] == 1
        assert arrays.shape[2] == 7

        # test get item
        arrays_shape = copy.deepcopy(arrays.shape)

        slice_range = arrays[0:10]
        assert len(slice_range["flat_new"]) == 10
        assert len(slice_range["jagged_new"]) == 10

        slice_idx = arrays[0]
        assert type(slice_idx["flat_new"]) is np.int64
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


@decorate_branches("el_pt", "el_eta", "el_phi", "mu_pt", "mu_eta", "mu_phi", "jet_pt", "run_number")
class DummyGroupsProcessor(Processor):
    def __init__(self) -> None:
        super().__init__(name="dummyGroupsProcessor")

    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        assert len(arrays.fields) == len(self.branches)

        # test set item
        el_pt_new = ak.zeros_like(arrays["el_pt"])
        arrays["el", "new"] = el_pt_new

        assert ak.all(arrays["el_new"] == el_pt_new)
        assert "el_new" in arrays["el"].fields
        assert "el_new" in arrays["el"].jagged_fields  # type: ignore[union-attr]
        assert "el_new" in arrays.fields

        weight_new = np.ones(len(arrays["run_number"]))
        arrays["weight_new", "weight"] = weight_new
        assert ak.all(arrays["weight_new"]["weight_new_weight"] == 1.0)
        assert ak.all(arrays["weight_new", "weight_new_weight"] == 1.0)

        with pytest.raises(ValueError):
            arrays["el", None] = arrays["jet"]

        # test get item
        arrays_shape = copy.deepcopy(arrays.shape)

        slice_range = cast(Arrays, arrays["el"][0:10])  # type: ignore[index]
        slice_range_group = cast(GroupArrays, arrays["el", 0:10])
        slice_range_all = cast(GroupArrays, arrays[None, 0:10])

        assert slice_range.shape[0] == 10
        assert slice_range_group.shape["el"][0] == 10
        assert all([v[0] == 10 for v in slice_range_all.shape.values()])

        slice_idx = cast(Arrays, arrays["el"][0])  # type: ignore[index]
        slice_idx_group = cast(GroupArrays, arrays["el", 0])
        slice_idx_all = cast(GroupArrays, arrays[None, 0])

        assert slice_idx.shape[0] == 1
        assert slice_idx_group.shape["el"][0] == 1
        assert all([v[0] == 1 for v in slice_idx_all.shape.values()])

        slice_arr = cast(Arrays, arrays["el"][np.array([1, 2, 3])])  # type: ignore[index]
        slice_arr_group = cast(GroupArrays, arrays["el", np.array([1, 2, 3])])
        slice_arr_all = cast(GroupArrays, arrays[None, np.array([1, 2, 3])])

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
        assert arrays["el"].shape[0] <= arrays_shape["el"][0]  # type: ignore[index, operator]
        assert len(arrays) != 0

        return {"arrays": arrays}


def _get_dummy_arrays_pipeline(groups: list[str] | None = None) -> tuple[ProcessorsGraph, ProcessorsCollection]:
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
def test_arrays_processor(use_groups: bool, simple_ntuples: FileDataset) -> None:
    if use_groups:
        groups = ["el", "mu", "jet"]
    else:
        groups = None

    analysis_graph, analysis_collection = _get_dummy_arrays_pipeline(groups)

    mc_files = simple_ntuples.files
    mc_datasets = [RootPhysicsDataset(name=simple_ntuples.name, root_files=mc_files, is_data=False)]

    dataloader_config = {
        "step_size": 2**10,
        "key": simple_ntuples.key,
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
