import os

import awkward as ak
import pytest
from f9columnar.dataset_builder import RootPhysicsDataset
from f9columnar.histograms import HistogramProcessor
from f9columnar.processors import CheckpointProcessor, ProcessorsGraph
from f9columnar.processors_collection import ProcessorsCollection, decorate_branches
from f9columnar.run import ColumnarEventLoop
from f9columnar.utils.helpers import load_pickle

from tests.conftest import FileDataset, test_data_dir


@decorate_branches("el_pt", "el_eta", "generator_weight", "run_number")
class DummyHistogram(HistogramProcessor):
    def __init__(self) -> None:
        super().__init__()
        self.make_hist1d("el_pt_log_binning", 50, 20.0, 300.0, overflow=True, log=True)
        self.make_hist1d("el_pt_regular_binning", 30, 20.0, 300.0)

        self.make_histNd(
            "el_pt_vs_el_eta",
            {
                "el_pt": {"nbins": 50, "lower": 20.0, "upper": 300.0, "overflow": True, "log": True},
                "el_abs_eta": {"bins": [0.0, 0.7, 1.37, 1.52, 2.01, 2.47]},
            },
        )

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        arrays = arrays[ak.num(arrays["el_pt"]) > 0]

        if self.is_data:
            weight = ak.ones_like(arrays["run_number"])
        else:
            weight = arrays["generator_weight"]

        pt = arrays["el_pt"] / 1e3
        abs_eta = abs(arrays["el_eta"])

        pt, abs_eta = ak.firsts(pt), ak.firsts(abs_eta)

        self.fill_hist1d("el_pt_log_binning", pt, weight)
        self.fill_hist1d("el_pt_regular_binning", pt, weight)

        self.fill_histNd("el_pt_vs_el_eta", [pt, abs_eta], weight)

        self.add_metadata(self.reports)

        return {"arrays": arrays}


def get_dummy_hist_pipeline() -> tuple[ProcessorsGraph, ProcessorsCollection]:
    analysis_collection = ProcessorsCollection("analysisCollection")

    analysis_collection += DummyHistogram()

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        *analysis_collection.as_list(),
        CheckpointProcessor("output"),
    )
    analysis_graph.chain()

    return analysis_graph, analysis_collection


@pytest.mark.parametrize("num_workers", [0, 1, -1])
def test_histogram_processor(num_workers: int, simple_ntuples: FileDataset) -> None:
    cpu = os.cpu_count()
    if num_workers == -1 and (cpu is not None and cpu <= 1):
        pytest.skip("Requires more than 1 CPU core.")

    analysis_graph, analysis_collection = get_dummy_hist_pipeline()

    data_files, mc_files = [], []
    for i, f in enumerate(simple_ntuples.files):
        if i % 2 == 0:
            data_files.append(f)
        else:
            mc_files.append(f)

    data_datasets = [RootPhysicsDataset(name=simple_ntuples.name, root_files=data_files, is_data=True)]
    mc_datasets = [RootPhysicsDataset(name=simple_ntuples.name, root_files=mc_files, is_data=False)]

    dataloader_config = {
        "step_size": 2**10,
        "key": simple_ntuples.key,
        "num_workers": num_workers,
        "filter_name": analysis_collection.get_branch_name_filter(),
    }

    data_datasets[0].setup_dataloader(**dataloader_config).init_dataloader(analysis_graph)
    mc_datasets[0].setup_dataloader(**dataloader_config).init_dataloader(analysis_graph)

    save_path = os.path.join(test_data_dir, "hists")

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets,
        data_datasets=data_datasets,
        fit_postprocessors=False,
        cut_flow=False,
        save_path=save_path,
    )
    event_loop.run()

    saved_data_hists_path = os.path.join(save_path, f"proc_histogram_ds_{simple_ntuples.name}_id_0_hists.p")
    saved_mc_hists_path = os.path.join(save_path, f"proc_histogram_ds_{simple_ntuples.name}_id_0_hists.p")

    assert os.path.exists(saved_data_hists_path), "Saved data histogram file does not exist."
    assert os.path.exists(saved_mc_hists_path), "Saved MC histogram file does not exist."

    hists_data_dct = load_pickle(saved_data_hists_path)
    hists_mc_dct = load_pickle(saved_mc_hists_path)

    nominal_data_hists = hists_data_dct["hists"]["nominal"]
    nominal_mc_hists = hists_mc_dct["hists"]["nominal"]

    hist_dct = {"data": nominal_data_hists, "mc": nominal_mc_hists}

    expected_hist_keys = ["el_pt_log_binning", "el_pt_regular_binning", "el_pt_vs_el_eta"]

    for hist_key in expected_hist_keys:
        assert hist_dct["mc"][hist_key].values().sum() > 0.0
        assert hist_dct["data"][hist_key].values().sum() > 0.0

        assert hist_dct["mc"][hist_key].variances().sum() > 0.0
        assert hist_dct["data"][hist_key].variances().sum() > 0.0

        if hist_key == "el_pt_vs_el_eta":
            assert hist_dct["mc"][hist_key].values().shape == (49, 5)
            assert hist_dct["data"][hist_key].values().shape == (49, 5)
        elif hist_key == "el_pt_log_binning":
            assert hist_dct["mc"][hist_key].values().shape == (49,)
            assert hist_dct["data"][hist_key].values().shape == (49,)
        else:
            assert hist_dct["mc"][hist_key].values().shape == (30,)
            assert hist_dct["data"][hist_key].values().shape == (30,)
