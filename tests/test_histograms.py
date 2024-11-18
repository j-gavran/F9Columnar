import os

import awkward as ak

from f9columnar.dataset_builder import ROOTPhysicsDataset
from f9columnar.histograms import HistogramMerger, HistogramProcessor, NtupleHistogramMerger
from f9columnar.object_collections import ObjectCollection
from f9columnar.processors import CheckpointPostprocessor, CheckpointProcessor, PostprocessorsGraph, ProcessorsGraph
from f9columnar.run import ColumnarEventLoop
from f9columnar.utils.helpers import load_pickle


class DummyBaseHistogram(HistogramProcessor):
    branch_name = ["el_pt_NOSYS", "el_eta", "generatorWeight_NOSYS"]

    def __init__(self, name, as_data, weights_field):
        super().__init__(name, as_data, weights_field)
        self.make_hist1d("el_pt_log_binning", 50, 30.0, 1000.0, overflow=True, log=True)
        self.make_hist1d("el_pt_regular_binning", 200, 30.0, 500.0)

        self.make_histNd(
            "el_pt_vs_el_eta",
            {
                "el_pt": {"nbins": 50, "lower": 30.0, "upper": 1000.0, "overflow": True, "log": True},
                "el_abs_eta": {"bins": [0.0, 0.7, 1.37, 1.52, 2.01, 2.47]},
            },
        )

    def run(self, arrays):
        arrays = arrays[ak.num(arrays["el_pt_NOSYS"]) > 0]

        pass_run, weight = self.init_run(arrays)

        if pass_run:
            return {"arrays": arrays}

        if self.is_data:
            assert ak.any(weight == 1.0), "Data weights should be 1.0!"
        else:
            assert ak.any(weight != 1.0), "MC weights should not be 1.0!"

        if not self.is_data and self.as_data:
            assert False, "MC histograms should not be processed in data mode!"

        if self.is_data and not self.as_data:
            assert False, "Data histograms should not be processed in MC mode!"

        pt = arrays["el_pt_NOSYS"] / 1e3
        abs_eta = abs(arrays["el_eta"])

        pt, abs_eta = ak.firsts(pt), ak.firsts(abs_eta)

        self.fill_hist1d("el_pt_log_binning", pt, weight, metadata=self.reports)
        self.fill_hist1d("el_pt_regular_binning", pt, weight, metadata=self.reports)

        self.fill_histNd("el_pt_vs_el_eta", [pt, abs_eta], weight, metadata=self.reports)

        return {"arrays": arrays}


class DummyMCHistogram(DummyBaseHistogram):
    def __init__(self):
        super().__init__("dummyMCHist", as_data=False, weights_field="generatorWeight_NOSYS")

    def run(self, arrays):
        return super().run(arrays)


class DummyDataHistogram(DummyBaseHistogram):
    def __init__(self):
        super().__init__("dummyDataHist", as_data=True, weights_field=None)

    def run(self, arrays):
        return super().run(arrays)


def get_dummy_hist_pipeline():
    analysis_collection = ObjectCollection("analysisCollection", init=False)

    analysis_collection += DummyMCHistogram()
    analysis_collection += DummyDataHistogram()

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        *analysis_collection.as_list(),
        CheckpointProcessor("output"),
    )
    analysis_graph.chain()

    return analysis_graph, analysis_collection


def test_histogram_processor(seesaw_fakes_mc16a_dataset):
    analysis_graph, analysis_collection = get_dummy_hist_pipeline()

    postprocessors_graph = PostprocessorsGraph()
    postprocessors_graph += CheckpointPostprocessor("input")
    postprocessors_graph += HistogramMerger(
        "histMerger",
        save_path="tests/data/test_hist.p",
        mc_hist_name="dummyMCHist",
        data_hist_name="dummyDataHist",
    )
    postprocessors_graph.chain()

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

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets,
        data_datasets=data_datasets,
        postprocessors_graph=postprocessors_graph,
        fit_postprocessors=True,
        cut_flow=False,
    )
    event_loop.run()

    assert os.path.isfile("tests/data/test_hist.p")
    hist_dct = load_pickle("tests/data/test_hist.p")

    assert "mc" in hist_dct
    assert "data" in hist_dct

    expected_hist_keys = ["el_pt_log_binning", "el_pt_regular_binning", "el_pt_vs_el_eta"]

    for hist_key in expected_hist_keys:
        assert hist_key in hist_dct["mc"]
        assert hist_key in hist_dct["data"]

    for hist_key in expected_hist_keys:
        assert hist_dct["mc"][hist_key].sum().value > 0.0
        assert hist_dct["mc"][hist_key].sum().value > 0.0

        assert hist_dct["mc"][hist_key].sum().variance > 0.0
        assert hist_dct["mc"][hist_key].sum().variance > 0.0

        if hist_key == "el_pt_vs_el_eta":
            assert hist_dct["mc"][hist_key].values().shape == (49, 5)
            assert hist_dct["data"][hist_key].values().shape == (49, 5)
        elif hist_key == "el_pt_log_binning":
            assert hist_dct["mc"][hist_key].values().shape == (49,)
            assert hist_dct["data"][hist_key].values().shape == (49,)
        else:
            assert hist_dct["mc"][hist_key].values().shape == (200,)
            assert hist_dct["data"][hist_key].values().shape == (200,)


def test_histogram_ntuple_merging(seesaw_fakes_mc16a_dataset):
    analysis_graph, analysis_collection = get_dummy_hist_pipeline()

    postprocessors_graph = PostprocessorsGraph()
    postprocessors_graph += CheckpointPostprocessor("input")
    postprocessors_graph += NtupleHistogramMerger(
        "histMerger",
        save_path="tests/data/test_hist.p",
        mc_hist_name="dummyMCHist",
        data_hist_name="dummyDataHist",
    )
    postprocessors_graph.chain()

    dataloader_config = {
        "step_size": 2**17,
        "key": seesaw_fakes_mc16a_dataset.key,
        "num_workers": 1,
        "filter_name": analysis_collection.branch_name_filter,
    }

    file_type_dct = {"Data": [], "Zee2jets": [], "Zee": []}
    for f in seesaw_fakes_mc16a_dataset.files:
        if "physics_Main" in f:
            file_type_dct["Data"].append(f)
        elif "Sh_2211_Zee2jets" in f:
            file_type_dct["Zee2jets"].append(f)
        else:
            file_type_dct["Zee"].append(f)

    ds_data = ROOTPhysicsDataset(name="Data_16", root_files=file_type_dct["Data"], is_data=True)
    ds_zee2jets = ROOTPhysicsDataset(name="Zee2jets_MC16a", root_files=file_type_dct["Zee2jets"], is_data=False)
    ds_zee = ROOTPhysicsDataset(name="Zee_MC16a", root_files=file_type_dct["Zee"], is_data=False)

    dss = [ds_data, ds_zee2jets, ds_zee]
    for ds in dss:
        ds.setup_dataloader(**dataloader_config).init_dataloader(analysis_graph)

    event_loop = ColumnarEventLoop(
        mc_datasets=[ds_zee2jets, ds_zee],
        data_datasets=[ds_data],
        postprocessors_graph=postprocessors_graph,
        fit_postprocessors=True,
        cut_flow=False,
    )
    event_loop.run()

    assert os.path.isfile("tests/data/test_hist.p")
    hist_dct = load_pickle("tests/data/test_hist.p")

    expected_hist_keys = {"el_pt_log_binning", "el_pt_regular_binning", "el_pt_vs_el_eta"}

    assert set(file_type_dct.keys()) == set(hist_dct.keys())
    assert expected_hist_keys == set(hist_dct["Data"].keys())
    assert expected_hist_keys == set(hist_dct["Zee2jets"].keys())
    assert expected_hist_keys == set(hist_dct["Zee"].keys())
