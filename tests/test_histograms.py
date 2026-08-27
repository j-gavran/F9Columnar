from typing import Any

import os

import awkward as ak
import numpy as np
import pytest
from f9columnar.analysis.dataset_builder import RootPhysicsDataset
from f9columnar.analysis.histograms import HistogramProcessor, rebin_axis, rebin_axis_by_n, slice_axis
from f9columnar.pipeline.processors import CheckpointProcessor, ProcessorsGraph
from f9columnar.analysis.processors_collection import ProcessorsCollection, decorate_branches
from f9columnar.analysis.run import ColumnarEventLoop
from f9columnar.utils.helpers import load_pickle
from hist import Hist
from hist.axis import Regular, Variable
from hist.storage import Weight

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

    dataloader_config: dict[str, Any] = {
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


@pytest.fixture
def hist_1d() -> Hist:
    """1D histogram with 10 bins [0, 10), Weight storage, filled with known data."""
    h = Hist(Regular(10, 0, 10, name="x"), storage=Weight())
    # fill each bin with its index+1 so values = [1, 2, ..., 10]
    for i in range(10):
        center = i + 0.5
        h.fill(np.full(i + 1, center), weight=np.ones(i + 1))
    return h


@pytest.fixture
def hist_3d() -> Hist:
    """3D histogram (pt, eta, met) with Weight storage, filled with known data."""
    h = Hist(
        Variable([0, 5, 10, 20, 50, 100], name="pt"),
        Variable([0.0, 1.0, 2.0, 2.5], name="eta"),
        Regular(4, 0, 200, name="met"),
        storage=Weight(),
    )
    rng = np.random.default_rng(42)
    pt = rng.uniform(0, 100, 10000)
    eta = rng.uniform(0, 2.5, 10000)
    met = rng.uniform(0, 200, 10000)
    h.fill(pt, eta, met)
    return h


class TestRebinAxis:
    def test_1d_merges_bins(self, hist_1d: Hist) -> None:
        # merge pairs: [0,1], [2,3], [4,5], [6,7], [8,9] -> 5 bins
        new_edges = [0, 2, 4, 6, 8, 10]
        rebinned = rebin_axis(hist_1d, "x", new_edges)  # type: ignore

        assert len(rebinned.axes["x"].edges) - 1 == 5
        np.testing.assert_allclose(rebinned.values().sum(), hist_1d.values().sum())
        np.testing.assert_allclose(rebinned.variances().sum(), hist_1d.variances().sum())  # type: ignore
        # first new bin should be sum of old bins 0 and 1
        np.testing.assert_allclose(
            rebinned.values()[0],
            hist_1d.values()[0] + hist_1d.values()[1],
        )

    def test_1d_identity(self, hist_1d: Hist) -> None:
        # same edges -> same histogram
        old_edges = hist_1d.axes["x"].edges
        rebinned = rebin_axis(hist_1d, "x", old_edges)

        np.testing.assert_allclose(rebinned.values(), hist_1d.values())
        np.testing.assert_allclose(rebinned.variances(), hist_1d.variances())  # type: ignore

    def test_1d_arbitrary_edges(self, hist_1d: Hist) -> None:
        # new edges not aligned with old edges -> fractional overlap path
        # old edges: [0, 1, 2, ..., 10], new edges split at 3.5
        rebinned = rebin_axis(hist_1d, "x", [0, 3.5, 10])

        assert len(rebinned.axes["x"].edges) - 1 == 2
        # total should be conserved
        np.testing.assert_allclose(rebinned.values().sum(), hist_1d.values().sum())
        np.testing.assert_allclose(rebinned.variances().sum(), hist_1d.variances().sum())  # type: ignore
        # first bin [0, 3.5] = bins 0,1,2 fully + 0.5 of bin 3
        expected_first = hist_1d.values()[:3].sum() + 0.5 * hist_1d.values()[3]
        np.testing.assert_allclose(rebinned.values()[0], expected_first)

    def test_3d_arbitrary_edges(self, hist_3d: Hist) -> None:
        # pt old edges: [0, 5, 10, 20, 50, 100], new edges: [0, 7, 30, 100]
        rebinned = rebin_axis(hist_3d, "pt", [0, 7, 30, 100])

        assert rebinned.values().shape == (3, 3, 4)
        np.testing.assert_allclose(rebinned.values().sum(), hist_3d.values().sum(), rtol=1e-10)

    def test_3d_rebin_pt(self, hist_3d: Hist) -> None:
        # merge first two pt bins: [0,5,10] -> [0,10] and keep rest -> [0,10,20,50,100]
        new_edges = [0, 10, 20, 50, 100]
        rebinned = rebin_axis(hist_3d, "pt", new_edges)  # type: ignore

        assert rebinned.values().shape == (4, 3, 4)
        np.testing.assert_allclose(rebinned.values().sum(), hist_3d.values().sum())
        np.testing.assert_allclose(rebinned.variances().sum(), hist_3d.variances().sum())  # type: ignore
        # first new pt bin = sum of old bins 0 and 1
        np.testing.assert_allclose(
            rebinned.values()[0, :, :],
            hist_3d.values()[0, :, :] + hist_3d.values()[1, :, :],
        )

    def test_3d_rebin_eta(self, hist_3d: Hist) -> None:
        new_edges = [0.0, 2.0, 2.5]
        rebinned = rebin_axis(hist_3d, "eta", new_edges)

        assert rebinned.values().shape == (5, 2, 4)
        np.testing.assert_allclose(rebinned.values().sum(), hist_3d.values().sum())


class TestRebinAxisByN:
    def test_1d(self, hist_1d: Hist) -> None:
        rebinned = rebin_axis_by_n(hist_1d, "x", 5)

        assert len(rebinned.axes["x"].edges) - 1 == 5
        np.testing.assert_allclose(rebinned.values().sum(), hist_1d.values().sum())
        np.testing.assert_allclose(rebinned.variances().sum(), hist_1d.variances().sum())  # type: ignore

    def test_3d(self, hist_3d: Hist) -> None:
        rebinned = rebin_axis_by_n(hist_3d, "met", 2)

        assert len(rebinned.axes["met"].edges) - 1 == 2
        np.testing.assert_allclose(rebinned.values().sum(), hist_3d.values().sum())
        np.testing.assert_allclose(rebinned.variances().sum(), hist_3d.variances().sum())  # type: ignore


class TestSliceAxis:
    def test_1d(self, hist_1d: Hist) -> None:
        sliced = slice_axis(hist_1d, "x", 2.0, 8.0)

        assert sliced.axes["x"].edges[0] == pytest.approx(2.0)
        assert sliced.axes["x"].edges[-1] == pytest.approx(8.0)
        assert len(sliced.axes["x"].edges) - 1 == 6
        np.testing.assert_allclose(sliced.values(), hist_1d.values()[2:8])

    def test_3d(self, hist_3d: Hist) -> None:
        sliced = slice_axis(hist_3d, "pt", 10.0, 100.0)

        assert sliced.axes["pt"].edges[0] == pytest.approx(10.0)
        assert sliced.axes["pt"].edges[-1] == pytest.approx(100.0)
        # pt bins [10,20,50,100] -> 3 bins, other axes unchanged
        assert sliced.values().shape == (3, 3, 4)
        np.testing.assert_allclose(sliced.values(), hist_3d.values()[2:, :, :])
