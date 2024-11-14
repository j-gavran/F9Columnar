import awkward as ak
import matplotlib.pyplot as plt
import numpy as np
import vector

from f9columnar.dataset_builder import ROOTPhysicsDataset
from f9columnar.histograms import HistogramMerger, HistogramProcessor
from f9columnar.object_collections import ObjectCollection
from f9columnar.processors import CheckpointPostprocessor, CheckpointProcessor, PostprocessorsGraph, ProcessorsGraph
from f9columnar.run import ColumnarEventLoop
from f9columnar.utils.helpers import dump_json, load_pickle, open_root_file
from f9columnar.utils.loggers import setup_logger


class Q1(HistogramProcessor):
    branch_name = "MET_pt"

    def __init__(self):
        super().__init__(name="Q1", as_data=True)
        self.make_hist1d("Q1", 100, 0.0, 200.0)

    def run(self, arrays):
        met = arrays[self.branch_name]
        self.fill_hist1d("Q1", met, weight=None, metadata=self.reports)

        return {"arrays": arrays}


class Q2(HistogramProcessor):
    branch_name = "Jet_pt"

    def __init__(self):
        super().__init__(name="Q2", as_data=True)
        self.make_hist1d("Q2", 100, 0.0, 200.0)

    def run(self, arrays):
        jet_pt = arrays[self.branch_name]
        jet_pt = ak.flatten(jet_pt)

        self.fill_hist1d("Q2", jet_pt, weight=None, metadata=self.reports)

        return {"arrays": arrays}


class Q3(HistogramProcessor):
    branch_name = ["Jet_pt", "Jet_eta"]

    def __init__(self):
        super().__init__(name="Q3", as_data=True)
        self.make_hist1d("Q3", 100, 0.0, 200.0)

    def run(self, arrays):
        jet_pt = arrays[self.branch_name[0]]
        jet_pt = ak.flatten(jet_pt)

        jet_eta = arrays[self.branch_name[1]]
        jet_eta = ak.flatten(jet_eta)

        mask_eta = abs(jet_eta) < 1.0

        jet_pt = jet_pt[mask_eta]

        self.fill_hist1d("Q3", jet_pt, weight=None, metadata=self.reports)

        return {"arrays": arrays}


class Q4(HistogramProcessor):
    branch_name = ["Jet_pt", "MET_pt"]

    def __init__(self):
        super().__init__(name="Q4", as_data=True)
        self.make_hist1d("Q4", 100, 0.0, 200.0)

    def run(self, arrays):
        mask = ak.sum(arrays[self.branch_name[0]] > 40.0, axis=1) >= 2

        met = arrays[self.branch_name[1]][mask]

        self.fill_hist1d("Q4", met, weight=None, metadata=self.reports)

        return {"arrays": arrays}


class Q5(HistogramProcessor):
    branch_name = ["MET_pt", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge"]

    def __init__(self):
        super().__init__(name="Q5", as_data=True)
        self.make_hist1d("Q5", 100, 0.0, 200.0)

    def run(self, arrays):
        charge_pairs = ak.combinations(arrays["Muon_charge"], 2, fields=["mu1", "mu2"])

        charge_mask = charge_pairs["mu1"] == -charge_pairs["mu2"]
        charge_mask = ak.any(charge_mask, axis=1)

        arrays = arrays[charge_mask]

        muon_vec = vector.zip(
            {
                "pt": arrays["Muon_pt"],
                "eta": arrays["Muon_eta"],
                "phi": arrays["Muon_phi"],
                "m": arrays["Muon_mass"],
            },
        )

        inv_mass = ak.sum(muon_vec, axis=1).mass
        inv_mass_mask = (inv_mass > 60.0) & (inv_mass < 120.0)

        arrays = arrays[inv_mass_mask]

        self.fill_hist1d("Q5", arrays["MET_pt"], weight=None, metadata=self.reports)

        return {"arrays": arrays}


class Q6(HistogramProcessor):
    branch_name = ["Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass", "Jet_btag"]

    def __init__(self):
        super().__init__(name="Q6", as_data=True)
        self.make_hist1d("Q6_jet", 100, 0.0, 200.0)
        self.make_hist1d("Q6_btag", 100, 0.0, 1.0)

    def run(self, arrays):
        jet_vec = vector.zip(
            {
                "pt": arrays["Jet_pt"],
                "phi": arrays["Jet_phi"],
                "eta": arrays["Jet_eta"],
                "m": arrays["Jet_mass"],
                "btag": arrays["Jet_btag"],
            },
        )

        tri_jet = ak.combinations(jet_vec, 3, fields=["j1", "j2", "j3"])

        j1_vec, j2_vec, j3_vec = tri_jet["j1"], tri_jet["j2"], tri_jet["j3"]

        tri_jet["p4"] = vector.zip(
            {
                "px": j1_vec.px + j2_vec.px + j3_vec.px,
                "py": j1_vec.py + j2_vec.py + j3_vec.py,
                "pz": j1_vec.pz + j2_vec.pz + j3_vec.pz,
                "m": j1_vec.m + j2_vec.m + j3_vec.m,
            }
        )

        closest_mask = ak.singletons(ak.argmin(abs(tri_jet["p4"].m - 172.5), axis=1))
        tri_jet = ak.flatten(tri_jet[closest_mask])

        self.fill_hist1d("Q6_jet", tri_jet["p4"].pt, weight=None, metadata=self.reports)

        max_btag = np.maximum(
            tri_jet["j1"]["btag"],
            np.maximum(tri_jet["j2"]["btag"], tri_jet["j3"]["btag"]),
        )

        self.fill_hist1d("Q6_btag", max_btag, weight=None, metadata=self.reports)

        return {"arrays": arrays}


class Q7(HistogramProcessor):
    branch_name = ["Jet_pt", "Jet_eta", "Jet_phi", "Electron_eta", "Electron_phi", "Muon_eta", "Muon_phi"]

    def __init__(self):
        super().__init__(name="Q7", as_data=True)
        self.make_hist1d("Q7", 100, 0.0, 200.0)

    def run(self, arrays):
        jet_vec = vector.zip(
            {
                "pt": arrays["Jet_pt"],
                "phi": arrays["Jet_phi"],
                "eta": arrays["Jet_eta"],
            },
        )
        jet_vec = jet_vec[jet_vec.pt > 30.0]

        electron_vec = vector.zip(
            {
                "pt": ak.zeros_like(arrays["Electron_phi"]),
                "phi": arrays["Electron_phi"],
                "eta": arrays["Electron_eta"],
            },
        )
        electron_vec = electron_vec[electron_vec.pt > 10.0]

        muon_vec = vector.zip(
            {
                "pt": ak.zeros_like(arrays["Muon_phi"]),
                "phi": arrays["Muon_phi"],
                "eta": arrays["Muon_eta"],
            },
        )
        muon_vec = muon_vec[muon_vec.pt > 10.0]

        jet_vec_cart, muon_vec_cart = ak.unzip(ak.cartesian([jet_vec, muon_vec], axis=1, nested=True))
        dR_muon = jet_vec_cart.deltaR(muon_vec_cart)

        jet_vec_cart, electron_vec_cart = ak.unzip(ak.cartesian([jet_vec, electron_vec], axis=1, nested=True))
        dR_electron = jet_vec_cart.deltaR(electron_vec_cart)

        mask_dR_muon = ak.all(dR_muon > 0.4, axis=2)
        mask_dR_electron = ak.all(dR_electron > 0.4, axis=2)

        mask = mask_dR_muon & mask_dR_electron

        jets = jet_vec[mask]

        jets_sum = ak.sum(jets, axis=1)

        self.fill_hist1d("Q7", jets_sum.pt, weight=None, metadata=self.reports)

        return {"arrays": arrays}


class Q8(HistogramProcessor):
    electrons = ["Electron_pt", "Electron_charge", "Electron_phi", "Electron_eta", "Electron_mass", "Electron_pdgId"]
    muons = ["Muon_pt", "Muon_charge", "Muon_phi", "Muon_eta", "Muon_mass", "Muon_pdgId"]
    met = ["MET_pt", "MET_phi"]

    def __init__(self):
        super().__init__(name="Q8", as_data=True)
        self.branch_name = self.electrons + self.muons + self.met
        self.lepton_fields = [el.split("_")[1] for el in self.electrons]

        self.make_hist1d("Q8", 100, 0.0, 200.0)

    def run(self, arrays):
        arrays["Electron_pdgId"] = -11 * arrays["Electron_charge"]
        arrays["Muon_pdgId"] = -13 * arrays["Muon_charge"]

        met = vector.zip(
            {
                "pt": arrays["MET_pt"],
                "phi": arrays["MET_phi"],
                "eta": ak.zeros_like(arrays["MET_pt"]),
                "m": ak.zeros_like(arrays["MET_pt"]),
            },
        )

        leptons = {}
        for i, (el, mu) in enumerate(zip(self.electrons, self.muons)):
            leptons[self.lepton_fields[i]] = ak.concatenate([arrays[el], arrays[mu]], axis=1)

        leptons = vector.zip(leptons)

        num_mask = ak.num(leptons) >= 3

        met = met[num_mask]
        leptons = leptons[num_mask]

        pair = ak.argcombinations(leptons, 2, fields=["l1", "l2"])

        same_flavor_opposite_charge_mask = leptons[pair["l1"]]["pdgId"] == -leptons[pair["l2"]]["pdgId"]
        pair = pair[same_flavor_opposite_charge_mask]

        pair_mass = (leptons[pair["l1"]] + leptons[pair["l2"]]).mass

        closest_mask = ak.argmin(abs(pair_mass - 91.2), axis=1)
        closest_mask = ak.singletons(closest_mask)
        pair = pair[closest_mask]

        met = met[ak.num(pair) > 0]
        leptons = leptons[ak.num(pair) > 0]
        pair = pair[ak.num(pair) > 0][:, 0]

        l3 = ak.local_index(leptons)
        l3 = l3[(l3 != pair["l1"]) & (l3 != pair["l2"])]
        l3 = l3[ak.argmax(leptons[l3].pt, axis=1, keepdims=True)]
        l3 = leptons[l3][:, 0]

        mt = np.sqrt(2 * l3.pt * met.pt * (1 - np.cos(met.deltaphi(l3))))

        self.fill_hist1d("Q8", mt, weight=None, metadata=self.reports)

        return {"arrays": arrays}


def dump_branches(root_file, key):
    f_data = open_root_file(root_file, to_arrays=False, key=key)
    branches = f_data.keys()

    dump_json({"branches": branches}, "benchmark/data/branches.json")

    return branches


QUERIES = [Q1, Q2, Q3, Q4, Q5, Q6, Q7, Q8]


def run_benchmark(root_file, dataloader_config, query):
    assert query in [1, 2, 3, 4, 5, 6, 7, 8]

    analysis_collection = ObjectCollection("analysisCollection", init=False)

    processor_query = QUERIES[query - 1]()

    analysis_collection += processor_query

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        *analysis_collection.as_list(),
        CheckpointProcessor("output"),
    )
    analysis_graph.chain()

    analysis_graph.draw(file_path="benchmark/data/graph.pdf")

    postprocessors_graph = PostprocessorsGraph()
    postprocessors_graph += CheckpointPostprocessor("input")
    postprocessors_graph += HistogramMerger(
        f"Q{query}",
        save_path=f"benchmark/data/q{query}.p",
        mc_hist_name=None,
        data_hist_name=f"Q{query}",
    )
    postprocessors_graph.chain()

    root_dataset = ROOTPhysicsDataset(name="Events", root_files=root_file, is_data=True)

    dataloader_config["filter_name"] = analysis_collection.branch_name_filter

    root_dataset.setup_dataloader(**dataloader_config)
    root_dataset.init_dataloader(processors=analysis_graph)

    event_loop = ColumnarEventLoop(
        mc_datasets=None,
        data_datasets=[root_dataset],
        postprocessors_graph=postprocessors_graph,
        fit_postprocessors=True,
        cut_flow=False,
    )
    event_loop.run(data_only=True)

    if query == 6:
        hist_jet = load_pickle(f"benchmark/data/q{query}.p")["data"][f"Q{query}_jet"]
        hist_btag = load_pickle(f"benchmark/data/q{query}.p")["data"][f"Q{query}_btag"]
        hists, names, xlabels = [hist_jet, hist_btag], ["q6_jet", "q6_btag"], ["Jet", "btag"]
    else:
        hist = load_pickle(f"benchmark/data/q{query}.p")["data"][f"Q{query}"]
        hists, names, xlabels = [hist], [f"q{query}"], [analysis_collection.branch_names[0]]

    if query == 8:
        xlabels = ["mT"]

    for hist, name, xlabel in zip(hists, names, xlabels):
        hist.plot()
        plt.xlabel(xlabel)
        plt.ylabel("Events")
        plt.tight_layout()
        plt.savefig(f"benchmark/data/{name}.pdf")
        plt.close()


if __name__ == "__main__":
    setup_logger()

    root_file = "benchmark/data/Run2012B_SingleMu.root"

    dataloader_config = {
        "step_size": 2**19,
        "key": "Events",
        "num_workers": 1,
    }

    dump_branches(root_file, "Events")

    run_benchmark(root_file, dataloader_config, query=8)
