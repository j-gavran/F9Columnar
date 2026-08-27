"""Example 3: data loading and processing with a processor graph

This example reads the dummy ROOT files from Example 1. It calculates the invariant mass of the leading
electron and the leading muon in each event. Then it fills a histogram with this mass.

A processor is a class with a `run` method. The method gets awkward arrays and returns a dictionary. The
keys of this dictionary are the argument names of the next processor. A processor graph connects the
processors. The graph sends the arrays through each processor in the correct order.

This example uses five processors:

- `CheckpointProcessor` gives the input arrays to the graph and counts the events.
- `CutLeptons` removes each electron and each muon with a low transverse momentum.
- `LeadingLeptons` copies the electron and the muon with the highest pT into new `leading_` fields.
- `LeadingInvMass` calculates the invariant mass and adds it to the arrays as the `mll` field.
- `LeadingInvMassHistogram` fills the histogram with the `mll` field.

The event loop reads the files in chunks and sends each chunk through the graph. Each worker gets its own
copy of the graph. Therefore each worker fills a different histogram. At the end the loop writes one
pickle file for each worker. The `combine_saved_hists` function reads these files and adds the histograms
together.

"""

import glob
import logging
import os

import awkward as ak
import numpy as np
from f9columnar.analysis.dataset_builder import ReaderPhysicsDataset
from f9columnar.analysis.histograms import HistogramProcessor, combine_saved_hists
from f9columnar.analysis.run import ColumnarEventLoop
from f9columnar.pipeline.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.pipeline.readers import RootChunkReader
from f9columnar.utils.loggers import setup_logger

# setup library default logger
setup_logger(min_level="info")

# get the list of root files in the data directory generated in Example 1
data_path = os.path.join(os.path.dirname(__file__), "data")
root_files = glob.glob(os.path.join(data_path, "*.root"))


class CutLeptons(Processor):
    def __init__(self, name: str, pt_cut: float) -> None:
        """Processor to cut leptons with pT below a threshold."""
        super().__init__(name)
        self.pt_cut = pt_cut * 1.0e3  # convert to MeV

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        # apply pt cut particle mask on electrons and muons
        mask_el, mask_mu = arrays["el_pt"] > self.pt_cut, arrays["mu_pt"] > self.pt_cut

        # mask arrays to keep only leptons passing the pt cut
        for field in ["el_pt", "el_eta", "el_phi"]:
            arrays[field] = arrays[field][mask_el]

        for field in ["mu_pt", "mu_eta", "mu_phi"]:
            arrays[field] = arrays[field][mask_mu]

        # return must be a dictionary with key name for the argument of the next processor
        return {"arrays": arrays}


class LeadingLeptons(Processor):
    """Processor to copy the leading electron and muon into new leading_ fields."""

    def __init__(self, name: str) -> None:
        super().__init__(name)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        # get leading electron (highest pt)
        el_pt_argmax = ak.argmax(arrays["el_pt"], axis=1, keepdims=True)
        for field in ["el_pt", "el_eta", "el_phi"]:
            # an event with no electron gives an empty list, not a None
            arrays[f"leading_{field}"] = ak.drop_none(arrays[field][el_pt_argmax])

        # get leading muon (highest pt)
        mu_pt_argmax = ak.argmax(arrays["mu_pt"], axis=1, keepdims=True)
        for field in ["mu_pt", "mu_eta", "mu_phi"]:
            arrays[f"leading_{field}"] = ak.drop_none(arrays[field][mu_pt_argmax])

        return {"arrays": arrays}


class LeadingInvMass(Processor):
    """Processor to calculate the invariant mass of the leading electron and muon and save it as a mll field."""

    # PDG lepton masses in GeV
    EL_MASS, MU_MASS = 0.51099895e-3, 105.6583755e-3

    def __init__(self, name: str) -> None:
        super().__init__(name)

    @staticmethod
    def _four_vector(pt: ak.Array, eta: ak.Array, phi: ak.Array, mass: float) -> tuple[ak.Array, ...]:
        # (E, px, py, pz) from (pt, eta, phi) and a known particle mass
        px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
        energy = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
        return energy, px, py, pz

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        # a mass needs both leptons, an event level mask keeps every field of the arrays aligned
        has_pair = (ak.num(arrays["leading_el_pt"]) > 0) & (ak.num(arrays["leading_mu_pt"]) > 0)
        arrays = arrays[has_pair]

        # each leading_ field holds one lepton, flatten gives one value for each event
        el_e, el_px, el_py, el_pz = self._four_vector(
            ak.flatten(arrays["leading_el_pt"]) / 1e3,  # GeV
            ak.flatten(arrays["leading_el_eta"]),
            ak.flatten(arrays["leading_el_phi"]),
            self.EL_MASS,
        )
        mu_e, mu_px, mu_py, mu_pz = self._four_vector(
            ak.flatten(arrays["leading_mu_pt"]) / 1e3,  # GeV
            ak.flatten(arrays["leading_mu_eta"]),
            ak.flatten(arrays["leading_mu_phi"]),
            self.MU_MASS,
        )

        # invariant mass of the two leading leptons, m^2 = (p_el + p_mu)^2
        energy = el_e + mu_e
        px, py, pz = el_px + mu_px, el_py + mu_py, el_pz + mu_pz

        mass_sq = energy**2 - (px**2 + py**2 + pz**2)

        # a new flat field, the next processors find the mass with this name
        arrays["mll"] = np.sqrt(np.maximum(mass_sq, 0.0))  # maximum guards against small negative values

        return {"arrays": arrays}


class LeadingInvMassHistogram(HistogramProcessor):
    """Processor to fill a histogram of the invariant mass calculated by LeadingInvMass."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        # num. bins, min, max; overflow keeps the pairs above the upper edge in the last bin
        self.make_hist1d("leading_emu_mass", 50, 0.0, 300.0, overflow=True)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        # fill invariant mass histogram with weights
        self.fill_hist1d("leading_emu_mass", arrays["mll"], arrays["weight"])

        return {"arrays": arrays}


if __name__ == "__main__":
    # define the processor graph
    analysis_graph = ProcessorsGraph()

    # build a linear chain of processors
    analysis_graph.add(
        CheckpointProcessor("input"),
        CutLeptons(name="cutLeptons", pt_cut=30.0),
        LeadingLeptons(name="leadingLeptons"),
        LeadingInvMass(name="leadingInvMass"),
        LeadingInvMassHistogram(name="leadingInvMassHistogram"),
    )

    # if the graph is a linear chain we can use chain() to connect the nodes
    # for more complex graphs use connect() method that defines edges explicitly
    analysis_graph.chain()

    # draw the graph with pygraphviz
    analysis_graph.draw(f"{data_path}/analysis_graph.pdf")

    # initialize the root reader (there are other readers for different file formats as well!)
    root_reader = RootChunkReader(
        key="physics",  # root file tree name
        filter_name=None,  # can also filter branch names with a function, e.g. lambda name: name.startswith("el_")
        # branch names to read from the tree
        fields=["el_pt", "el_eta", "el_phi", "mu_pt", "mu_eta", "mu_phi", "weight"],
    )

    # make a dataset from the root files and the reader, which will be used to create a dataloader
    dataset = ReaderPhysicsDataset(
        name="analysisDataset",
        files=root_files,
        is_data=False,
        reader=root_reader,
    )
    # setup the dataloader
    dataset.setup_dataloader(
        step_size=1024,
        num_workers=4,
        multiprocessing_context="forkserver",
    )
    # initialize the dataloader with the analysis graph
    dataset.init_dataloader(processors=analysis_graph)

    # define the event loop that will run the dataloader and the analysis graph
    event_loop = ColumnarEventLoop(
        mc_datasets=[dataset],
        cut_flow=False,
        save_path=data_path,
    )
    # run it!
    event_loop.run(mc_only=True)

    # the loop produced num_workers .p files with histograms
    # we need to merge them into one file for further analysis
    merged = combine_saved_hists(files=glob.glob(f"{data_path}/*.p"))
    h = merged["nominal"]["leading_emu_mass"]

    logging.info(f"Final histogram:\n{h}")
