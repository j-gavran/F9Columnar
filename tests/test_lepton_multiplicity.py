import awkward as ak
import pytest
from f9columnar.analysis.leptons import LeptonMultiplicityProcessor
from f9columnar.arrays import ArraysProcessor, GroupArrays
from f9columnar.dataset_builder import RootPhysicsDataset
from f9columnar.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.processors_collection import ProcessorsCollection
from f9columnar.run import ColumnarEventLoop

from tests.conftest import FileDataset, test_data_dir


class SelectionSetup(Processor):
    def __init__(self) -> None:
        super().__init__(name="selectionSetup")
        self.attach_branch(("run_number", "run_number"))
        self.attach_branch(("el_pt", "el_pt"))
        self.attach_branch(("mu_pt", "mu_pt"))
        self.attach_branch(("tau_pt", "tau_pt"))

    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        arrays["el", "el_selected"] = arrays["el", "el_pt"] > 20000.0
        arrays["mu", "mu_selected"] = arrays["mu", "mu_pt"] > 20000.0
        arrays["tau", "tau_selected"] = arrays["tau", "tau_pt"] > 20000.0

        return {"arrays": arrays}


class EventCounter(Processor):
    def __init__(self) -> None:
        super().__init__(name="eventCounter")
        self.count = 0

    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        self.count += len(arrays)

        parts = ak.concatenate(
            [
                ak.ones_like(arrays["el", "el_selected"]),
                ak.ones_like(arrays["mu", "mu_selected"]),
            ],
            axis=1,
        )

        assert ak.all(ak.sum(parts, axis=1) == 2), "Event does not have exactly 2 selected leptons!"

        return {"arrays": arrays}

    def finalize(self) -> None:
        assert self.count > 0, "No events passed the lepton multiplicity selection"


def test_lepton_multiplicity_pipeline(simple_ntuples: FileDataset) -> None:
    analysis_collection = ProcessorsCollection("leptonMultiplicityAnalysis")

    analysis_collection += ArraysProcessor(groups=["el", "mu", "tau"])

    analysis_collection += SelectionSetup()

    lepton_processor = LeptonMultiplicityProcessor(n_el=1, n_mu=1, n_tau=0, n_total=2, sel_tau=False)
    analysis_collection += lepton_processor

    counter = EventCounter()
    analysis_collection += counter

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        *analysis_collection.as_list(),
        CheckpointProcessor("output"),
    )
    analysis_graph.chain()

    lepton_processor.el_selected = "el_selected"
    lepton_processor.mu_selected = "mu_selected"
    lepton_processor.tau_selected = "tau_selected"

    mc_datasets = [RootPhysicsDataset(name=simple_ntuples.name + "_mc", root_files=simple_ntuples.files, is_data=False)]

    dataloader_config = {
        "step_size": 2**12,
        "key": simple_ntuples.key,
        "num_workers": 1,
        "filter_name": analysis_collection.branch_name_filter,
    }

    for root_dataset in mc_datasets:
        root_dataset.setup_dataloader(**dataloader_config)
        root_dataset.init_dataloader(processors=analysis_graph)

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets,
        data_datasets=None,
        postprocessors_graph=None,
        fit_postprocessors=False,
        cut_flow=False,
        save_path=test_data_dir,
    )

    event_loop.run(data_only=False, mc_only=True)


def test_lepton_multiplicity_validation() -> None:
    # test: all unbounded with no total
    with pytest.raises(ValueError, match="At least one lepton multiplicity"):
        LeptonMultiplicityProcessor(
            n_el=(0, "inf"),
            n_mu=(0, "inf"),
            n_tau=(0, "inf"),
            n_total=None,
        )

    # test: minimum exceeds total
    with pytest.raises(ValueError, match="Minimum lepton counts.*exceed"):
        LeptonMultiplicityProcessor(
            n_el=2,
            n_mu=2,
            n_tau=0,
            n_total=3,  # 2 + 2 = 4 > 3
        )

    # test: invalid string for upper bound
    with pytest.raises(ValueError, match="Invalid upper bound string"):
        LeptonMultiplicityProcessor(
            n_el=(1, "infinity"),  # Should be "inf"
            n_mu=0,
            n_tau=0,
        )
