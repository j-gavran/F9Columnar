import matplotlib.pyplot as plt

from f9columnar.dataset_builder import ROOTPhysicsDataset
from f9columnar.histograms import HistogramMerger, HistogramProcessor
from f9columnar.object_collections import ObjectCollection
from f9columnar.processors import CheckpointPostprocessor, CheckpointProcessor, PostprocessorsGraph, ProcessorsGraph
from f9columnar.run import EventTensorLoop
from f9columnar.utils.helpers import dump_json, load_pickle, open_root_file
from f9columnar.utils.loggers import setup_logger


def dump_branches(root_file, key):
    f_data = open_root_file(root_file, to_arrays=False, key=key)
    branches = f_data.keys()

    dump_json({"branches": branches}, "benchmark/data/branches.json")

    return branches


class METpt(HistogramProcessor):
    def __init__(self):
        super().__init__(name="MET_pt", as_data=True)
        self.make_hist1d("met", 100, 0.0, 200.0)

    def run(self, arrays):
        pass_run, weight = self.init_run(arrays)

        if pass_run:
            return {"arrays": arrays}

        met = arrays["MET_pt"]
        self.fill_hist1d("met", met, weight, self.reports)

        return {"arrays": arrays}


def name_func(x):
    if x in ["MET_pt"]:
        return True
    else:
        return False


def main(root_file, dataloader_config):
    analysis_collection = ObjectCollection("analysisCollection", init=False)

    analysis_collection += METpt()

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
        "MET_pt",
        save_path="benchmark/data/met_pt.p",
        mc_hist_name=None,
        data_hist_name="MET_pt",
    )
    postprocessors_graph.chain()

    root_dataset = ROOTPhysicsDataset(name="Events", root_files=root_file, is_data=True)

    dataloader_config["filter_name"] = name_func

    root_dataset.setup_dataloader(**dataloader_config)
    root_dataset.init_dataloader(processors=analysis_graph)

    event_loop = EventTensorLoop(
        mc_datasets=None,
        data_datasets=[root_dataset],
        postprocessors_graph=postprocessors_graph,
        fit_postprocessors=True,
        cut_flow=False,
    )
    event_loop.run(data_only=True)

    hist_met = load_pickle("benchmark/data/met_pt.p")["data"]["met"]

    hist_met.plot()
    plt.xlabel("MET [GeV]")
    plt.ylabel("Events")
    plt.savefig("benchmark/data/met_pt.pdf")


if __name__ == "__main__":
    setup_logger()

    root_file = "benchmark/data/Run2012B_SingleMu.root"

    dataloader_config = {
        "step_size": 2**19,
        "key": "Events",
        "num_workers": -1,
    }

    dump_branches(root_file, "Events")

    main(root_file, dataloader_config)
