"""Example 7: inference on the trained model with the inference server

This example loads the checkpoint of Example 6a and predicts `mll` for the val events. Run
examples 1, 3 and 6a first (the files, the processors, the checkpoint).

The `InferenceServer` runs the model in its own process. The DataLoader workers never touch
the model: a processor sends the input tensors through a queue and blocks until the result
comes back. Thus many workers share one model on one device (or on several GPUs), and the
workers stay free of CUDA state. The flow is:

1. Start the server before the workers: `InferenceServer(models={...}, device=...).start()`.
2. Put the server into `graph.global_attributes`. The graph injects it into every processor
   that declares the attribute, here `InferMll.inference_server`.
3. The processor calls `self.inference_server.infer(x, model_key=...)` in its `run` method.
4. Shut the server down after the event loop.

The chain repeats the processors of Example 3, so the events and the true `mll` match the
training of Example 6a. The `InferMll` processor builds the same leading-lepton features with
`MllRegressor.features`, sends them to the server, and writes the prediction into the arrays
as `mll_pred`. A histogram processor fills the true and the predicted `mll`, and the example
plots the two histograms at the end.

"""

import glob
import logging
import os

import awkward as ak
import matplotlib.pyplot as plt
import torch
from example3 import CutLeptons, LeadingInvMass, LeadingLeptons
from example6a import MllRegressor
from f9columnar.analysis.dataset_builder import ReaderPhysicsDataset
from f9columnar.analysis.histograms import HistogramProcessor, combine_saved_hists
from f9columnar.analysis.run import ColumnarEventLoop
from f9columnar.ml.inference_server import InferenceServer
from f9columnar.pipeline.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.pipeline.readers import RootChunkReader
from f9columnar.utils.loggers import setup_logger

# setup library default logger
setup_logger(min_level="info")

data_path = os.path.join(os.path.dirname(__file__), "data")
save_path = os.path.join(data_path, "example7")

num_workers = 4


class InferMll(Processor):
    """Predict `mll` for each event with the model on the inference server."""

    def __init__(self, name: str = "inferMll") -> None:
        super().__init__(name)
        # the graph fills this from `global_attributes`, the attribute must exist
        self.inference_server: InferenceServer | None = None

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if self.inference_server is None:
            raise RuntimeError("InferMll needs the `inference_server` global attribute.")

        # the `leading_*` fields hold exactly one lepton per event after `LeadingInvMass`
        leading: dict[str, torch.Tensor] = {}
        for field in ("el_pt", "el_eta", "el_phi", "mu_pt", "mu_eta", "mu_phi"):
            leading[f"leading_{field}"] = torch.from_numpy(ak.to_numpy(ak.flatten(arrays[f"leading_{field}"])))

        # the same features the model trained on in Example 6a
        features = MllRegressor.features(leading)

        # the worker blocks here, the server process runs the model
        prediction = self.inference_server.infer(features, model_key="mll_regressor")

        arrays["mll_pred"] = prediction[:, 0]
        return {"arrays": arrays}


class PredVsTrueHistogram(HistogramProcessor):
    """Fill the true and the predicted `mll` histograms."""

    def __init__(self, name: str = "predVsTrue") -> None:
        super().__init__(name)
        self.make_hist1d("mll_true", 50, 0.0, 300.0, overflow=True)
        self.make_hist1d("mll_pred", 50, 0.0, 300.0, overflow=True)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        self.fill_hist1d("mll_true", arrays["mll"], arrays["weight"])
        self.fill_hist1d("mll_pred", arrays["mll_pred"], arrays["weight"])
        return {"arrays": arrays}


if __name__ == "__main__":
    os.makedirs(save_path, exist_ok=True)

    # the trained model of Example 6a. The server needs a plain CPU module, `net` is the MLP
    checkpoint_path = os.path.join(data_path, "example6a_model.ckpt")
    model = MllRegressor.load_from_checkpoint(checkpoint_path, map_location="cpu")

    server = InferenceServer(
        models={"mll_regressor": model.net},
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        num_workers=num_workers,
        to_numpy=True,
        multiprocessing_context="forkserver",
    )
    server.start()

    # the chain of Example 3 gives the same events and the true `mll`, then the
    # inference and histogram processors of this example run on top
    analysis_graph = ProcessorsGraph(global_attributes={"inference_server": server})
    analysis_graph.add(
        CheckpointProcessor("input"),
        CutLeptons(name="cutLeptons", pt_cut=30.0),
        LeadingLeptons(name="leadingLeptons"),
        LeadingInvMass(name="leadingInvMass"),
        InferMll(),
        PredVsTrueHistogram(),
    )
    analysis_graph.chain()

    root_reader = RootChunkReader(
        key="physics",
        fields=["el_pt", "el_eta", "el_phi", "mu_pt", "mu_eta", "mu_phi", "weight"],
    )

    # the val file of Example 6a, the model never trained on these events
    dataset = ReaderPhysicsDataset(
        name="inference",
        files=[os.path.join(data_path, "simpleNTuple_part4.root")],
        is_data=False,
        reader=root_reader,
    )
    dataset.setup_dataloader(
        step_size=1024,
        step_size_split=True,
        num_workers=num_workers,
        multiprocessing_context="forkserver",
    )
    dataset.init_dataloader(processors=analysis_graph)

    event_loop = ColumnarEventLoop(mc_datasets=[dataset], cut_flow=False, save_path=save_path)
    event_loop.run(mc_only=True)

    server.shutdown()

    # each worker wrote its own histograms, merge and plot them
    merged = combine_saved_hists(files=glob.glob(os.path.join(save_path, "*.p")))

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, label in (("mll_true", "true"), ("mll_pred", "predicted")):
        h = merged["nominal"][name]
        ax.stairs(h.values(), h.axes[0].edges, label=label)

    ax.set_xlabel("mll [GeV]")
    ax.set_ylabel("weighted events")
    ax.legend()
    fig.tight_layout()

    plot_path = os.path.join(data_path, "example7_mll.pdf")
    fig.savefig(plot_path)

    logging.info(f"Done! The mll plot is in {plot_path}")
