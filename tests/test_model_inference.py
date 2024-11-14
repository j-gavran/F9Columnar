import awkward as ak
import pytest
import torch
import torch.nn as nn

from f9columnar.dataset_builder import ROOTPhysicsDataset
from f9columnar.object_collections import ObjectCollection
from f9columnar.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.run import ColumnarEventLoop
from f9columnar.utils.loggers import setup_logger
from tests.test_data import DATASETS


class DummyModel(nn.Module):
    def __init__(self, h, n, input_dim):
        super().__init__()
        self.layers = nn.ModuleList()

        self.layers += [nn.Linear(input_dim, h), nn.ReLU()]

        for _ in range(n - 2):
            self.layers.append(nn.Linear(h, h))
            self.layers.append(nn.ReLU())

        self.layers += [nn.Linear(h, 1), nn.Sigmoid()]

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class DummyModelInference(Processor):
    branch_name = "Electron_pt"
    name = "dummyModelInference"

    def __init__(self):
        self.model = None
        self.model_id = None
        self.device = None

    @torch.no_grad()
    def run(self, arrays):
        if self.device == "cpu":
            assert self.model_id == id(self.model), "Model ID mismatch."

        arrays = arrays[ak.num(arrays[self.branch_name]) > 0]

        pt = arrays[self.branch_name]
        idx = ak.argsort(abs(pt), axis=1)
        leading_pt = ak.firsts(pt[idx])

        leading_pt = torch.tensor(ak.to_numpy(leading_pt))

        if self.device == "cuda":
            leading_pt = leading_pt.cuda()

        leading_pt = torch.unsqueeze(leading_pt, dim=1)

        model_out = self.model(leading_pt)
        model_out = torch.squeeze(model_out)

        if self.device == "cuda":
            model_out = model_out.cpu().numpy()
        else:
            model_out = model_out.numpy()

        arrays["model_out"] = model_out

        return {"arrays": arrays}


@pytest.mark.parametrize("step_size", [2**15, 2**19])
@pytest.mark.parametrize("num_workers", [1, 12])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_model_inference(step_size, num_workers, device):
    setup_logger()

    dummy_model = DummyModel(h=512, n=2, input_dim=1)

    if device == "cuda":
        dummy_model.cuda()
    else:
        dummy_model.cpu()

    dummy_model.eval()
    dummy_model.share_memory()

    analysis_collection = ObjectCollection("analysisCollection", init=False)

    analysis_collection += DummyModelInference()

    analysis_graph = ProcessorsGraph(
        global_attributes={
            "model": dummy_model,
            "model_id": id(dummy_model),
            "device": device,
        }
    )
    analysis_graph.add(
        CheckpointProcessor("input"),
        *analysis_collection.as_list(),
        CheckpointProcessor("output"),
    )
    analysis_graph.chain()

    analysis_graph.draw(file_path="tests/data/graph.pdf")

    dataset_files = DATASETS["adl_benchmark"]

    dataloader_config = {
        "step_size": step_size,
        "key": "Events",
        "num_workers": num_workers,
        "filter_name": analysis_collection.branch_name_filter,
    }

    # cannot re-initialize CUDA in forked subprocess
    # to use CUDA with multiprocessing, you must use the 'spawn' start method
    if device == "cuda":
        dataloader_config["dataloader_kwargs"] = {"multiprocessing_context": "spawn"}

    data_dataset = ROOTPhysicsDataset(name="adl", root_files=dataset_files, is_data=True)
    data_dataset.setup_dataloader(**dataloader_config)
    data_dataset.init_dataloader(processors=analysis_graph)

    event_loop = ColumnarEventLoop(
        mc_datasets=None,
        data_datasets=[data_dataset],
        postprocessors_graph=None,
        fit_postprocessors=False,
        cut_flow=False,
    )
    event_loop.run(data_only=True)
