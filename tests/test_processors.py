import awkward as ak
import pytest
import torch
import torch.nn as nn

from f9columnar.dataset_builder import ROOTPhysicsDataset
from f9columnar.object_collections import ObjectCollection
from f9columnar.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.run import ColumnarEventLoop
from f9columnar.utils.loggers import setup_logger


class DummyProcessor(Processor):
    def __init__(self, name):
        super().__init__(name)

    def run(self, **value):
        value = sum(value.values()) + 1
        print(f"{self.name} - {value}")
        return {f"value_{self.name}": value}


def make_dummy_graph(identifier=""):
    g = ProcessorsGraph(identifier=identifier)

    Input = DummyProcessor(name="Input")
    Output = DummyProcessor(name="Output")

    A = DummyProcessor(name="A")
    B = DummyProcessor(name="B")
    C = DummyProcessor(name="C")
    D = DummyProcessor(name="D")
    E = DummyProcessor(name="E")
    F = DummyProcessor(name="F")
    G = DummyProcessor(name="G")

    g.add(Input, A, B, C, D, E, F, G, Output)
    g.connect(
        [
            ("Input", "A"),
            ("A", "B"),
            ("A", "C"),
            ("C", "E"),
            ("E", "D"),
            ("B", "D"),
            ("A", "D"),
            ("A", "F"),
            ("F", "G"),
            ("D", "Output"),
        ],
    )

    g.style_graph("#0000ff80")
    g.draw("tests/data/dummy_graph.pdf")

    return g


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


class TestDummyGraph:
    g = make_dummy_graph()
    nodes = g.fit(value_input=0)

    def test_fit_return(self):
        assert type(self.nodes) is dict, "nodes should be a dictionary"
        assert len(self.nodes) == 9, "nodes should have 9 elements"

    def test_last_nodes(self):
        end_nodes = self.g.last_node
        assert set(end_nodes) == set(["Output", "G"]), "last nodes should be Output and G"

    def test_prunning(self):
        node_names = [node for node in self.nodes.keys()]
        connecting_nodes = set(node_names) - set(self.g.last_node)

        for node in connecting_nodes:
            node_obj = self.nodes[node]
            assert node_obj._results is None, "node results should be None"

        for node in self.g.last_node:
            node_obj = self.nodes[node]
            assert node_obj._results is not None, "node results should not be None"

    def test_output_values(self):
        for node in self.g.last_node:
            node_obj = self.nodes[node]

            if node == "G":
                assert node_obj._results == {"value_G": 4}, "node results should be 4"
            elif node == "Output":
                assert node_obj._results == {"value_Output": 11}, "node results should 11"
            else:
                assert False, "node should be G or Output"

    def test_timing(self):
        node_names = [node for node in self.nodes.keys()]

        for node in node_names:
            node_obj = self.nodes[node]
            dt = node_obj.delta_time

            assert type(dt) is float, "delta_time should be a float"
            assert dt > 0.0, "delta_time should be greater than 0"

    def test_previous_processors(self):
        node_names = [node for node in self.nodes.keys()]

        for node in node_names:
            node_obj = self.nodes[node]
            previous_processors = node_obj.previous_processors

            assert type(previous_processors) is dict, "previous_processors should be a dictionary"

            if node == "Input":
                assert len(previous_processors) == 0, "Input should not have previous processors"
            else:
                assert len(previous_processors) > 0, "node should have previous processors"


class TestGraphExtend:
    g1 = make_dummy_graph(identifier="1")
    g2 = make_dummy_graph(identifier="2")

    def test_extend(self, extend_node="G1"):
        self.g3 = self.g1.extend(self.g2, extend_node=extend_node)

        self.g3.style_graph("#ff000080", identifier="1")
        self.g3.style_graph("#00ff0080", identifier="2")

        self.g3.draw("tests/data/dummy_graph_extended.pdf")

        self.nodes3 = self.g3.fit(value_input=0)

        assert len(self.nodes3) == 18, "nodes should have 18 elements"
        assert self.nodes3[extend_node]._results is None, "G1 results should be None"

    def test_last_node(self):
        self.test_extend(extend_node="G1")
        end_nodes = self.g3.last_node
        assert set(end_nodes) == set(["Output1", "Output2", "G2"]), "last nodes should be Output1, Output2 and G2"

    def test_output_values(self):
        self.test_extend(extend_node="G1")

        for node in self.g3.last_node:
            node_obj = self.nodes3[node]

            if node == "G2":
                assert node_obj._results == {"value_G2": 8}, "node results should be 8"
            elif node == "Output1":
                assert node_obj._results == {"value_Output1": 11}, "node results should 11"
            elif node == "Output2":
                assert node_obj._results == {"value_Output2": 23}, "node results should 23"
            else:
                assert False, "node should be G2, Output1 or Output2"


class TestGraphInsert:
    g1 = make_dummy_graph(identifier="1")
    g2 = make_dummy_graph(identifier="2")

    def test_insert(self, insert_node="C1"):
        with pytest.raises(AssertionError):
            self.g3 = self.g1.insert(self.g2, insert_node="Input1")

        with pytest.raises(AssertionError):
            self.g3 = self.g1.insert(self.g2, insert_node="Output2")

        with pytest.raises(AssertionError):
            self.g3 = self.g1.insert(self.g2, insert_node="G1")

        self.g3 = self.g1.insert(self.g2, insert_node=insert_node)

        self.g3.style_graph("#ff000080", identifier="1")
        self.g3.style_graph("#00ff0080", identifier="2")

        self.g3.draw("tests/data/dummy_graph_inserted.pdf")

        self.nodes3 = self.g3.fit(value_input=0)

    def test_last_node(self):
        self.test_insert(insert_node="C1")
        end_nodes = self.g3.last_node
        assert set(end_nodes) == set(["Output1", "G1", "G2"]), "last nodes should be Output1, G1 and G2"

    def test_output_values(self):
        self.test_insert(insert_node="C1")

        for node in self.g3.last_node:
            node_obj = self.nodes3[node]

            if node == "Output1":
                assert node_obj._results == {"value_Output1": 28}, "node results should be 28"
            elif node == "G1":
                assert node_obj._results == {"value_G1": 4}, "node results should 4"
            elif node == "G2":
                assert node_obj._results == {"value_G2": 7}, "node results should 7"
            else:
                assert False, "node should be Output1, G1 or G2"


@pytest.mark.parametrize("step_size", [2**15, 2**19])
@pytest.mark.parametrize("num_workers", [1, 12])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_model_inference(step_size, num_workers, device, adl_benchmark_dataset):
    setup_logger()

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU is not available.")
        return None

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

    data_dataset = ROOTPhysicsDataset(name="adl", root_files=adl_benchmark_dataset.files, is_data=True)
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
