import pytest
from f9columnar.processors import Processor, ProcessorsGraph

from tests.conftest import test_data_dir


class DummyProcessor(Processor):
    def __init__(self, name: str) -> None:
        super().__init__(name)

    def run(self, **value: int) -> dict[str, int]:
        value_sum = sum(value.values()) + 1
        return {f"value_{self.name}": value_sum}


def make_dummy_graph(identifier: str = "") -> ProcessorsGraph:
    g = ProcessorsGraph(identifier=identifier, prune_last_node=False)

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
    g.draw(f"{test_data_dir}/dummy_graph.pdf")

    return g


class TestDummyGraph:
    g = make_dummy_graph()
    nodes = g.fit(value_input=0).processors

    def test_fit_return(self) -> None:
        assert type(self.nodes) is dict, "nodes should be a dictionary"
        assert len(self.nodes) == 9, "nodes should have 9 elements"

    def test_last_nodes(self) -> None:
        end_nodes = self.g.last_node
        assert set(end_nodes) == set(["Output", "G"]), "last nodes should be Output and G"

    def test_prunning(self) -> None:
        node_names = [node for node in self.nodes.keys()]
        connecting_nodes = set(node_names) - set(self.g.last_node)

        for node in connecting_nodes:
            node_obj = self.nodes[node]
            assert node_obj._results is None, "node results should be None"

        for node in self.g.last_node:
            node_obj = self.nodes[node]
            assert node_obj._results is not None, "node results should not be None"

    def test_output_values(self) -> None:
        for node in self.g.last_node:
            node_obj = self.nodes[node]

            if node == "G":
                assert node_obj._results == {"value_G": 4}, "node results should be 4"
            elif node == "Output":
                assert node_obj._results == {"value_Output": 11}, "node results should 11"
            else:
                assert False, "node should be G or Output"

    def test_timing(self) -> None:
        node_names = [node for node in self.nodes.keys()]

        for node in node_names:
            node_obj = self.nodes[node]
            dt = node_obj.delta_time

            assert type(dt) is float, "delta_time should be a float"
            assert dt > 0.0, "delta_time should be greater than 0"

    def test_previous_processors(self) -> None:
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
    g3: ProcessorsGraph | None = None

    nodes3: dict[str, Processor] | None = None

    def test_extend(self, extend_node: str = "G1") -> None:
        self.g3 = self.g1.extend(self.g2, extend_node=extend_node)

        self.g3.style_graph("#ff000080", identifier="1")
        self.g3.style_graph("#00ff0080", identifier="2")

        self.g3.draw(f"{test_data_dir}/dummy_graph_extended.pdf")

        self.nodes3 = self.g3.fit(value_input=0).processors

        assert len(self.nodes3) == 18, "nodes should have 18 elements"
        assert self.nodes3[extend_node]._results is None, "G1 results should be None"

    def test_last_node(self) -> None:
        self.test_extend(extend_node="G1")
        assert self.g3 is not None

        end_nodes = self.g3.last_node
        assert set(end_nodes) == set(["Output1", "Output2", "G2"]), "last nodes should be Output1, Output2 and G2"

    def test_output_values(self) -> None:
        self.test_extend(extend_node="G1")

        assert self.g3 is not None
        assert self.nodes3 is not None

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
    g3: ProcessorsGraph | None = None

    nodes3: dict[str, Processor] | None = None

    def test_insert(self, insert_node: str = "C1") -> None:
        with pytest.raises(ValueError):
            self.g3 = self.g1.insert(self.g2, insert_node="Output2")

        with pytest.raises(ValueError):
            self.g3 = self.g1.insert(self.g2, insert_node="G1")

        self.g3 = self.g1.insert(self.g2, insert_node=insert_node)

        self.g3.style_graph("#ff000080", identifier="1")
        self.g3.style_graph("#00ff0080", identifier="2")

        self.g3.draw(f"{test_data_dir}/dummy_graph_inserted.pdf")

        self.nodes3 = self.g3.fit(value_input=0).processors

    def test_last_node(self) -> None:
        self.test_insert(insert_node="C1")
        assert self.g3 is not None

        end_nodes = self.g3.last_node
        assert set(end_nodes) == set(["Output1", "G1", "G2"]), "last nodes should be Output1, G1 and G2"

    def test_output_values(self) -> None:
        self.test_insert(insert_node="C1")

        assert self.g3 is not None
        assert self.nodes3 is not None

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
