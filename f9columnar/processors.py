from __future__ import annotations

import copy
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property, reduce
from typing import Any

import awkward as ak
import networkx as nx
import numpy as np

from f9columnar.utils.helpers import handle_plot_exception


class ProcessorsGraph:
    def __init__(
        self,
        prune_results: bool = True,
        global_attributes: dict[str, Any] | None = None,
        identifier: str | dict[str, str] = "",
    ) -> None:
        """Directed Acyclic Graph (DAG) composer for data processing pipelines.

        ProcessorsGraph orchestrates the execution of processor nodes in a dependency-aware
        manner. Each processor receives the results of its predecessors as inputs, enabling
        complex data transformation pipelines with automatic dependency resolution and
        optional memory management through result pruning.

        The graph ensures processors execute in topologically sorted order, guaranteeing
        that all dependencies are satisfied before a processor runs. This enables both
        linear chains and complex branching/merging patterns in data processing workflows.

        Parameters
        ----------
        prune_results : bool, optional
            If True, automatically removes processor results from memory once all dependent
            nodes have been executed, by default True. This reduces memory footprint for large
            pipelines at the cost of not being able to access pruned results later.
        global_attributes : dict[str, Any], optional
            Dictionary of attributes to inject into all processors during execution, by default None.
            Useful for passing shared configuration or state across the entire pipeline.
        identifier : str or dict[str, str], optional
            Suffix to append to processor names, by default "". Can be:
              - str: Same suffix applied to all processor names
              - dict: Processor-specific suffixes mapping processor names to their identifiers
            Enables running multiple instances of the same processor graph with unique names.

        Attributes
        ----------
        processors : dict[str, Processor]
            Registry of all processor instances in the graph, keyed by processor name.
        processors_edges : list[tuple[str, str]]
            List of directed edges connecting processors, where each tuple is (parent, child).
        graph : networkx.DiGraph
            Underlying NetworkX directed graph structure storing nodes and edges.
        topo_sorted : list[str]
            Topologically sorted list of processor names defining execution order.

        Methods
        -------
        add(*processors)
            Register processor nodes in the graph.
        connect(processor_edges=None)
            Define dependencies between processors via edges.
        chain()
            Connect all processors in linear sequence based on addition order.
        extend(other_graph, extend_node)
            Append another graph after a specified node.
        insert(other_graph, insert_node)
            Inject another graph between a node and its successors.
        split_graph_at_node(split_node)
            Partition the graph into predecessor and successor subgraphs at a node.
        fit(arrays, reports, event_iterator_worker, **kwargs)
            Execute all processors in topological order and return results.
        style_graph(fillcolor)
            Apply visual styling to graph nodes for visualization.
        draw(file_path, fontsize=10, jupyter=False, **kwargs)
            Render and save graph visualization to file.

        """
        self.prune_results = prune_results
        self.global_attributes = global_attributes
        self.identifier = identifier

        self.processors: dict[str, Processor] = {}
        self.processors_edges: list[tuple[str, str]] = []
        self.graph = nx.DiGraph()
        self.topo_sorted: list[str] = []

        self._node_predecessors: dict[str, list[str]] = {}
        self._node_successors: dict[str, list[str]] = {}
        self._dependencies: dict[str, set[str]] = {}

    def __getitem__(self, name: str) -> Processor:
        return self.processors[name]

    @property
    def last_node(self) -> str | list[str]:
        nodes = [node for node in self.graph.nodes() if self.graph.out_degree(node) == 0]
        if len(nodes) == 1:
            return nodes[0]
        else:
            return nodes

    def add(self, *processors: Processor) -> ProcessorsGraph:
        for processor in processors:
            if processor.name not in self.processors:
                if type(self.identifier) is dict:
                    identifier = self.identifier.get(processor.name, "")
                else:
                    identifier = self.identifier  # type: ignore[assignment]

                name = f"{processor.name}{identifier}"
                self.processors[name] = processor
                processor.name = name
            else:
                raise ValueError(f"Node {processor.name} already exists. Node names must be unique!")

            if self.global_attributes is not None and processor.name in self.global_attributes:
                raise RuntimeError(f"Node {processor.name} already exists in global!")

        return self

    def change_identifier(self, new_identifier: str | dict[str, str]) -> ProcessorsGraph:
        new_graph = ProcessorsGraph(
            prune_results=self.prune_results,
            global_attributes=self.global_attributes,
            identifier=new_identifier,
        )

        new_graph.add(*self.processors.values())
        new_graph.connect(self.processors_edges)

        return new_graph

    def __add__(self, other: Any) -> ProcessorsGraph:
        if type(other) is list:
            return self.add(*other)
        else:
            return self.add(other)

    def connect(self, processor_edges: list[tuple[str, str]] | None = None):
        if self.identifier != "" and processor_edges is not None:
            for i, edge in enumerate(processor_edges):
                if type(self.identifier) is dict:
                    parent_id = self.identifier.get(edge[0], "")
                    child_id = self.identifier.get(edge[1], "")
                    processor_edges[i] = (f"{edge[0]}{parent_id}", f"{edge[1]}{child_id}")
                else:
                    processor_edges[i] = (f"{edge[0]}{self.identifier}", f"{edge[1]}{self.identifier}")

        if processor_edges is None:
            if self.processors_edges is None:
                raise ValueError("No edges to connect processors!")

            processor_edges = self.processors_edges
        else:
            if len(self.processors_edges) != 0:
                self.processors_edges += processor_edges
            else:
                self.processors_edges = processor_edges

        for edge in processor_edges:
            parent, child = edge[0], edge[1]

            if parent not in self.graph:
                self.graph.add_node(parent)

            if child not in self.graph:
                self.graph.add_node(child)

            self.graph.add_edge(parent, child)

        if not nx.is_directed_acyclic_graph(self.graph):
            raise ValueError("Graph is not a DAG!")

        self.topo_sorted = list(nx.topological_sort(self.graph))

        logging.debug(f"Topological sort: {self.topo_sorted}")

        self._node_predecessors = {name: list(self.graph.predecessors(name)) for name in self.topo_sorted}
        self._node_successors = {name: list(self.graph.successors(name)) for name in self.topo_sorted}
        self._dependencies = {name: set(self._node_successors[name]) for name in self.topo_sorted}

        return self

    def chain(self) -> ProcessorsGraph:
        processor_names = [name for name in self.processors.keys()]

        chain = []
        for i in range(1, len(processor_names)):
            chain.append((processor_names[i - 1], processor_names[i]))

        self.processors_edges += chain
        self.connect()

        return self

    def _validate_nodes(self, other_graph: ProcessorsGraph) -> bool:
        self_names = [name for name in self.processors.keys()]
        other_names = [name for name in other_graph.processors.keys()]

        for self_name in self_names:
            if self_name in other_names:
                raise ValueError(f"Found duplicate node {self_name} graphs. Node names must be unique!")

        return True

    def _extend_edges(self, other_graph: ProcessorsGraph, extend_node: str) -> list[tuple[str, str]]:
        self._validate_nodes(other_graph)

        self_edges, other_edges = self.processors_edges, other_graph.processors_edges

        extend_idx = []
        for i, edge in enumerate(self_edges):
            if edge[1] == extend_node:
                extend_idx.append(i)

        if len(extend_idx) != 1:
            raise ValueError(f"Found {len(extend_idx)} extendable nodes in graph. Must be exactly 1!")

        _extend_idx = extend_idx[0]

        new_edges = copy.deepcopy(self_edges)
        new_edges.insert(_extend_idx + 1, (self_edges[_extend_idx][1], other_edges[0][0]))
        new_edges[_extend_idx + 2 : _extend_idx + 2] = other_edges

        return new_edges

    def extend(self, other_graph, extend_node) -> ProcessorsGraph:
        new_edges = self._extend_edges(other_graph, extend_node)
        new_graph = self.__class__()

        new_graph.add(*self.processors.values(), *other_graph.processors.values())
        new_graph.connect(new_edges)

        return new_graph

    def _insert_edges(self, other_graph: ProcessorsGraph, insert_node: str) -> list[tuple[str, str]]:
        self._validate_nodes(other_graph)

        self_edges, other_edges = self.processors_edges, other_graph.processors_edges

        last_node = self.last_node

        if type(last_node) is str:
            last_node = [last_node]
        elif type(last_node) is list:
            last_node = last_node
        else:
            raise TypeError(f"Unsupported type {type(last_node)} for last_node.")

        if insert_node in last_node:
            raise ValueError(f"Cannot insert at node {insert_node}!")

        insert_idx = []
        for i, edge in enumerate(self_edges):
            if edge[0] == insert_node:
                insert_idx.append(i)

        if len(insert_idx) != 1:
            raise ValueError(f"Found {len(insert_idx)} insertable nodes in graph. Must be exactly 1!")

        _insert_idx = insert_idx[0]

        new_edges = copy.deepcopy(self_edges)

        left_edges, right_edges = self_edges[:_insert_idx], self_edges[_insert_idx + 1 :]

        new_node_in = (new_edges[_insert_idx][0], other_edges[0][0])
        new_node_out = (other_edges[-1][1], new_edges[_insert_idx][1])

        to_insert = [new_node_in] + other_edges + [new_node_out]

        new_edges = left_edges + to_insert + right_edges

        return new_edges

    def insert(self, other_graph: ProcessorsGraph, insert_node: str) -> ProcessorsGraph:
        new_edges = self._insert_edges(other_graph, insert_node)
        new_graph = self.__class__()

        new_graph.add(*self.processors.values(), *other_graph.processors.values())
        new_graph.connect(new_edges)

        return new_graph

    def split_graph_at_node(
        self,
        split_node: str,
        first_id: str = "",
        second_id: str = "",
        add_split_node_to_first: bool = False,
        add_split_node_to_second: bool = True,
    ) -> tuple[ProcessorsGraph, ProcessorsGraph]:
        if split_node not in self.graph.nodes:
            raise ValueError(f"Node {split_node} not found in graph!")

        first_graph = ProcessorsGraph(
            prune_results=self.prune_results,
            global_attributes=self.global_attributes,
            identifier=first_id,
        )
        second_graph = ProcessorsGraph(
            prune_results=self.prune_results,
            global_attributes=self.global_attributes,
            identifier=second_id,
        )

        first_nodes, second_nodes = set(), set()

        for node in nx.algorithms.dag.ancestors(self.graph, split_node):
            first_nodes.add(node)

        if add_split_node_to_first:
            first_nodes.add(split_node)

        for node in nx.algorithms.dag.descendants(self.graph, split_node):
            second_nodes.add(node)

        if add_split_node_to_second:
            second_nodes.add(split_node)

        for node in first_nodes:
            first_graph.add(self.processors[node])

        for node in second_nodes:
            second_graph.add(self.processors[node])

        first_edges, second_edges = [], []

        for edge in self.graph.edges:
            if edge[0] in first_nodes and edge[1] in first_nodes:
                first_edges.append(edge)
            if edge[0] in second_nodes and edge[1] in second_nodes:
                second_edges.append(edge)

        first_graph.connect(first_edges)
        second_graph.connect(second_edges)

        return first_graph, second_graph

    def _allow_copy_inputs(self, node: str, previous_nodes: set[str]) -> bool:
        for pred in self._node_predecessors[node]:
            for sibling in self._node_successors[pred]:
                if sibling != node and sibling not in previous_nodes:
                    return True
        return False

    def fit(self, *args: Any, **kwargs: Any) -> dict[str, Processor]:
        previous_nodes: set[str] = set()

        for i, node in enumerate(self.topo_sorted):
            processor = self.processors[node]

            processor.previous_processors = {name: self.processors[name] for name in previous_nodes}
            previous_nodes.add(processor.name)

            logging.debug(f"Running node {node} at step {i}.")

            if self.global_attributes is not None:
                global_keys = set(self.global_attributes.keys())
                processor_keys = set(processor.__dict__.keys())

                global_processor_keys = global_keys.intersection(processor_keys)

                for key in global_processor_keys:
                    setattr(processor, key, self.global_attributes[key])
            else:
                global_processor_keys = set()

            if i == 0:
                processor._run(*args, copy_inputs=False, **kwargs)
            else:
                inputs = [self.processors[name]._results for name in self._node_predecessors[node]]
                input_args: list[Any] = list(filter(None, inputs))

                copy_inputs = self._allow_copy_inputs(node, previous_nodes)

                if len(input_args) == 0:
                    processor._run(*inputs, copy_inputs=copy_inputs)
                else:
                    input_kwargs = reduce(lambda a, b: {**a, **b}, input_args)
                    processor._run(copy_inputs=copy_inputs, **input_kwargs)

                if self.prune_results:
                    for prune_node, prune_node_dependencies in self._dependencies.items():
                        if len(prune_node_dependencies) == 0 or self.processors[prune_node]._results is None:
                            continue
                        if prune_node_dependencies.issubset(previous_nodes):
                            self.processors[prune_node]._results = None
                            logging.debug(f"Pruning node {prune_node} from node {node} at step {i}.")

            for key in global_processor_keys:
                setattr(processor, key, None)

        return self.processors

    def style_graph(self, fillcolor: str, identifier: str | None = None) -> ProcessorsGraph:
        for node in self.graph.nodes:
            if identifier is None or node.endswith(identifier):
                self.graph.nodes[node]["fillcolor"] = fillcolor
                self.graph.nodes[node]["style"] = "filled"

        return self

    @handle_plot_exception
    def draw(self, file_path: str, fontsize: float = 10.0, jupyter: bool = False, **kwargs: Any) -> str:
        A = nx.nx_agraph.to_agraph(self.graph)
        A.graph_attr.update(fontsize=fontsize, **kwargs)
        A.layout(prog="dot")

        if jupyter:
            from IPython.display import SVG, display  # type: ignore[reportMissingImports]

            A.draw(file_path, format="svg")
            display(SVG(file_path))
        else:
            A.draw(file_path)

        logging.info(f"Saved graph to {file_path}")

        return A.to_string()

    def __str__(self) -> str:
        str_output = "Processors Graph:\n"

        for edge in self.graph.edges():
            str_output += f"{edge[0]} -> {edge[1]}\n"

        return str_output[:-1]

    def __repr__(self) -> str:
        return self.__str__()


@dataclass
class BranchInfo:
    name: str
    alias: str
    is_varied: bool
    variation: str | None = None


class BranchCollection:
    def __init__(self) -> None:
        self._branches: dict[str, BranchInfo] = {}
        self._alias_to_branch: dict[str, str] = {}

    def _invalidate_cache(self) -> None:
        for attr in ["branches", "aliases", "varied_branches", "varied_aliases"]:
            if attr in self.__dict__:
                self.__dict__.pop(attr)

    def add(
        self,
        branch: str | tuple[str, str],
        processor: Processor | None = None,
        is_varied: bool = False,
        overwrite: bool = False,
    ) -> BranchCollection:
        if type(branch) is str:
            branch_name, alias = branch, branch
        elif type(branch) is tuple:
            branch_name, alias = branch
        else:
            raise TypeError(f"Unsupported type {type(branch)} for branch!")

        if is_varied:
            if not branch_name.endswith("_NOSYS"):
                branch_name += "_NOSYS"
        else:
            if branch_name.endswith("_NOSYS"):
                raise ValueError(f"Nominal branch {branch_name} cannot end with _NOSYS!")

        if branch_name in self._branches and not overwrite:
            raise ValueError(f"Branch {branch_name} already exists in branches collection!")

        if alias in self._alias_to_branch and not overwrite:
            raise ValueError(f"Alias {alias} already exists in branches collection!")

        self._branches[branch_name] = BranchInfo(name=branch_name, alias=alias, is_varied=is_varied)
        self._alias_to_branch[alias] = branch_name

        if processor is not None:
            setattr(processor, alias, branch_name)

        self._invalidate_cache()

        return self

    def remove(self, branch: str, processor: Processor | None = None) -> BranchCollection:
        if branch in self._branches:
            alias = self._branches[branch].alias
            del self._branches[branch]
            del self._alias_to_branch[alias]

            if processor is not None and hasattr(processor, alias):
                delattr(processor, alias)
        elif branch in self._alias_to_branch:
            branch_name = self._alias_to_branch[branch]
            del self._branches[branch_name]
            del self._alias_to_branch[branch]

            if processor is not None and hasattr(processor, branch):
                delattr(processor, branch)
        else:
            raise ValueError(f"Branch {branch} not found in branches collection!")

        self._invalidate_cache()

        return self

    def get(self, branch: str) -> BranchInfo:
        if branch in self._branches:
            return self._branches[branch]
        elif branch in self._alias_to_branch:
            branch_name = self._alias_to_branch[branch]
            return self._branches[branch_name]
        else:
            raise ValueError(f"Branch {branch} not found in branches collection!")

    def set_variation(self, branch: str, variation: str, processor: Processor | None = None) -> BranchCollection:
        branch_info = self.get(branch)

        branch_info.variation = variation

        if processor is not None:
            varied_branch_name = branch_info.name.replace("_NOSYS", f"_{variation}")
            setattr(processor, branch_info.alias, varied_branch_name)

        return self

    @cached_property
    def branches(self) -> list[str]:
        return [br_info.name for br_info in self._branches.values() if not br_info.is_varied]

    @cached_property
    def aliases(self) -> list[str]:
        return [br_info.alias for br_info in self._branches.values() if not br_info.is_varied]

    @cached_property
    def varied_branches(self) -> list[str]:
        return [br_info.name for br_info in self._branches.values() if br_info.is_varied]

    @cached_property
    def varied_aliases(self) -> list[str]:
        return [br_info.alias for br_info in self._branches.values() if br_info.is_varied]


class Processor(ABC):
    def __init__(self, name: str, disable_variations: bool = False) -> None:
        """Abstract base class for processing nodes in a ProcessorsGraph pipeline.

        Processor defines the interface and common functionality for all data processing
        nodes that can be composed into a directed acyclic graph (DAG). Each processor
        receives inputs from its predecessors, transforms the data via its `run` method,
        and passes results to successor nodes.

        All custom processors must inherit from this class and implement the abstract `run` method.

        Parameters
        ----------
        name : str
            Unique identifier for this processor instance. Must be unique within a
            ProcessorsGraph. The name is used for dependency resolution and result
            tracking throughout the pipeline.
        disable_variations : bool
            If True, this processor will not participate in systematic variation
            propagation, by default False. Useful for processors that should only run
            on nominal data or whose operations are variation-agnostic (e.g., metadata extraction).

        Attributes
        ----------
        worker_id : int or None
            Worker process identifier assigned by the data loader in multiprocessing contexts.
        previous_processors : dict[str, Processor]
            Dictionary mapping names to processor instances that are direct predecessors
            in the DAG. Populated automatically by ProcessorsGraph during execution.
            Enables accessing upstream results and metadata.
        delta_time : float
            Execution time in seconds measured for the last `run` invocation. Updated
            automatically by the `_run` wrapper method.
        branch_collection : BranchCollection
            Manager for data branches that this processor operates on or produces.
            Supports both nominal branches and systematic variations with
            _NOSYS suffix conventions.
        current_variation : str or None
            Name of the systematic variation currently being applied. None when processing
            nominal data.

        Methods
        -------
        run(*args, **kwargs)
            Abstract method defining the processor's transformation logic. Must be
            implemented by subclasses. Should return a dictionary mapping argument
            names to output values for downstream processors.
        post_init()
            Optional initialization hook called after the processor's constructor.
            Useful for setting up derived attributes or complex state.
        attach_branch(branch, is_varied=False, overwrite=False)
            Register a data branch that this processor handles. Branches can be
            nominal or systematic variations.
        attach_branches(branches, is_varied=False)
            Convenience method to register multiple branches at once.
        set_current_variation(variation)
            Set the active systematic variation name for this processor.
        vary_branch(branch, variation)
            Apply a specific variation to a registered branch, transforming its
            name from the _NOSYS format to the variation-specific form.
        remove_branch(branch)
            Unregister a branch from this processor's collection.
        is_branch_varied(branch)
            Check whether a branch is registered as a systematic variation.
        set_event_count(start_n=None, end_n=None)
            Record the number of events before and after this processor's execution.
        save(*args, **kwargs)
            Optional hook for persisting processor results. Called after the full
            graph execution completes. Override to implement custom save logic.

        Properties
        ----------
        branches : list[str]
            Names of all nominal (non-varied) branches managed by this processor.
        aliases : list[str]
            Aliases of all nominal branches for convenient attribute access.
        varied_branches : list[str]
            Names of all systematic variation branches (ending in _NOSYS or specific
            variation suffixes).
        varied_aliases : list[str]
            Aliases of all systematic variation branches.
        has_event_count : bool
            True if both start_n and end_n have been set for this processor.
        start_n : int
            Starting number of events for this processor.
        end_n : int
            Ending number of events for this processor.
        reports : dict[str, Any] or None
            Metadata reports from upstream "input" processor.
        is_data : bool
            True if processing data (as opposed to MC). Retrieved from upstream "input" processor.
        sample_info : dict[str, Any] or None
            Sample metadata from upstream "sampleInfo" processor.
        variation_map : Any or None
            Mapping of systematic variations from upstream "variations" processor.
        nominal_only : bool
            True if only nominal (non-varied) processing should occur. Retrieved
            from upstream "variations" processor, defaults to True if unavailable.

        Notes
        -----
        - The `run` method receives outputs from predecessor nodes as keyword arguments
        - Input arguments are automatically deep-copied if necessary to prevent side effects
        - Processors are executed sequentially in topological order by ProcessorsGraph
        - The _results attribute is managed internally and may be pruned to save memory
        - Branch names ending in _NOSYS are templates for systematic variations

        """
        self.name = name
        self.disable_variations = disable_variations

        self.worker_id: int | None = None
        self.previous_processors: dict[str, Processor] = {}
        self.delta_time: float = 0.0

        self._start_n: int | None = None
        self._end_n: int | None = None

        self._results: dict[str, Any] | None = None

        self.branch_collection = BranchCollection()
        self.current_variation: str | None = None

    def _run(self, *args: Any, copy_inputs: bool = True, **kwargs: Any) -> Processor:
        start_time = time.time()

        if copy_inputs:
            args, kwargs = copy.deepcopy(args), copy.deepcopy(kwargs)

        self._results = self.run(*args, **kwargs)
        self.delta_time = time.time() - start_time

        return self

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Needs to be implemented by every processor object. Must return a dictionary with keys for argument names!"""
        pass

    def post_init(self) -> None:
        pass

    def attach_branch(self, branch: tuple[str, str] | str, is_varied: bool = False, overwrite: bool = False) -> None:
        self.branch_collection.add(branch, processor=self, is_varied=is_varied, overwrite=overwrite)

    def attach_branches(self, branches: list[tuple[str, str] | str], is_varied: bool = False) -> None:
        for branch in branches:
            self.attach_branch(branch, is_varied=is_varied)

    def set_current_variation(self, variation: str) -> None:
        self.current_variation = variation

    def vary_branch(self, branch: str, variation: str) -> None:
        self.branch_collection.set_variation(branch, variation, processor=self)

    def remove_branch(self, branch: str) -> None:
        self.branch_collection.remove(branch, processor=self)

    def is_branch_varied(self, branch: str) -> bool:
        branch_info = self.branch_collection.get(branch)
        return branch_info.is_varied

    def set_event_count(self, start_n: int | None = None, end_n: int | None = None) -> None:
        if start_n is not None and end_n is not None:
            self._start_n, self._end_n = start_n, end_n
        elif start_n is not None:
            self._start_n = start_n
        elif end_n is not None:
            self._end_n = end_n
        else:
            raise RuntimeError("Either start_n or end_n must be set!")

    def finalize(self) -> None:
        """Finalize the processor, executed after fitting the ProcessorsGraph."""
        pass

    def save(self, *args: Any, **kwargs: Any) -> None:
        """Save results of the processor, executed after fitting the ProcessorsGraph."""
        pass

    @property
    def branches(self) -> list[str]:
        return self.branch_collection.branches

    @property
    def aliases(self) -> list[str]:
        return self.branch_collection.aliases

    @property
    def varied_branches(self) -> list[str]:
        return self.branch_collection.varied_branches

    @property
    def varied_aliases(self) -> list[str]:
        return self.branch_collection.varied_aliases

    @property
    def has_event_count(self) -> bool:
        return self._start_n is not None and self._end_n is not None

    @property
    def start_n(self) -> int:
        if self._start_n is not None:
            return self._start_n
        else:
            raise RuntimeError("start_n is not set!")

    @property
    def end_n(self) -> int:
        if self._end_n is not None:
            return self._end_n
        else:
            raise RuntimeError("end_n is not set!")

    @property
    def reports(self) -> dict[str, Any] | None:
        prev_proc = self.previous_processors

        if "input" in prev_proc:
            return prev_proc["input"]._reports  # type: ignore[attr-defined]
        else:
            return None

    @property
    def is_data(self) -> bool:
        prev_proc = self.previous_processors

        if "input" in prev_proc:
            return prev_proc["input"]._is_data  # type: ignore[attr-defined]
        else:
            return False

    @property
    def sample_info(self) -> dict[str, Any] | None:
        prev_proc = self.previous_processors

        if "sampleInfo" in prev_proc:
            return prev_proc["sampleInfo"]._sample_info  # type: ignore[attr-defined]
        else:
            return None

    @property
    def variation_map(self) -> Any | None:
        prev_proc = self.previous_processors

        if "variations" in prev_proc:
            return prev_proc["variations"]._variation_map  # type: ignore[attr-defined]
        else:
            return None

    @property
    def nominal_only(self) -> bool:
        prev_proc = self.previous_processors

        if "variations" in prev_proc:
            return prev_proc["variations"]._nominal_only  # type: ignore[attr-defined]
        else:
            return True


class CheckpointProcessor(Processor):
    def __init__(self, name: str, save_arrays: bool = False) -> None:
        """Checkpoint processor that acts as input/output node for the ProcessorsGraph. Also used to save arrays at nodes.

        Parameters
        ----------
        name : str
            Name of the processor.
        save_arrays : bool
            Flag to save arrays at this node.

        Other parameters
        ----------------
        reports : dict
            Reports returned by the iterator.
        n_events : int
            Number of events in the arrays.
        arrays : ak.Array or np.ndarray
            Arrays at this node.

        """
        super().__init__(name, disable_variations=True)
        self.save_arrays = save_arrays

        self.arrays: ak.Array | np.ndarray | None = None
        self._reports: dict[str, Any] | None = None
        self._is_data: bool = False
        self.n_events: int | None = None

    def run(
        self, arrays: ak.Array | np.ndarray, reports: dict[str, Any] | None = None
    ) -> dict[str, ak.Array | np.ndarray]:
        self._reports = reports

        if self._reports is not None:
            self._is_data = self._reports.get("is_data", False)

        self.n_events = len(arrays)

        if self.save_arrays:
            self.arrays = arrays

        return {"arrays": arrays}

    @property
    def reports(self) -> dict[str, Any] | None:
        return self._reports

    @property
    def is_data(self) -> bool:
        return self._is_data


class PostprocessorsGraph(ProcessorsGraph):
    def __init__(self) -> None:
        """Postprocessors graph to process the results of the processors.

        Note
        ----
        Takes the fitted processors dictionary returned by the ProcessorsGraph and processes it. The key difference is
        that the PostprocessorsGraph does not copy its processors allowing for the accumulation of results in each
        postprocessor. This is useful for plotting and saving results. Note that this does not allow for
        multiprocessing.

        """
        super().__init__()

    def fit(self, input_processors: dict[str, Processor], *args: Any, **kwargs: Any) -> dict[str, Processor]:
        return super().fit(input_processors, *args, **kwargs)


class Postprocessor(Processor):
    def __init__(self, name: str, save_path: str | None = None) -> None:
        """Postprocessor base class. All postprocessors should inherit from this class.

        Parameters
        ----------
        name : str
            Name of the postprocessor.
        save_path : str, optional
            Path with file name to save the postprocessor results in the save method, by default None.
        """
        super().__init__(name, disable_variations=True)

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)

        self.save_path = save_path


class CheckpointPostprocessor(Postprocessor):
    def __init__(self, name: str, save_input_processors: bool = False) -> None:
        """Checkpoint postprocessor."""
        super().__init__(name)
        self.save_input_processors = save_input_processors

        self.input_processors: list[dict[str, Processor]] = []
        self._is_data: bool = False

    def run(self, processors: dict[str, Processor], is_data: bool = False) -> dict[str, dict[str, Processor]]:
        if self.save_input_processors:
            self.input_processors.append(processors)

        self._is_data = is_data

        return {"processors": processors}

    @property
    def is_data(self) -> bool:
        return self._is_data
