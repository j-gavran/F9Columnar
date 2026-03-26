import glob
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Generic, TypeVar

import awkward as ak
import pytest
import uproot
from f9columnar.utils.ak_events import AwkwardEventGenerator, FlatSpec, JaggedSpec


@dataclass
class FileDataset:
    name: str
    input_files_path: str
    key: str = "none"
    is_root: bool = True
    description: str | None = None

    total_events: int = 0

    def __post_init__(self) -> None:
        assert self.key != "none" or not self.is_root, "Key must be set for root files!"
        self.files = glob.glob(self.input_files_path)

        assert len(self.files) > 0, "No files found!"

        for file in self.files:
            assert os.path.isfile(file), f"File {file} does not exist!"

            if self.is_root:
                with uproot.open(file) as f:
                    tree = f[self.key]
                    num_entries = tree.num_entries

                    assert num_entries > 0, f"No entries found in file {file} with key {self.key}!"
                    self.total_events += num_entries

    def __repr__(self) -> str:
        return f"FileDataset(name={self.name})"


@dataclass
class ArrayDataset:
    name: str
    arrays: ak.Array
    description: str | None = None

    total_events: int = 0

    def __post_init__(self) -> None:
        self.total_events = len(self.arrays)
        assert self.total_events > 0, "Arrays contain no events!"

    def __repr__(self) -> str:
        return f"ArrayDataset(name={self.name}, n_events={len(self.arrays)})"


T = TypeVar("T", bound="FileDataset | ArrayDataset")


@dataclass
class DatasetCollection(Generic[T]):
    datasets: list[T]

    def __post_init__(self) -> None:
        self._dataset_map = {dataset.name: dataset for dataset in self.datasets}

    def __getitem__(self, dataset_name: str | int) -> T:
        if type(dataset_name) is int:
            return self.datasets[dataset_name]
        elif type(dataset_name) is str:
            return self._dataset_map[dataset_name]
        else:
            raise ValueError(f"Invalid dataset name type: {type(dataset_name)}")

    def __additem__(self, dataset: T) -> None:
        self.datasets.append(dataset)
        self._dataset_map[dataset.name] = dataset

    def __len__(self) -> int:
        return len(self.datasets)

    def __iter__(self) -> Iterator[T]:
        return iter(self.datasets)

    def __repr__(self) -> str:
        return f"DatasetCollection(datasets={self.datasets})"


class FileDatasetCollection(DatasetCollection[FileDataset]):
    def __repr__(self) -> str:
        return f"FileDatasetCollection(datasets={self.datasets})"


class ArrayDatasetCollection(DatasetCollection[ArrayDataset]):
    def __repr__(self) -> str:
        return f"ArrayDatasetCollection(datasets={self.datasets})"


def make_simple_ntuple_dataset(
    root_file_path: str,
    n_events: int = 100000,
    min_particles: int = 0,
    max_particles: int = 10,
    random_seed: int | None = None,
) -> ak.Array:
    gen = AwkwardEventGenerator(
        n_events=n_events,
        min_particles=min_particles,
        max_particles=max_particles,
        random_seed=random_seed,
    )

    flat_spec: FlatSpec = {
        "run_number": {
            "dist_type": "uniform",
            "params": {"low": 290000, "high": 324000, "as_int": True},
        },
        "generator_weight": {
            "dist_type": "normal",
            "params": {"mean": 1.0, "stddev": 0.1},
        },
    }

    jagged_spec: JaggedSpec = {
        "el": {
            "pt": {
                "dist_type": "pt",
                "params": {"pt_min": 20000.0, "pt_max": 300000.0, "n": 5.0},
            },
            "eta": {
                "dist_type": "eta",
                "params": {},
            },
            "phi": {
                "dist_type": "phi",
                "params": {},
            },
        },
        "mu": {
            "pt": {
                "dist_type": "pt",
                "params": {"pt_min": 20000.0, "pt_max": 500000.0, "n": 5.0},
            },
            "eta": {
                "dist_type": "eta",
                "params": {},
            },
            "phi": {
                "dist_type": "phi",
                "params": {},
            },
        },
        "tau": {
            "pt": {
                "dist_type": "pt",
                "params": {"pt_min": 20000.0, "pt_max": 400000.0, "n": 5.0},
            },
            "eta": {
                "dist_type": "eta",
                "params": {},
            },
            "phi": {
                "dist_type": "phi",
                "params": {},
            },
        },
        "jet": {
            "pt": {
                "dist_type": "pt",
                "params": {"pt_min": 20000.0, "pt_max": 2000000.0, "n": 6.0},
            },
            "eta": {
                "dist_type": "eta",
                "params": {},
            },
            "phi": {
                "dist_type": "phi",
                "params": {},
            },
        },
    }

    arrays_dct = gen.from_spec_to_dict(flat_spec=flat_spec, jagged_spec=jagged_spec)
    gen.to_root(arrays_dct, file_path=root_file_path, n_splits=10)

    arrays = gen.from_spec_to_array(flat_spec=flat_spec, jagged_spec=jagged_spec)
    return arrays


current_dir = os.path.dirname(os.path.abspath(__file__))
test_data_dir = os.path.join(current_dir, "data")


def _is_valid_root_file(file_path: str, key: str) -> bool:
    try:
        with uproot.open(file_path) as f:
            if key not in f:
                return False
            return f[key].num_entries > 0
    except Exception:
        return False


def _build_test_datasets() -> tuple[FileDatasetCollection, ArrayDatasetCollection]:
    os.makedirs(test_data_dir, exist_ok=True)

    root_file = os.path.join(test_data_dir, "simpleNTuple.root")
    file_glob = os.path.join(test_data_dir, "simpleNTuple_*.root")
    files = glob.glob(file_glob)

    if len(files) == 0 or any(not _is_valid_root_file(file_path, "physics") for file_path in files):
        for file_path in files:
            if os.path.isfile(file_path):
                os.remove(file_path)
        simple_ntuples_arrays = make_simple_ntuple_dataset(root_file, random_seed=0)
    else:
        simple_ntuples_arrays = make_simple_ntuple_dataset(root_file, random_seed=0)

    datasets = FileDatasetCollection(
        [
            FileDataset(
                "simpleNTuple",
                input_files_path=file_glob,
                key="physics",
                description="Simple ntuple like dataset with synthetic data for testing.",
            ),
        ]
    )

    array_datasets = ArrayDatasetCollection(
        [
            ArrayDataset(
                "simpleNTupleArrays",
                arrays=simple_ntuples_arrays,
                description="Arrays corresponding to the simple ntuple dataset.",
            ),
        ]
    )

    return datasets, array_datasets


@pytest.fixture(scope="session")
def prepared_test_datasets() -> tuple[FileDatasetCollection, ArrayDatasetCollection]:
    return _build_test_datasets()


@pytest.fixture
def simple_ntuples(prepared_test_datasets: tuple[FileDatasetCollection, ArrayDatasetCollection]) -> FileDataset:
    datasets, _ = prepared_test_datasets
    return datasets["simpleNTuple"]


@pytest.fixture
def simple_array_ntuples(prepared_test_datasets: tuple[FileDatasetCollection, ArrayDatasetCollection]) -> ArrayDataset:
    _, array_datasets = prepared_test_datasets
    return array_datasets["simpleNTupleArrays"]
