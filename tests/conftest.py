import glob
import os
from collections.abc import Iterator
from dataclasses import dataclass

import pytest


@dataclass
class FileDataset:
    name: str
    files: list[str] | str
    key: str | None = None
    is_root: bool = True
    description: str | None = None

    def __post_init__(self) -> None:
        assert self.key is not None or not self.is_root, "Key must be set for root files!"
        self.files = glob.glob(self.files) if type(self.files) is str else self.files

        assert len(self.files) > 0, "No files found!"

        for file in self.files:
            assert os.path.isfile(file), f"File {file} does not exist!"

    def __repr__(self) -> str:
        return f"FileDataset(name={self.name})"


@dataclass
class FileDatasetCollection:
    datasets: list[FileDataset]

    def __post_init__(self) -> None:
        self._dataset_map = {dataset.name: dataset for dataset in self.datasets}

    def __getitem__(self, dataset_name: str | int) -> FileDataset:
        if type(dataset_name) is int:
            return self.datasets[dataset_name]
        elif type(dataset_name) is str:
            return self._dataset_map[dataset_name]
        else:
            raise ValueError(f"Invalid dataset name type: {type(dataset_name)}")

    def __additem__(self, dataset: FileDataset) -> None:
        self.datasets.append(dataset)
        self._dataset_map[dataset.name] = dataset

    def __len__(self) -> int:
        return len(self.datasets)

    def __iter__(self) -> Iterator[FileDataset]:
        return iter(self.datasets)

    def __repr__(self) -> str:
        return f"FileDatasetCollection(datasets={self.datasets})"


# move files from /ceph/grid/home/atlas/jang/test_data to tests/data/
datasets = FileDatasetCollection(
    [
        FileDataset(
            "seesawMC16aFakes",
            files="tests/data/seesaw_fakes/*.root",
            key="physics",
            description="Seesaw MC16a fakes sample with 2 data files and 3 Zee MC files.",
        ),
        FileDataset(
            "ADLBenchmark",
            files="tests/data/cms_opendata/Run2012B_SingleMu.root",
            key="Events",
            description="CMS opendata 2012 muons ADL benchmark single file dataset.",
        ),
    ]
)


@pytest.fixture
def seesaw_fakes_mc16a_dataset() -> FileDataset:
    return datasets["seesawMC16aFakes"]


@pytest.fixture
def adl_benchmark_dataset() -> FileDataset:
    return datasets["ADLBenchmark"]
