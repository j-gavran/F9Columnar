from __future__ import annotations

import glob
import inspect
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from f9columnar.analysis.config import SamplesConfig, XsecConfig, apply_sample_config_selection
from f9columnar.analysis.rucio import RucioDB, make_rucio_url
from f9columnar.analysis.utils import get_luminosity, get_year_from_campaign
from f9columnar.ml.collate import CollateConfig
from f9columnar.pipeline.dataloader import (
    PartitionedConfig,
    get_chunk_dataloader,
    merge_pile_modalities,
    pile_varlen,
    resolve_pile_files,
)
from f9columnar.pipeline.processors import ProcessorsGraph
from f9columnar.pipeline.readers import ChunkReader, PileChunkReader, RootChunkReader, get_chunk_reader
from f9columnar.utils.helpers import dump_pickle, load_pickle, split_by_chunk


@dataclass
class DatasetLoaderConfig:
    """The loader options of one dataset, which its `setup_dataloader` sets.

    Parameters
    ----------
    step_size : int | None
        The number of entries in one read step. Only a pile dataset reads without it.
    num_workers : int
        The number of dataloader workers.
    step_size_split : bool
        Give each worker windows of `step_size` entries from all the files, in turn.
    file_entry_ranges : dict[str, tuple[int, int]] | None
        The entries to read of a file, as `file -> (start, stop)`.
    partitioned_config : PartitionedConfig | None
        Makes the loader read the partitions in parallel and put them in one batch.
    key : str | None
        The name of the TTree, for a dataset that reads ROOT files.
    filter_name : Callable[[str], bool] | None
        The filter for the branches, for a dataset that reads ROOT files.
    dataloader_kwargs : dict[str, Any]
        The arguments of the torch `DataLoader`, for example `prefetch_factor`.
    """

    step_size: int | None = None
    num_workers: int = 1
    step_size_split: bool = False
    file_entry_ranges: dict[str, tuple[int, int]] | None = None
    partitioned_config: PartitionedConfig | None = None
    key: str | None = None
    filter_name: Callable[[str], bool] | None = None
    dataloader_kwargs: dict[str, Any] = field(default_factory=dict)


class PhysicsDataset(ABC):
    """A set of files that the event loop reads through a processors graph."""

    LOADER_OWNED_KEYS: ClassVar[set[str]] = {
        "self",
        "dataset",
        "collate_fn",
        "worker_init_fn",
        "sampler",
        "batch_sampler",
    }
    TORCH_KEYS: ClassVar[set[str]] = set(inspect.signature(DataLoader.__init__).parameters) - LOADER_OWNED_KEYS

    def __init__(self, name: str, is_data: bool) -> None:
        """Base class for datasets that read physics data from files.

        Parameters
        ----------
        name : str
            Identifier for this dataset instance.
        is_data : bool
            Whether this dataset is real data or MC (used for bookkeeping).

        Methods
        -------
        setup_dataloader(config)
            Set up the dataloader options of this dataset.
        init_dataloader(processors=None)
            Initialize the dataloader with the configuration and optional processors.
        """
        self.name = name
        self.is_data = is_data

        self.file_desc_dct: dict[str, Any] | None = None
        self.dataloader: DataLoader | None
        self.num_entries: int
        self.plan: pd.DataFrame

        # `setup_dataloader` fills this in with the options that this dataset takes
        self.dataloader_config = DatasetLoaderConfig()

    @abstractmethod
    def _setup_file_desc_dct(self) -> dict[str, Any]:
        exclude_attrs = {"dataloader", "num_entries", "file_desc_dct", "plan"}

        return {k: v for k, v in self.__dict__.items() if k not in exclude_attrs}

    def _check_dataloader_kwargs(self, dataloader_kwargs: dict[str, Any]) -> dict[str, Any]:
        """The arguments of the torch `DataLoader`. A name that it does not take is a spelling error."""
        unknown = sorted(set(dataloader_kwargs) - self.TORCH_KEYS)
        if unknown:
            raise ValueError(f"Unknown argument(s) {unknown}, the DataLoader takes {sorted(self.TORCH_KEYS)}.")

        return dict(dataloader_kwargs)

    @abstractmethod
    def setup_dataloader(self, *args: Any, **kwargs: Any):
        pass

    @abstractmethod
    def init_dataloader(self, processors: ProcessorsGraph | None = None):
        pass


class ReaderPhysicsDataset(PhysicsDataset):
    def __init__(
        self,
        name: str,
        files: list[str] | str,
        is_data: bool,
        reader: ChunkReader,
        extra_desc_dct: dict[str, Any] | None = None,
    ) -> None:
        """General dataset class for datasets that use a `ChunkReader` to read data from files.

        Parameters
        ----------
        name : str
            Identifier for this dataset instance.
        files : list[str] | str
            The files to read from, either a list of file names or a single file name.
        is_data : bool
            Whether this dataset is real data or MC (used for bookkeeping).
        reader : ChunkReader
            The reader instance that reads the files.
        extra_desc_dct : dict[str, Any] | None
            Extra information to store in the reports.

        Methods
        -------
        setup_dataloader(config)
            Set up the dataloader options of this dataset.
        init_dataloader(processors=None)
            Initialize the dataloader with the configuration and optional processors.
        """
        super().__init__(name, is_data=is_data)

        self.reader = reader
        self.extra_desc_dct = {} if extra_desc_dct is None else extra_desc_dct

        if type(files) is list:
            self.files = files
        elif type(files) is str:
            self.files = [files]
        else:
            raise TypeError("files should be a list of strings or a string!")

    def _setup_file_desc_dct(self) -> dict[str, Any]:
        base_dct = {"name": self.name, "is_data": self.is_data} | self.extra_desc_dct
        return {os.path.basename(file_name): base_dct.copy() for file_name in self.files}

    def setup_dataloader(
        self,
        step_size: int | None,
        num_workers: int = 0,
        step_size_split: bool = False,
        file_entry_ranges: dict[str, tuple[int, int]] | None = None,
        partitioned_config: PartitionedConfig | None = None,
        **dataloader_kwargs: Any,
    ) -> ReaderPhysicsDataset:
        """Set up the loader of this dataset. The reader gives the tree and the branches itself.

        `step_size=None` reads each pile in one chunk, the other readers need a step size.
        """
        self.dataloader_config = DatasetLoaderConfig(
            step_size=step_size,
            num_workers=num_workers,
            step_size_split=step_size_split,
            file_entry_ranges=file_entry_ranges,
            partitioned_config=partitioned_config,
            dataloader_kwargs=self._check_dataloader_kwargs(dataloader_kwargs),
        )

        if self.file_desc_dct is None:
            self.file_desc_dct = self._setup_file_desc_dct()

        return self

    def init_dataloader(self, processors: ProcessorsGraph | None = None) -> ReaderPhysicsDataset:
        dl_return = get_chunk_dataloader(
            self.name,
            self.files,
            self.reader,
            step_size=self.dataloader_config.step_size,
            num_workers=self.dataloader_config.num_workers,
            processors=processors,
            files_desc_dct=self.file_desc_dct,
            file_entry_ranges=self.dataloader_config.file_entry_ranges,
            step_size_split=self.dataloader_config.step_size_split,
            partitioned_config=self.dataloader_config.partitioned_config,
            dataloader_kwargs=self.dataloader_config.dataloader_kwargs,
        )

        if dl_return is None:
            self.dataloader = None
            self.num_entries = 0
            self.plan = pd.DataFrame()
        else:
            self.dataloader, self.num_entries, self.plan = dl_return

        return self


class RootPhysicsDataset(PhysicsDataset):
    def __init__(
        self,
        name: str,
        root_files: list[str] | str,
        is_data: bool,
        extra_desc_dct: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(name, is_data=is_data)

        self.extra_desc_dct = {} if extra_desc_dct is None else extra_desc_dct

        if type(root_files) is list:
            self.root_files = root_files
        elif type(root_files) is str:
            self.root_files = [root_files]
        else:
            raise TypeError("root_files should be a list of strings or a string!")

    def __add__(self, other: str | list[str] | RootPhysicsDataset) -> RootPhysicsDataset:
        if type(other) is str:
            other = [other]
        elif type(other) is RootPhysicsDataset:
            other = other.root_files
        elif type(other) is list:
            pass
        else:
            raise TypeError("Other should be a RootPhysicsDataset, file name or a list of file names!")

        self.root_files += other

        return self

    def _setup_file_desc_dct(self) -> dict[str, Any]:
        base_dct = {"name": self.name, "is_data": self.is_data} | self.extra_desc_dct
        return {os.path.basename(root_file): base_dct.copy() for root_file in self.root_files}

    def setup_dataloader(
        self,
        step_size: int,
        key: str,
        num_workers: int = 0,
        filter_name: Callable[[str], bool] | None = None,
        step_size_split: bool = False,
        file_entry_ranges: dict[str, tuple[int, int]] | None = None,
        partitioned_config: PartitionedConfig | None = None,
        **dataloader_kwargs: Any,
    ) -> RootPhysicsDataset:
        """Set up the loader of this dataset, which reads the TTree `key` of every file."""
        self.dataloader_config = DatasetLoaderConfig(
            step_size=step_size,
            num_workers=num_workers,
            step_size_split=step_size_split,
            file_entry_ranges=file_entry_ranges,
            partitioned_config=partitioned_config,
            key=key,
            filter_name=filter_name,
            dataloader_kwargs=self._check_dataloader_kwargs(dataloader_kwargs),
        )

        if self.file_desc_dct is None:
            self.file_desc_dct = self._setup_file_desc_dct()
        else:
            if set(self.root_files) != set(self.file_desc_dct.keys()):
                raise ValueError("Root files and file_desc_dct keys do not match!")

        return self

    def init_dataloader(self, processors: ProcessorsGraph | None = None) -> RootPhysicsDataset:
        reader = RootChunkReader(key=self.dataloader_config.key, filter_name=self.dataloader_config.filter_name)

        dl_return = get_chunk_dataloader(
            self.name,
            self.root_files,
            reader,
            step_size=self.dataloader_config.step_size,
            num_workers=self.dataloader_config.num_workers,
            processors=processors,
            files_desc_dct=self.file_desc_dct,
            file_entry_ranges=self.dataloader_config.file_entry_ranges,
            step_size_split=self.dataloader_config.step_size_split,
            partitioned_config=self.dataloader_config.partitioned_config,
            dataloader_kwargs=self.dataloader_config.dataloader_kwargs,
        )

        if dl_return is None:
            self.dataloader = None
            self.num_entries = 0
            self.plan = pd.DataFrame()
        else:
            self.dataloader, self.num_entries, self.plan = dl_return

        return self


class PilePhysicsDataset(PhysicsDataset):
    def __init__(
        self,
        name: str,
        hdf5_files: str | list[str],
        column_names: list[str],
        stage_split_piles: dict[str, list[int] | int] | None = None,
        stage: str | None = None,
        setup_fn: Callable | None = None,
        collate_fn: Callable | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """HDF5 dataset wrapper for non-ML tasks. Mainly used for columnar analysis of HDF5 files.

        Parameters
        ----------
        name : str
            Identifier for this dataset instance.
        hdf5_files : str or list of str
            Path(s) to HDF5 file(s).
        column_names : list of str
            Columns to load from each dataset in the HDF5 file(s).
        stage_split_piles : dict or None, optional
            Dictionary specifying how to split the dataset into piles for different processing stages.
            Keys are stage names and values are lists of pile indices or single pile index.
            If None, no splitting is done.
        staege : str or None, optional
            Current processing stage. Used to determine which piles to load if `stage_split_piles` is provided.
        setup_fn : callable or None, optional
            Pile-level transform that converts `StackedDatasets` into
            `WeightedDatasetBatch`. When *None*, the default setup function is used.
        collate_fn : callable or None, optional
            Batch collation function passed to the `DataLoader`. When None,
            the default collate function is used.
        dataset_kwargs : dict or None, optional
            Extra keyword arguments forwarded to the pile dataloader (e.g. `batch_size`).
        """
        super().__init__(name, is_data=False)
        self.hdf5_files = hdf5_files
        self.column_names = column_names

        self.stage_split_piles = stage_split_piles
        self.stage = stage

        self.setup_fn = setup_fn
        self.collate_fn = collate_fn

        if dataset_kwargs is None:
            dataset_kwargs = {}

        self.dataset_kwargs = dataset_kwargs

    def _setup_file_desc_dct(self) -> dict[str, Any]:
        return {}

    def setup_dataloader(
        self,
        step_size: int | None = None,
        num_workers: int = 0,
        **dataloader_kwargs: Any,
    ) -> PilePhysicsDataset:
        """Set up the loader of this dataset. `step_size=None` reads each pile in one chunk."""
        self.dataloader_config = DatasetLoaderConfig(
            step_size=step_size,
            num_workers=num_workers,
            dataloader_kwargs=self._check_dataloader_kwargs(dataloader_kwargs),
        )

        return self

    def init_dataloader(self, processors: ProcessorsGraph | None = None) -> PilePhysicsDataset:
        collate_config = CollateConfig(
            modalities={"events": list(self.column_names)},
            layout="padding" if self.dataset_kwargs.get("varlen_to_padded") else "varlen",
            combine_varlen_objects=self.dataset_kwargs.get("combine_varlen_objects", True),
            collate_fn=self.collate_fn,
        )
        pile_files = resolve_pile_files(self.hdf5_files)
        reader = get_chunk_reader(
            PileChunkReader.name,
            modalities=merge_pile_modalities(collate_config.modalities, collate_config.modalities_metadata),
            varlen=pile_varlen(pile_files),
            pad_values=collate_config.pad_values if isinstance(collate_config.pad_values, dict) else None,
        )

        result = get_chunk_dataloader(
            self.name,
            pile_files,
            reader,
            self.dataloader_config.step_size,
            self.dataloader_config.num_workers,
            processors=processors,
            collate_config=collate_config,
            stage=self.stage,
            stage_split_piles=self.stage_split_piles,
            dataloader_kwargs=self.dataloader_config.dataloader_kwargs,
        )

        if result is None:
            raise RuntimeError(f"Dataset {self.name!r}: no piles with entries found!")

        self.dataloader, self.num_entries, self.plan = result

        return self


def selection_entry_ranges(dataset_selection: pd.DataFrame) -> dict[str, tuple[int, int]] | None:
    """The entries to read of each file, if the selection was split by the number of events."""
    columns = dataset_selection.columns.values.tolist()
    if "start" not in columns or "stop" not in columns:
        return None

    entry_ranges = {}
    for _, row in dataset_selection.iterrows():
        entry_ranges[row["root_file"]] = (row["start"], row["stop"])

    return entry_ranges


class NtuplePhysicsDataset(PhysicsDataset):
    def __init__(self, name: str, is_data: bool, dataset_selection: pd.DataFrame, use_weights: bool = False) -> None:
        super().__init__(name, is_data=is_data)
        self.dataset_selection = dataset_selection

        self.use_weights = use_weights
        self.sample_weights: dict[str, float] | None = None

    def _to_base_root_file(self, root_file: str) -> str:
        return os.path.basename(root_file).replace(".tree.root", "").replace(".tree_metadata.root", "")

    def _setup_file_desc_dct(self) -> dict[str, Any]:
        base_dct: dict[str, Any] = {"name": self.name, "is_data": self.is_data, "use_weights": self.use_weights}
        root_files = self.dataset_selection["root_file"]

        file_desc_dct = {}
        for root_file in root_files:
            base_root_file = self._to_base_root_file(root_file)
            file_info_row = self.dataset_selection[self.dataset_selection["full_file_name"] == base_root_file]

            if len(file_info_row) == 0:
                raise ValueError(f"No matching entry in dataset selection for file {base_root_file}!")

            year = file_info_row["year"].values[0]
            if pd.isna(year):
                year = None

            dsid = file_info_row["dsid"].values[0]
            if pd.isna(dsid):
                dsid = None
            else:
                dsid = int(dsid)

            campaign = file_info_row["campaign"].values[0]
            if pd.isna(campaign):
                campaign = None

            user = file_info_row["user"].values[0]
            if pd.isna(user):
                user = None

            if year is None:
                year = get_year_from_campaign(campaign)

            if year in {15, 16, 1516, 17, 18}:
                run_name = 2
            elif year in {22, 23, 24}:
                run_name = 3
            else:
                raise RuntimeError(f"Unrecognized year '{year}'!")

            extra_info = {
                "year": year,
                "dsid": dsid,
                "run_name": run_name,
                "campaign": campaign,
                "user": user,
                "is_ntuples": True,
            }

            if self.sample_weights is not None:
                extra_info["sample_weight"] = self.sample_weights[base_root_file]

            file_desc_dct[base_root_file] = base_dct.copy() | extra_info

        return file_desc_dct

    def setup_dataloader(
        self,
        step_size: int,
        key: str,
        num_workers: int = 1,
        filter_name: Callable[[str], bool] | None = None,
        step_size_split: bool = False,
        partitioned_config: PartitionedConfig | None = None,
        **dataloader_kwargs: Any,
    ) -> NtuplePhysicsDataset:
        """Set up the loader of this dataset. The entries to read come from the dataset selection."""
        self.dataloader_config = DatasetLoaderConfig(
            step_size=step_size,
            num_workers=num_workers,
            step_size_split=step_size_split,
            partitioned_config=partitioned_config,
            key=key,
            filter_name=filter_name,
            dataloader_kwargs=self._check_dataloader_kwargs(dataloader_kwargs),
        )

        if self.file_desc_dct is None:
            self.file_desc_dct = self._setup_file_desc_dct()

        return self

    def set_root_files_path(self, base_file_path: str) -> None:
        root_files = self.dataset_selection["root_file"].tolist()
        new_root_files = [os.path.join(base_file_path, os.path.basename(f)) for f in root_files]
        self.dataset_selection["root_file"] = new_root_files

    def init_dataloader(self, processors: ProcessorsGraph | None = None) -> NtuplePhysicsDataset:
        root_files = self.dataset_selection["root_file"].tolist()

        root_file_ranges = selection_entry_ranges(self.dataset_selection)

        reader = RootChunkReader(key=self.dataloader_config.key, filter_name=self.dataloader_config.filter_name)

        dl_return = get_chunk_dataloader(
            self.name,
            root_files,
            reader,
            step_size=self.dataloader_config.step_size,
            num_workers=self.dataloader_config.num_workers,
            processors=processors,
            files_desc_dct=self.file_desc_dct,
            file_entry_ranges=root_file_ranges,
            step_size_split=self.dataloader_config.step_size_split,
            partitioned_config=self.dataloader_config.partitioned_config,
            dataloader_kwargs=self.dataloader_config.dataloader_kwargs,
        )

        if dl_return is None:
            self.dataloader = None
            self.num_entries = 0
            self.plan = pd.DataFrame()
        else:
            self.dataloader, self.num_entries, self.plan = dl_return

        return self


class NtupleMCDataset(NtuplePhysicsDataset):
    def __init__(self, name: str, dataset_selection: pd.DataFrame, use_weights: bool = False) -> None:
        super().__init__(name=name, dataset_selection=dataset_selection, is_data=False, use_weights=use_weights)
        if self.use_weights:
            self.sample_weights = self._setup_weights()

    def _setup_weights(self) -> dict[str, float]:
        root_files = self.dataset_selection["root_file"]
        campaigns = self.dataset_selection["campaign"]

        eff_xsecs = self.dataset_selection["eff_xsec"]
        sows = self.dataset_selection["initial_sow"]

        sample_weights: dict[str, float] = {}
        for root_file, campaign, eff_xsec, sow in zip(root_files, campaigns, eff_xsecs, sows):
            base_root_file = self._to_base_root_file(root_file)

            luminosity = get_luminosity(campaign)
            sample_weights[base_root_file] = luminosity * eff_xsec / sow

        return sample_weights

    def __str__(self) -> str:
        return f"NtupleMCDataset(name={self.name})"


class NtupleDataDataset(NtuplePhysicsDataset):
    def __init__(self, name: str, dataset_selection: pd.DataFrame) -> None:
        super().__init__(name=name, dataset_selection=dataset_selection, is_data=True)

    def __str__(self) -> str:
        return f"NtupleDataDataset(name={self.name})"


class NtupleMergedPhysicsDataset:
    def __init__(self, name: str, datasets: list[NtupleDataDataset] | list[NtupleMCDataset], is_data: bool) -> None:
        self.name = name
        self.datasets = datasets
        self.is_data = is_data

        self.dataset_selection: list[pd.DataFrame] = []
        self.file_desc_dct: dict[str, Any] = {}

        self.dataloader_config = DatasetLoaderConfig()
        self.dataloader: DataLoader | None
        self.num_entries: int
        self.plan: pd.DataFrame

    def merge(self) -> NtupleMergedPhysicsDataset:
        for dataset in self.datasets:
            self.dataset_selection.append(dataset.dataset_selection)
            self.file_desc_dct.update(dataset.file_desc_dct)  # type: ignore[arg-type]

        logging.info(f"Merged {len(self.datasets)} datasets into {self.name} dataset!")

        # every dataset of a run gets the same options, so the first one gives them all
        self.dataloader_config = self.datasets[0].dataloader_config
        logging.info("Using first dataloader config.")

        return self

    def setup_dataloader(self, *args: Any, **kwargs: Any) -> NtupleMergedPhysicsDataset:
        logging.warning("setup_dataloader should already be called on datasets!")
        return self

    def init_dataloader(self, processors: ProcessorsGraph | None = None) -> NtupleMergedPhysicsDataset:
        dataset_selection = pd.concat(self.dataset_selection)
        root_files = dataset_selection["root_file"].tolist()
        root_file_ranges = selection_entry_ranges(dataset_selection)

        reader = RootChunkReader(key=self.dataloader_config.key, filter_name=self.dataloader_config.filter_name)

        dl_return = get_chunk_dataloader(
            self.name,
            root_files,
            reader,
            step_size=self.dataloader_config.step_size,
            num_workers=self.dataloader_config.num_workers,
            processors=processors,
            files_desc_dct=self.file_desc_dct,
            file_entry_ranges=root_file_ranges,
            step_size_split=self.dataloader_config.step_size_split,
            partitioned_config=self.dataloader_config.partitioned_config,
            dataloader_kwargs=self.dataloader_config.dataloader_kwargs,
        )

        if dl_return is None:
            self.dataloader = None
            self.num_entries = 0
            self.plan = pd.DataFrame()
        else:
            self.dataloader, self.num_entries, self.plan = dl_return

        return self


class DatasetBuilder(ABC):
    def __init__(self, data_path: str | None = None, metadata_path: str | None = None) -> None:
        self.data_path = data_path
        self.metadata_path = metadata_path if metadata_path is not None else data_path

    @abstractmethod
    def build_mc_datasets(self):
        """Build MC datasets. Returns a list of MCDataset instances."""
        pass

    @abstractmethod
    def build_data_datasets(self):
        """Build data datasets. Returns a list of DataDataset instances."""
        pass

    @abstractmethod
    def setup_dataloaders(self, dataloader_config: dict[str, Any] | None = None):
        """Setup dataloaders for MC and data datasets."""
        pass

    @abstractmethod
    def init_dataloaders(self, processors: ProcessorsGraph | None = None):
        """Initialize dataloaders for MC and data datasets."""
        pass

    @abstractmethod
    def build(self, dataloader_config: dict[str, Any] | None = None):
        """Build datasets, setup dataloaders and initialize dataloaders."""
        pass

    @abstractmethod
    def init(self, processors: ProcessorsGraph | None = None) -> tuple[list[NtupleMCDataset], list[NtupleDataDataset]]:
        """Initialize dataloaders."""
        pass


class NtupleDatasetBuilder(DatasetBuilder):
    def __init__(
        self,
        samples_config: SamplesConfig | None = None,
        xsec_config: XsecConfig | None = None,
        data_path: str | None = None,
        metadata_path: str | None = None,
        ntuple_location: str | None = None,
        max_root_files: int | None = None,
        events_per_job: int | None = None,
        df_id: str = "hists",
        pickle_path: str | None = None,
    ) -> None:
        super().__init__(data_path, metadata_path)

        if max_root_files is not None and events_per_job is not None:
            raise ValueError("Only one of max_root_files and events_per_job can be set!")

        self.ntuple_location = ntuple_location
        self.max_root_files = max_root_files
        self.events_per_job = events_per_job
        self.df_id = df_id
        self.pickle_path = pickle_path

        build_mode = False
        if samples_config is not None and xsec_config is not None:
            build_mode = True

        if build_mode:
            logging.info("DatasetBuilder initialized in build mode.")

            if self.max_root_files is not None:
                logging.info(f"Max root files per dataset set to {self.max_root_files}.")

            if self.events_per_job is not None:
                logging.info(f"Events per job set to {self.events_per_job}.")

            if samples_config is None:
                raise ValueError("samples_config should be provided in build mode!")

            if xsec_config is None:
                raise ValueError("xsec_config should be provided in build mode!")

            self._build_obj(samples_config, xsec_config)
        else:
            logging.info("DatasetBuilder initialized in load mode.")

    def _build_obj(self, samples_config: SamplesConfig, xsec_config: XsecConfig) -> None:
        if self.ntuple_location is None:
            env_ntuple_location = os.environ.get("COLUMNAR_NTUPLE_LOCATION", None)

            if env_ntuple_location is None:
                raise ValueError("COLUMNAR_NTUPLE_LOCATION environment variable not set!")

            self.ntuple_location = env_ntuple_location

        rucio_df = RucioDB(self.data_path, self.metadata_path).to_dataframe(self.df_id)
        self.rucio_df = apply_sample_config_selection(samples_config, rucio_df)

        self.xsec_config = xsec_config

        self.mc_datasets: list[NtupleMCDataset] | list[NtupleMergedPhysicsDataset] = []
        self.data_datasets: list[NtupleDataDataset] | list[NtupleMergedPhysicsDataset] = []

        self._merged: bool = False

        if self.pickle_path is not None:
            logging.info("Saving DatasetBuilder object to pickle file.")
            pickle_dct = {
                "rucio_df": self.rucio_df,
                "xsec_config": self.xsec_config.to_dict(),
                "ntuple_location": self.ntuple_location,
                "max_root_files": self.max_root_files,
                "df_id": self.df_id,
            }
            dump_pickle(self.pickle_path, pickle_dct)

    def load(self, pickle_path: str, data_path: str | None = None) -> NtupleDatasetBuilder:
        pickle_dct = load_pickle(pickle_path)

        self.rucio_df = pickle_dct["rucio_df"]
        self.xsec_config = XsecConfig().from_dict(pickle_dct["xsec_config"])
        self.ntuple_location = pickle_dct["ntuple_location"]
        self.max_root_files = pickle_dct["max_root_files"]
        self.df_id = pickle_dct["df_id"]
        self.data_path = data_path
        self.metadata_path = pickle_dct["metadata_path"]

        return self

    def _make_root_files(
        self,
        files: list[str],
        users: list[str] | None = None,
        return_base_files: bool = False,
    ) -> tuple[list[str], list[str]] | list[str]:
        root_base_files = [f"{f}.tree.root" for f in files]

        if self.ntuple_location == "rucio":
            if users is None:
                raise ValueError("Users should be provided if rucio location!")

            root_files = []
            for user, root_file in zip(users, root_base_files):
                root_files.append(make_rucio_url(user, root_file))
        else:
            if self.ntuple_location is None:
                raise ValueError("ntuple_location should be set!")

            root_files = [os.path.join(self.ntuple_location, root_file) for root_file in root_base_files]

        if return_base_files:
            return root_files, root_base_files
        else:
            return root_files

    def _split_for_max_root_files(self, df: pd.DataFrame) -> list[pd.DataFrame]:
        if self.max_root_files is None:
            raise ValueError("max_root_files should be set!")

        split_df = []

        for i in range(len(df) // self.max_root_files + 1):
            split = df[i * self.max_root_files : (i + 1) * self.max_root_files]
            if len(split) != 0:
                split_df.append(split)

        return split_df

    def _split_events_per_job(self, df: pd.DataFrame) -> list[pd.DataFrame]:
        if self.events_per_job is None:
            raise ValueError("events_per_job is not set!")

        total_events = int(df["n_events"].sum())
        parts = split_by_chunk(total_events, self.events_per_job)
        parts_ranges = list(zip([0] + np.cumsum(parts[:-1]).tolist(), np.cumsum(parts).tolist()))

        result_dfs = []
        current_part_idx = 0
        current_part_start, current_part_end = parts_ranges[current_part_idx]
        current_df_rows = []
        cumulative_events = 0

        for _, row in df.iterrows():
            row_events = int(row["n_events"])
            row_start = cumulative_events
            row_end = cumulative_events + row_events

            # check if this row spans multiple parts
            while row_end > current_part_end and current_part_idx < len(parts_ranges):
                # calculate how many events fit in current part
                events_in_current_part = current_part_end - max(row_start, current_part_start)

                if events_in_current_part > 0:
                    # add portion of this row to current part with start/stop
                    row_copy = row.copy()
                    row_copy["start"] = max(0, current_part_start - row_start)
                    row_copy["stop"] = row_copy["start"] + events_in_current_part
                    current_df_rows.append(row_copy)

                # save current part
                if current_df_rows:
                    result_dfs.append(pd.DataFrame(current_df_rows))
                    current_df_rows = []

                # move to next part
                current_part_idx += 1
                if current_part_idx < len(parts_ranges):
                    current_part_start, current_part_end = parts_ranges[current_part_idx]
                else:
                    break

            # add row to current part if it fits or partially fits
            if current_part_idx < len(parts_ranges):
                if row_end <= current_part_end:
                    # entire row fits in current part
                    row_copy = row.copy()
                    row_copy["start"] = max(0, current_part_start - row_start)
                    row_copy["stop"] = row_events
                    current_df_rows.append(row_copy)
                else:
                    # remaining portion of row
                    row_copy = row.copy()
                    row_copy["start"] = max(0, current_part_start - row_start)
                    row_copy["stop"] = row_copy["start"] + (current_part_end - max(row_start, current_part_start))
                    current_df_rows.append(row_copy)

            cumulative_events += row_events

        # add remaining rows
        if current_df_rows:
            result_dfs.append(pd.DataFrame(current_df_rows))

        return result_dfs if result_dfs else [df]

    def build_mc_datasets(self) -> list[NtupleMCDataset]:
        logging.info("Building MC datasets!")

        mc_df = self.rucio_df[self.rucio_df["is_data"] == False]

        dataset_names = mc_df["dataset_name"].unique()

        filter_local = False
        if self.ntuple_location != "rucio":
            filter_local = True
            local_files = glob.glob(f"{self.ntuple_location}/*.tree.root")
            present_base_files = {os.path.basename(f).replace(".tree.root", "") for f in local_files}

        mc_datasets = []
        for dataset_name in dataset_names:
            dataset_selection = mc_df[mc_df["dataset_name"] == dataset_name].copy()

            if filter_local:
                dataset_selection = dataset_selection[
                    dataset_selection["full_file_name"].apply(lambda x: x in present_base_files)
                ]
                logging.info(f"{len(dataset_selection)} files found for dataset {dataset_name}.")

            full_file_names = dataset_selection["full_file_name"]
            users = dataset_selection["user"]

            dataset_selection["root_file"] = self._make_root_files(full_file_names, users)

            dsids = dataset_selection["dsid"].astype(int).tolist()
            campaigns = dataset_selection["campaign"].astype(str).tolist()

            eff_xsecs = []
            for dsid, campaign in zip(dsids, campaigns):
                run_period = "Run3" if "mc23" in campaign.lower() else "Run2"

                eff_xsec = self.xsec_config.get(run_period, dsid)
                eff_xsecs.append(eff_xsec)

            dataset_selection["eff_xsec"] = eff_xsecs

            if self.max_root_files is not None:
                dataset_selection = self._split_for_max_root_files(dataset_selection)
            elif self.events_per_job is not None:
                dataset_selection = self._split_events_per_job(dataset_selection)
            else:
                dataset_selection = [dataset_selection]

            for df in dataset_selection:
                mc_datasets.append(NtupleMCDataset(dataset_name, df, use_weights=True))

        return mc_datasets

    def build_data_datasets(self) -> list[NtupleDataDataset]:
        logging.info("Building data datasets!")

        data_df = self.rucio_df[self.rucio_df["is_data"] == True]

        filter_local = False
        if self.ntuple_location != "rucio":
            filter_local = True
            local_files = glob.glob(f"{self.ntuple_location}/*.tree.root")
            present_base_files = {os.path.basename(f).replace(".tree.root", "") for f in local_files}

        dataset_names = data_df["dataset_name"].unique()

        data_datasets = []
        for dataset_name in dataset_names:
            dataset_selection = data_df[data_df["dataset_name"] == dataset_name].copy()

            if filter_local:
                dataset_selection = dataset_selection[
                    dataset_selection["full_file_name"].apply(lambda x: x in present_base_files)
                ]
                logging.info(f"{len(dataset_selection)} files found for dataset {dataset_name}.")

            full_file_names = dataset_selection["full_file_name"]
            users = dataset_selection["user"]

            dataset_selection["root_file"] = self._make_root_files(full_file_names, users)

            if self.max_root_files is not None:
                dataset_selection = self._split_for_max_root_files(dataset_selection)
            elif self.events_per_job is not None:
                dataset_selection = self._split_events_per_job(dataset_selection)
            else:
                dataset_selection = [dataset_selection]

            for df in dataset_selection:
                data_datasets.append(NtupleDataDataset(dataset_name, df))

        return data_datasets

    def setup_dataloaders(self, dataloader_config: dict[str, Any] | None = None) -> NtupleDatasetBuilder:
        if dataloader_config is None:
            dataloader_config = {}

        logging.info("Setting up MC dataloaders!")
        for mc in self.mc_datasets:
            mc.setup_dataloader(**dataloader_config)

        logging.info("Setting up data dataloaders!")
        for data in self.data_datasets:
            data.setup_dataloader(**dataloader_config)

        return self

    def init_dataloaders(self, processors: ProcessorsGraph | None = None) -> NtupleDatasetBuilder:
        logging.info("Initializing MC dataloaders!")
        for mc in self.mc_datasets:
            mc.init_dataloader(processors=processors)

        logging.info("Initializing data dataloaders!")
        for data in self.data_datasets:
            data.init_dataloader(processors=processors)

        return self

    def _build(self, dataloader_config: dict[str, Any] | None = None, merge: bool = False) -> NtupleDatasetBuilder:
        self.mc_datasets = self.build_mc_datasets()
        self.data_datasets = self.build_data_datasets()

        self.setup_dataloaders(dataloader_config)

        if merge:
            self._merged = True

            if len(self.mc_datasets) != 0:
                self.mc_datasets = [NtupleMergedPhysicsDataset("MC", self.mc_datasets, is_data=False).merge()]
            else:
                logging.warning("No MC datasets to merge!")

            if len(self.data_datasets) != 0:
                self.data_datasets = [NtupleMergedPhysicsDataset("Data", self.data_datasets, is_data=True).merge()]
            else:
                logging.warning("No data datasets to merge!")

        return self

    def build_merged(self, dataloader_config: dict[str, Any] | None = None) -> NtupleDatasetBuilder:
        return self._build(dataloader_config=dataloader_config, merge=True)

    def build(self, dataloader_config: dict[str, Any] | None = None) -> NtupleDatasetBuilder:
        return self._build(dataloader_config=dataloader_config, merge=False)

    def init_merged(
        self, processors: ProcessorsGraph | None = None
    ) -> tuple[list[NtupleMergedPhysicsDataset], list[NtupleMergedPhysicsDataset]]:
        if not self._merged:
            raise ValueError("Datasets are not merged! Call build_merged() before init_merged()!")

        self.init_dataloaders(processors=processors)

        if len(self.mc_datasets) > 0 and not isinstance(self.mc_datasets[0], NtupleMergedPhysicsDataset):
            raise TypeError("MC datasets are not merged!")

        if len(self.data_datasets) > 0 and not isinstance(self.data_datasets[0], NtupleMergedPhysicsDataset):
            raise TypeError("Data datasets are not merged!")

        return self.mc_datasets, self.data_datasets  # type: ignore[return-value]

    def init(self, processors: ProcessorsGraph | None = None) -> tuple[list[NtupleMCDataset], list[NtupleDataDataset]]:
        self.init_dataloaders(processors=processors)

        if len(self.mc_datasets) > 0 and not isinstance(self.mc_datasets[0], NtupleMCDataset):
            raise TypeError("MC datasets are not NtupleMCDataset!")

        if len(self.data_datasets) > 0 and not isinstance(self.data_datasets[0], NtupleDataDataset):
            raise TypeError("Data datasets are not NtupleDataDataset!")

        return self.mc_datasets, self.data_datasets  # type: ignore[return-value]
