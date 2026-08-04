from __future__ import annotations

import copy
import logging
import multiprocessing as mp
import os
import re
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

import awkward as ak
import numpy as np
import pandas as pd
import torch
import uproot
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from torch.utils.data import DataLoader, IterableDataset
from uproot.exceptions import KeyInFileError

from f9columnar.ak_collate_fn import CollateConfig
from f9columnar.processors import ProcessorsGraph
from f9columnar.utils.helpers import (
    dataloader_worker_init_fn,
    get_file_size,
    resolve_ddp_context,
    resolve_num_workers,
)

ReportsDict = dict[str, Any]
RootProcessorsType = list[Callable[[ak.Array, ReportsDict], tuple[ak.Array, ReportsDict]]] | ProcessorsGraph


@dataclass
class RootFile:
    file_name: str
    key: str

    file_size: float = 0.0
    num_entries: int = 0
    tree: uproot.TTree = None

    def __post_init__(self) -> None:
        if not os.path.exists(self.file_name):
            raise RuntimeError(f"File {self.file_name} does not exist.")

        if not os.path.isfile(self.file_name):
            raise RuntimeError(f"{self.file_name} is not a file.")

        if not self.file_name.endswith(".root"):
            raise ValueError(f"File {self.file_name} is not a ROOT file.")

        self.file_size = get_file_size(self.file_name)

        self.file_name = f"{self.file_name}:{self.key}"

    def open_metadata(self) -> RootFile:
        with uproot.open(self.file_name, object_cache=None, array_cache=None) as root_file:
            self.num_entries = root_file.num_entries
        return self

    def open(self) -> RootFile:
        self.tree = uproot.open(self.file_name)
        self.num_entries = self.tree.num_entries
        return self

    def close(self) -> RootFile:
        self.tree.close()
        return self


@dataclass
class RootFiles:
    file_names: list[str]
    key: str | list[str]
    file_entry_ranges: dict[str, tuple[int, int]] | None = None
    partitions: dict[str, list[str]] | None = None

    files_dct: dict[str, RootFile] = field(default_factory=dict)

    file_size_dct: dict[str, float] = field(default_factory=dict)
    num_entries_dct: dict[str, int] = field(default_factory=dict)
    entry_ranges_dct: dict[str, tuple[int, int]] = field(default_factory=dict)
    partition_dct: dict[str, str] = field(default_factory=dict)

    total_file_size: float = 0.0
    total_num_entries: int = 0

    @staticmethod
    def _match_partition(file_name: str, partitions: dict[str, list[str]]) -> str | None:
        file_base = os.path.basename(file_name)
        directory = os.path.basename(os.path.dirname(file_name))

        for partition_name, patterns in partitions.items():
            for pattern in patterns:
                if re.search(pattern, file_base) or re.search(pattern, directory):
                    return partition_name

        return None

    def load(self) -> RootFiles:
        for i, file_name in enumerate(self.file_names):
            if self.partitions is not None:
                matched_partition = self._match_partition(file_name, self.partitions)
                if matched_partition is None:
                    continue

                self.partition_dct[file_name] = matched_partition

            if type(self.key) is list:
                root_file = RootFile(file_name, self.key[i])
            elif type(self.key) is str:
                root_file = RootFile(file_name, self.key)
            else:
                raise ValueError(f"Key {self.key} is not a valid type.")

            try:
                root_file = root_file.open_metadata()
            except KeyInFileError:
                logging.warning(f"Key {self.key} not found in file {os.path.basename(file_name)}. Skipping...")
                continue

            self.files_dct[file_name] = root_file
            self.file_size_dct[file_name] = root_file.file_size

            total_entries = root_file.num_entries

            # apply custom entry ranges if specified
            if self.file_entry_ranges is not None and file_name in self.file_entry_ranges:
                start, stop = self.file_entry_ranges[file_name]

                # validate file entry ranges
                if stop > total_entries:
                    logging.warning(
                        f"Stop entry {stop} for file {os.path.basename(file_name)} exceeds "
                        f"total entries ({total_entries}). Skipping..."
                    )
                    stop = total_entries
                if start >= stop:
                    logging.warning(
                        f"Start entry {start} must be less than stop entry {stop} "
                        f"for file {os.path.basename(file_name)}. Skipping..."
                    )
                    continue

                num_entries = stop - start
                self.entry_ranges_dct[file_name] = (start, stop)
            else:
                num_entries = total_entries
                self.entry_ranges_dct[file_name] = (0, total_entries)

            if num_entries == 0:
                logging.warning(f"File {os.path.basename(file_name)} has zero entries. Skipping...")
                continue

            self.num_entries_dct[file_name] = num_entries

            self.total_file_size += root_file.file_size
            self.total_num_entries += num_entries

        return self

    def __getitem__(self, file_name: str) -> RootFile:
        return self.files_dct[file_name]


class UprootIteratorsDfMaker:
    def __init__(
        self,
        name: str,
        files: list[str],
        key: str | list[str],
        step_size: int,
        num_workers: int,
        prepare_num_workers: int | None = None,
        file_entry_ranges: dict[str, tuple[int, int]] | None = None,
        step_size_split: bool = False,
        partitions: dict[str, list[str]] | None = None,
        equalize_partition_chunks: bool = False,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> None:
        self.name = name
        self.key = key
        self.step_size = step_size
        self.file_entry_ranges = file_entry_ranges
        self.step_size_split = step_size_split
        self.partitions = partitions
        self.equalize_partition_chunks = equalize_partition_chunks

        # DDP sharding: build the df as if there were `world_size * num_workers` dataloader workers
        self.rank, self.world_size = resolve_ddp_context(rank, world_size)
        self.local_num_workers = num_workers
        self.num_workers = num_workers * self.world_size

        # drop files not matched by any partition pattern up front
        if partitions is not None:
            kept: list[str] = []
            if isinstance(key, list):
                for f in files:
                    if RootFiles._match_partition(f, partitions) is not None:
                        kept.append(f)
            else:
                kept = [f for f in files if RootFiles._match_partition(f, partitions) is not None]

            dropped = len(files) - len(kept)
            if dropped > 0:
                logging.info(
                    f"UprootIteratorsDfMaker({name!r}): dropped {dropped} of {len(files)} files "
                    f"that matched no partition pattern, preparing {len(kept)}."
                )
            self.files = kept
        else:
            self.files = list(files)

        if prepare_num_workers is None:
            self.prepare_num_workers = min(len(self.files), num_workers) if self.files else 1
        else:
            self.prepare_num_workers = prepare_num_workers

        self.total_num_entries = 0
        self.all_num_entries_dct: dict[str, int] = {}
        self.entry_ranges_dct: dict[str, tuple[int, int]] = {}
        self.partition_dct: dict[str, str] = {}

    def _log_info(self, total_files_size: float, total_num_entries: int) -> None:
        console = Console()

        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column(style="cyan bold", no_wrap=True)
        table.add_column(style="green", no_wrap=True)

        table.add_row("Name:", self.name)
        table.add_row("Number of ROOT files:", str(len(self.files)))
        table.add_row("Total size:", f"{total_files_size:.3f} GB")
        table.add_row("Total number of entries:", f"{total_num_entries:,}")

        panel = Panel.fit(table, title="[bold blue]Dataset Summary[/bold blue]", border_style="blue", padding=(1, 2))

        console.print(panel)

    @staticmethod
    def _run_get_root_files(
        files_lst: list[str],
        key: str | list[str],
        file_entry_ranges: dict[str, tuple[int, int]] | None = None,
        partitions: dict[str, list[str]] | None = None,
    ) -> RootFiles:
        return RootFiles(files_lst, key, file_entry_ranges=file_entry_ranges, partitions=partitions).load()

    def _join_root_files(self, root_files: list[RootFiles]) -> RootFiles:
        combined_files, combined_file_size_dct, combined_num_entries_dct = {}, {}, {}
        combined_entry_ranges_dct, combined_partition_dct = {}, {}

        total_file_size, total_num_entries = 0.0, 0

        for root_file in root_files:
            combined_files.update(root_file.files_dct)
            combined_file_size_dct.update(root_file.file_size_dct)
            combined_num_entries_dct.update(root_file.num_entries_dct)
            combined_entry_ranges_dct.update(root_file.entry_ranges_dct)
            combined_partition_dct.update(root_file.partition_dct)

            total_file_size += root_file.total_file_size
            total_num_entries += root_file.total_num_entries

        return RootFiles(
            list(combined_files.keys()),
            key=self.key,
            file_entry_ranges=self.file_entry_ranges,
            partitions=self.partitions,
            files_dct=combined_files,
            file_size_dct=combined_file_size_dct,
            num_entries_dct=combined_num_entries_dct,
            entry_ranges_dct=combined_entry_ranges_dct,
            partition_dct=combined_partition_dct,
            total_file_size=total_file_size,
            total_num_entries=total_num_entries,
        )

    def _prepare_root_files(self) -> RootFiles:
        logging.info("Preparing ROOT files (this may take a while).")

        jobs_idx_split = np.array_split(np.arange(len(self.files)), self.prepare_num_workers)

        if self.prepare_num_workers <= 1:
            logging.info("Using single-threaded preparation of ROOT files.")
            root_files_results = [
                self._run_get_root_files(self.files, self.key, self.file_entry_ranges, self.partitions)
            ]
        else:
            logging.info(f"Using {self.prepare_num_workers} workers for parallel preparation of ROOT files.")

            try:
                pool_ctx: Any = mp.get_context("forkserver")
            except ValueError:  # forkserver unavailable on this platform
                pool_ctx = mp.get_context()

            with ProcessPoolExecutor(max_workers=self.prepare_num_workers, mp_context=pool_ctx) as executor:
                futures = []
                for job_idx in jobs_idx_split:
                    files_lst = [self.files[i] for i in job_idx]
                    futures.append(
                        executor.submit(
                            self._run_get_root_files,
                            files_lst,
                            self.key,
                            self.file_entry_ranges,
                            self.partitions,
                        )
                    )

            root_files_results = []
            for future in futures:
                root_files_results.append(future.result())

        root_files = self._join_root_files(root_files_results)

        if root_files.total_num_entries == 0:
            if self.partitions is not None:
                return root_files

            raise RuntimeError("No valid ROOT files with entries found!")

        self._log_info(root_files.total_file_size, root_files.total_num_entries)

        self.total_num_entries = root_files.total_num_entries
        self.entry_ranges_dct = root_files.entry_ranges_dct
        self.all_num_entries_dct = root_files.num_entries_dct
        self.partition_dct = root_files.partition_dct

        return root_files

    def _split(self) -> pd.DataFrame:
        root_files = self._prepare_root_files()
        total_num_entries = root_files.total_num_entries

        # how many entries each worker will process
        splits = [total_num_entries // self.num_workers] * self.num_workers
        splits[-1] += total_num_entries % self.num_workers

        num_entries_dct = copy.deepcopy(root_files.num_entries_dct)

        # keep track of the start and stop entries for each root file
        root_files_start_dct: dict[str, int] = {root_file: 0 for root_file in self.files}

        split_result: list[dict[str, list[int]]] = [{} for _ in range(len(splits))]

        done = []
        for i, split in enumerate(splits):
            total = 0
            for root_file, num_entries in num_entries_dct.items():
                if root_file in done:
                    continue

                # get the relative start within the custom range
                entry_start_relative = root_files_start_dct[root_file]

                # get the absolute start from the custom range
                absolute_range_start = self.entry_ranges_dct[root_file][0]

                # calculate absolute entry positions
                entry_start_absolute = absolute_range_start + entry_start_relative

                total += num_entries

                if total <= split:
                    entry_stop_absolute = self.entry_ranges_dct[root_file][1]
                    split_result[i][root_file] = [entry_start_absolute, entry_stop_absolute]
                    done.append(root_file)

                    if total == split:
                        break
                    else:
                        continue

                if total > split:
                    delta = num_entries - (total - split)
                    entry_stop_absolute = entry_start_absolute + delta
                    split_result[i][root_file] = [entry_start_absolute, entry_stop_absolute]
                    root_files_start_dct[root_file] += delta
                    num_entries_dct[root_file] -= delta
                    break

        worker_df: dict[str, list] = {
            "worker_id": [],
            "file": [],
            "start": [],
            "stop": [],
            "step_size": [],
            "partition": [],
        }

        check_total = 0
        for i, result_dct in enumerate(split_result):
            for root_file, start_stop in result_dct.items():
                entry_start, entry_stop = start_stop
                check_total += entry_stop - entry_start

                delta_entry = entry_stop - entry_start

                if delta_entry == 0:
                    continue

                range_start, range_stop = self.entry_ranges_dct[root_file]
                num_entries = range_stop - range_start

                if self.step_size > delta_entry:
                    step_size = delta_entry
                elif self.step_size > num_entries:
                    step_size = num_entries
                else:
                    step_size = self.step_size

                worker_df["worker_id"].append(i)
                worker_df["file"].append(f"{root_file}:{self.key}")
                worker_df["start"].append(entry_start)
                worker_df["stop"].append(entry_stop)
                worker_df["step_size"].append(step_size)
                worker_df["partition"].append(self.partition_dct.get(root_file))

        if check_total != self.total_num_entries:
            raise ValueError("Total number of entries does not match.")

        return pd.DataFrame(worker_df)

    def _equalize_target_chunks(self, partition_events: dict[str, int], partition_file_counts: dict[str, int]) -> int:
        """Number of chunks every partition is split into so `max_size` never skips."""
        min_events = min(partition_events.values())
        max_files = max(partition_file_counts.values())
        target = max(max(1, min_events // max(self.step_size, 1)), max_files, self.num_workers)

        if target > min_events:
            raise ValueError(
                "equalize_partition_chunks: cannot split the smallest partition "
                f"({min_events} events) into {target} non-empty chunks. "
                "Use fewer files per partition, fewer workers/ranks, or a smaller step_size."
            )

        return target

    @staticmethod
    def _distribute_chunk_counts(file_events: list[int], target: int) -> list[int]:
        if target < len(file_events):
            raise RuntimeError(
                f"equalize_partition_chunks: chunk distribution infeasible "
                f"(target={target} < files={len(file_events)})."
            )
        counts = [1] * len(file_events)
        for _ in range(target - len(file_events)):
            best_idx, best_avg = -1, -1.0
            for i, events in enumerate(file_events):
                if counts[i] >= events:  # one chunk per event already: cannot split this file further
                    continue

                avg = events / counts[i]
                if avg > best_avg:
                    best_avg, best_idx = avg, i
            if best_idx < 0:
                raise RuntimeError("equalize_partition_chunks: chunk distribution infeasible.")

            counts[best_idx] += 1

        return counts

    @staticmethod
    def _split_range(start: int, stop: int, count: int) -> list[tuple[int, int]]:
        """Split [start, stop) into `count` contiguous, near-equal, non-empty chunks (the
        first `remainder` chunks are one event larger). Requires 1 <= count <= stop - start;
        a larger count would yield empty chunks, so it raises instead."""
        if not 1 <= count <= stop - start:
            raise RuntimeError(
                f"equalize_partition_chunks: cannot split [{start}, {stop}) into {count} non-empty chunks."
            )
        base, remainder = divmod(stop - start, count)
        chunks: list[tuple[int, int]] = []
        edge = start
        for i in range(count):
            size = base + (1 if i < remainder else 0)
            chunks.append((edge, edge + size))
            edge += size
        return chunks

    def _make_equalized_split(self, root_files: RootFiles) -> pd.DataFrame:
        """`step_size_split` for equalize_partition_chunks=True."""
        partition_files: dict[str, list[str]] = {}
        partition_events: dict[str, int] = {}

        for root_file in root_files.num_entries_dct:
            partition = self.partition_dct.get(root_file)
            if partition is None:
                continue
            start, stop = self.entry_ranges_dct[root_file]
            partition_files.setdefault(partition, []).append(root_file)
            partition_events[partition] = partition_events.get(partition, 0) + (stop - start)

        worker_df: dict[str, list] = {
            "worker_id": [],
            "file": [],
            "start": [],
            "stop": [],
            "step_size": [],
            "partition": [],
        }

        if not partition_events:
            return pd.DataFrame(worker_df)  # nothing matched -> downstream returns None

        if isinstance(self.partitions, dict):
            missing = set(self.partitions) - set(partition_events)
            if missing:
                raise ValueError(
                    f"equalize_partition_chunks: declared partition(s) {sorted(missing)} matched no surviving files"
                )

        partition_file_counts = {p: len(files) for p, files in partition_files.items()}
        target = self._equalize_target_chunks(partition_events, partition_file_counts)

        check_total = 0
        for partition, files in partition_files.items():
            file_events = [self.entry_ranges_dct[f][1] - self.entry_ranges_dct[f][0] for f in files]
            counts = self._distribute_chunk_counts(file_events, target)

            chunks: list[tuple[int, str, int, int]] = []
            for root_file, count in zip(files, counts):
                range_start, range_stop = self.entry_ranges_dct[root_file]
                for start, stop in self._split_range(range_start, range_stop, count):
                    chunks.append((stop - start, root_file, start, stop))

            if len(chunks) != target:
                raise ValueError(
                    f"equalize_partition_chunks: partition {partition!r} produced {len(chunks)} "
                    f"chunks, expected {target}."
                )

            chunks.sort(key=lambda chunk: -chunk[0])

            # the rank sets the worker too, so every partition distributes across them alike
            for rank, (size, root_file, start, stop) in enumerate(chunks):
                worker_df["worker_id"].append(rank % self.num_workers)
                worker_df["file"].append(f"{root_file}:{self.key}")
                worker_df["start"].append(start)
                worker_df["stop"].append(stop)
                worker_df["step_size"].append(size)
                worker_df["partition"].append(partition)
                check_total += size

        if check_total != self.total_num_entries:
            raise ValueError("Total number of entries does not match.")

        return pd.DataFrame(worker_df)

    def _make_step_size_split(self) -> pd.DataFrame:
        root_files = self._prepare_root_files()

        if self.equalize_partition_chunks and self.partitions is not None:
            return self._make_equalized_split(root_files)

        worker_df: dict[str, list] = {
            "worker_id": [],
            "file": [],
            "start": [],
            "stop": [],
            "step_size": [],
            "partition": [],
        }

        chunk_idx, check_total = 0, 0
        for root_file in root_files.num_entries_dct:
            range_start, range_stop = self.entry_ranges_dct[root_file]

            start = range_start
            while start < range_stop:
                stop = min(start + self.step_size, range_stop)
                worker_df["worker_id"].append(chunk_idx % self.num_workers)
                worker_df["file"].append(f"{root_file}:{self.key}")
                worker_df["start"].append(start)
                worker_df["stop"].append(stop)
                worker_df["step_size"].append(stop - start)
                worker_df["partition"].append(self.partition_dct.get(root_file))
                check_total += stop - start
                chunk_idx += 1
                start = stop

        if check_total != self.total_num_entries:
            raise ValueError("Total number of entries does not match.")

        return pd.DataFrame(worker_df)

    def _apply_ddp_shard(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.world_size == 1:
            return df

        if self.partitions is not None:
            global_partitions = set(df["partition"].dropna().unique().tolist())
        else:
            global_partitions = None

        mask = (df["worker_id"] // self.local_num_workers) == self.rank
        df = df[mask].copy()
        df["worker_id"] = df["worker_id"] % self.local_num_workers
        df = df.reset_index(drop=True)

        if global_partitions is not None:
            local_partitions = set(df["partition"].dropna().unique().tolist())
            missing = global_partitions - local_partitions
            if missing:
                if self.equalize_partition_chunks:
                    raise RuntimeError(
                        f"Rank {self.rank}/{self.world_size}: equalize_partition_chunks=True "
                        f"produced zero chunks for partition(s) {sorted(missing)}. "
                        f"Decrease step_size or world_size so every rank receives >=1 chunk per partition."
                    )
                raise RuntimeError(
                    f"Rank {self.rank}/{self.world_size}: no chunks for partition(s) {sorted(missing)} "
                    f"-> rank would train on a subset of classes. Use step_size_split=True, or decrease "
                    f"step_size/world_size."
                )

        return df

    def make(self) -> pd.DataFrame:
        if self.equalize_partition_chunks and not self.step_size_split:
            raise ValueError("equalize_partition_chunks=True requires step_size_split=True.")

        if self.step_size_split:
            df = self._make_step_size_split()
        else:
            df = self._split()

        return self._apply_ddp_shard(df)


class RootLoaderIterator:
    def __init__(
        self,
        name: str,
        iterators_df: pd.DataFrame,
        processors: RootProcessorsType | None = None,
        filter_name: Callable[[str], bool] | None = None,
        root_files_desc_dct: dict[str, dict[str, Any]] | None = None,
        cache_factor: float = 1.0,
    ) -> None:
        self.name = name
        self.iterators_df = iterators_df
        self.processors = processors
        self.filter_name = filter_name
        self.root_files_desc_dct = root_files_desc_dct

        self.cache_factor = cache_factor

        self.iterator: Iterator | None = None
        self.tree: uproot.TTree | None = None
        self._current_file: str | None = None

        self.current_df_idx, self.current_iterator_idx = 0, 0

    def _make_uproot_iterator(self, df: pd.Series) -> tuple[Iterator, uproot.TTree]:
        file_path = df["file"]

        # reuse the open handle instead of reopening (and re-reading TBasket headers) per chunk
        if self.tree is not None and file_path == self._current_file:
            tree = self.tree
        else:
            self.close()

            if self.cache_factor <= 0:
                object_cache: int | None = None
                array_cache: str | None = None
            else:
                object_cache = int(100 * self.cache_factor)
                array_cache = f"{int(100 * self.cache_factor)} MB"

            tree = uproot.open(file_path, object_cache=object_cache, array_cache=array_cache)
            self._current_file = file_path

        iterator = tree.iterate(
            library="ak",
            report=True,
            step_size=df["step_size"],
            filter_name=self.filter_name,
            entry_start=df["start"],
            entry_stop=df["stop"],
        )

        return iterator, tree

    def _iterate_df(self) -> None:
        df = self.iterators_df.iloc[self.current_iterator_idx]
        self.iterator, self.tree = self._make_uproot_iterator(df)
        self.current_df_idx += 1

    def _run_processors(self, arrays: ak.Array, reports: ReportsDict) -> tuple[ak.Array, ReportsDict] | dict[str, Any]:
        if self.processors is None:
            return arrays, reports
        elif type(self.processors) is list:
            for proc in self.processors:
                arrays, reports = proc(arrays, reports)
            return arrays, reports
        elif type(self.processors) is ProcessorsGraph:
            self.processors.set_worker_id(reports["worker_id"])
            return self.processors.fit(arrays, reports)
        else:
            raise ValueError(f"Processors {self.processors} is not a valid type.")

    def _make_report(self, reports: Any) -> ReportsDict:
        file_path = reports._source._file._file_path
        file_name = os.path.basename(file_path)
        start, stop = reports._tree_entry_start, reports._tree_entry_stop

        reports = {
            "name": self.name,
            "worker_id": self.iterators_df.iloc[self.current_iterator_idx]["worker_id"],
            "file_path": file_path,
            "file": file_name,
            "start": start,
            "stop": stop,
        }

        if self.root_files_desc_dct is not None:
            base_root_file = file_name.replace(".tree.root", "").replace(".tree_metadata.root", "")
            desc = self.root_files_desc_dct.get(base_root_file)
            if desc is None:
                desc = self.root_files_desc_dct.get(file_name)

            if desc is None:
                logging.warning(
                    f"No file description found for {file_name!r} (tried keys {base_root_file!r} and "
                    f"{file_name!r}): skipping description merge for this batch."
                )
                desc = {}
            reports = reports | desc

        return reports

    def close(self) -> None:
        tree = getattr(self, "tree", None)
        if tree is not None:
            try:
                tree.close()
            except Exception:  # noqa: BLE001 - best-effort handle release
                pass

            self.tree = None

        self._current_file = None

    def __del__(self) -> None:
        self.close()

    def __iter__(self) -> RootLoaderIterator:
        return self

    def __next__(self) -> tuple[ak.Array, ReportsDict] | dict[str, Any]:
        if len(self.iterators_df) == 0:
            raise StopIteration

        if self.current_iterator_idx >= len(self.iterators_df):
            self.close()
            raise StopIteration

        try:
            if self.current_df_idx == self.current_iterator_idx:
                self._iterate_df()

            if self.iterator is None:
                raise RuntimeError("Iterator is not initialized.")

            arrays, reports = next(self.iterator)

        except StopIteration:
            # do not close here: the next row may reuse this same file handle
            # (_make_uproot_iterator closes it only when the file actually changes)
            self.current_iterator_idx += 1

            if self.current_iterator_idx == len(self.iterators_df):
                self.close()
                raise StopIteration

            if self.current_df_idx == self.current_iterator_idx:
                self._iterate_df()

            if self.iterator is None:
                raise RuntimeError("Iterator is not initialized.")

            arrays, reports = next(self.iterator)

        reports = self._make_report(reports)

        processors_return = self._run_processors(arrays, reports)

        return processors_return


class PartitionedRootLoaderIterator:
    def __init__(
        self,
        name: str,
        iterators_df: pd.DataFrame,
        partitioned_config: PartitionedRootConfig,
        processors: RootProcessorsType | None = None,
        filter_name: Callable[[str], bool] | None = None,
        root_files_desc_dct: dict[str, dict[str, Any]] | None = None,
        cache_factor: float = 1.0,
        shuffle_seed: int | None = None,
    ) -> None:
        self.name = name
        self.iterators_df = iterators_df
        self.processors = processors
        self.filter_name = filter_name
        self.root_files_desc_dct = root_files_desc_dct
        self.partitioned_config = partitioned_config
        self.cache_factor = cache_factor

        # equalized partitions must share one chunk permutation, so a missing seed is drawn once here
        if (
            shuffle_seed is None
            and partitioned_config.equalize_partition_chunks
            and partitioned_config.shuffle_partitions
        ):
            shuffle_seed = int(np.random.default_rng().integers(2**32))

        self._shuffle_seed = shuffle_seed
        self._rng: np.random.Generator | None = (
            np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
        )

        available_partitions = self.iterators_df["partition"].dropna().unique().tolist()

        self._partition_chunk_counts: dict[str, int] = {
            p: self._count_partition_chunks(p) for p in available_partitions
        }
        self._sub_iterators: dict[str, RootLoaderIterator] = {
            p: self._make_sub_iterator(p) for p in available_partitions
        }
        self._yielded_counts: dict[str, int] = {p: 0 for p in available_partitions}
        self._yielded_events: dict[str, int] = {p: 0 for p in available_partitions}
        self._dropped_partial_events: int = 0

        if available_partitions:
            self._longest_partition: str | None = max(
                self._partition_chunk_counts, key=lambda p: self._partition_chunk_counts[p]
            )
        else:
            self._longest_partition = None

        self._partition_order: list[str] = list(available_partitions)
        self._exhausted: set[str] = set()

        self._current_partition_idx: int = 0

        self._buffer_arrays: ak.Array | None = None
        self._buffer_reports: list[dict[str, ReportsDict]] = []

    @staticmethod
    def _row_chunk_sizes(start: Any, stop: Any, step_size: Any) -> list[int]:
        """Event sizes of the uproot steps a single df row yields (full steps + remainder)."""
        n = int(stop) - int(start)
        if n <= 0:
            return []
        step = int(step_size) if int(step_size) > 0 else n
        full, rem = divmod(n, step)
        sizes = [step] * full
        if rem:
            sizes.append(rem)
        return sizes

    def _count_partition_chunks(self, partition_name: str) -> int:
        partition_df = self.iterators_df[self.iterators_df["partition"] == partition_name]
        return int(
            sum(len(self._row_chunk_sizes(r["start"], r["stop"], r["step_size"])) for _, r in partition_df.iterrows())
        )

    def _chunk_order(self, count: int) -> np.ndarray | None:
        """Row order for one partition's chunks, or `None` to read them as they come."""
        if not self.partitioned_config.shuffle_partitions:
            return None

        if self.partitioned_config.equalize_partition_chunks:
            return np.random.default_rng(self._shuffle_seed).permutation(count)

        if self._rng is not None:
            return self._rng.permutation(count)

        return np.random.permutation(count)

    def _make_sub_iterator(self, partition_name: str) -> RootLoaderIterator:
        partition_df = self.iterators_df[self.iterators_df["partition"] == partition_name]

        order = self._chunk_order(len(partition_df))
        if order is not None:
            partition_df = partition_df.iloc[order].reset_index(drop=True)
        else:
            partition_df = partition_df.reset_index(drop=True)

        return RootLoaderIterator(
            self.name,
            partition_df,
            processors=self.processors,
            filter_name=self.filter_name,
            root_files_desc_dct=self.root_files_desc_dct,
            cache_factor=self.cache_factor,
        )

    def __iter__(self) -> PartitionedRootLoaderIterator:
        return self

    def close(self) -> None:
        for sub in getattr(self, "_sub_iterators", {}).values():
            sub.close()

    def __del__(self) -> None:
        self.close()

    def _next_concat_round(self) -> tuple[ak.Array, dict[str, ReportsDict]]:
        if not self._partition_order:
            raise StopIteration

        if (
            self.partitioned_config.partition_mode == "max_size_cycle"
            and self._longest_partition is not None
            and self._yielded_counts[self._longest_partition] >= self._partition_chunk_counts[self._longest_partition]
        ):
            raise StopIteration

        arrays_list: list[ak.Array] = []
        reports_dct: dict[str, ReportsDict] = {}
        first_partition: str | None = None

        for partition in self._partition_order:
            if partition in self._exhausted:
                continue

            try:
                result = next(self._sub_iterators[partition])
            except StopIteration:
                if self.partitioned_config.partition_mode == "min_size":
                    raise StopIteration

                if self.partitioned_config.partition_mode == "max_size":
                    self._exhausted.add(partition)
                    continue

                self._sub_iterators[partition] = self._make_sub_iterator(partition)
                result = next(self._sub_iterators[partition])

            if isinstance(result, tuple):
                arrays, reports = result
            elif isinstance(result, dict):
                leaf_payloads = [v for v in result.values() if isinstance(v, dict) and "arrays" in v]
                if len(leaf_payloads) != 1:
                    raise TypeError(
                        "PartitionedRootLoaderIterator expects exactly one leaf node with `arrays`. "
                        f"Got {len(leaf_payloads)} for partition {partition!r}."
                    )
                arrays = leaf_payloads[0]["arrays"]
                reports = result.get("metadata", {})
            else:
                raise TypeError(f"Sub-iterator returned unsupported type {type(result).__name__} for {partition!r}.")

            # ak.concatenate over mismatched records silently builds a UnionArray
            if first_partition is None:
                first_partition = partition
            elif set(arrays.fields) != set(arrays_list[0].fields):
                differ = sorted(set(arrays.fields) ^ set(arrays_list[0].fields))
                raise RuntimeError(
                    f"Partition {partition!r} does not carry the same fields as {first_partition!r}, they differ by "
                    f"{differ}. Add or drop these fields in a processor so every partition yields the same record."
                )

            arrays_list.append(arrays)
            reports_dct[partition] = reports
            self._yielded_counts[partition] += 1
            self._yielded_events[partition] += len(arrays)

        if not arrays_list:
            raise StopIteration

        concatenated = ak.concatenate(arrays_list, axis=0)
        return concatenated, reports_dct

    def __next__(self) -> tuple[ak.Array, dict[str, ReportsDict]]:
        partition_batch_size = self.partitioned_config.partition_batch_size

        if partition_batch_size is None:
            try:
                out_arrays, no_batch_out_reports = self._next_concat_round()
            except StopIteration:
                self.close()
                raise StopIteration

            return out_arrays, no_batch_out_reports

        while self._buffer_arrays is None or len(self._buffer_arrays) < partition_batch_size:
            try:
                arrays, reports_dct = self._next_concat_round()
            except StopIteration:
                break

            if self.partitioned_config.shuffle_batch_partitions:
                if self._rng is not None:
                    indices = self._rng.permutation(len(arrays))
                else:
                    indices = np.random.permutation(len(arrays))
                arrays = arrays[indices]

            if self._buffer_arrays is None:
                self._buffer_arrays = arrays
            else:
                self._buffer_arrays = ak.concatenate([self._buffer_arrays, arrays], axis=0)

            self._buffer_reports.append(reports_dct)

        if self._buffer_arrays is None or len(self._buffer_arrays) == 0:
            self.close()
            raise StopIteration

        if self.partitioned_config.partition_drop_last_batch and len(self._buffer_arrays) < partition_batch_size:
            self._dropped_partial_events += len(self._buffer_arrays)
            self._buffer_arrays = None
            self._buffer_reports = []
            self.close()
            raise StopIteration

        take = min(partition_batch_size, len(self._buffer_arrays))

        out_arrays = self._buffer_arrays[:take]
        self._buffer_arrays = self._buffer_arrays[take:] if take < len(self._buffer_arrays) else None

        out_reports = self._buffer_reports
        self._buffer_reports = []

        # collapse list of step-reports into a single report (carry the latest step's metadata)
        merged_report = out_reports[-1] if out_reports else {}

        return out_arrays, merged_report


class RootIterableDataset(IterableDataset):
    def __init__(
        self,
        name: str,
        worker_iterators_df: pd.DataFrame,
        processors: RootProcessorsType | None = None,
        filter_name: Callable[[str], bool] | None = None,
        root_files_desc_dct: dict[str, dict[str, Any]] | None = None,
        partitioned_config: PartitionedRootConfig | None = None,
        cache_factor: float = 1.0,
        base_seed: int | None = None,
    ) -> None:
        self.name = name
        self.worker_iterators_df = worker_iterators_df
        self.processors = processors
        self.filter_name = filter_name
        self.root_files_desc_dct = root_files_desc_dct
        self.partitioned_config = partitioned_config
        self.cache_factor = cache_factor
        self.base_seed = base_seed

        # shuffle epoch lives in shared memory
        self._epoch_shared = torch.zeros((), dtype=torch.long).share_memory_()
        self._epoch_is_external = torch.zeros((), dtype=torch.bool).share_memory_()
        self._epoch_counter: int = 0

    def set_epoch(self, epoch: int) -> None:
        """Pin the shuffle epoch for the next iteration (reaches persistent workers)."""
        self._epoch_shared.fill_(int(epoch))
        self._epoch_is_external.fill_(True)

    def _resolve_epoch(self) -> int:
        if bool(self._epoch_is_external.item()):
            return int(self._epoch_shared.item())

        epoch = self._epoch_counter
        self._epoch_counter += 1
        return epoch

    def _shuffle_seed(self, worker_id: int, epoch: int) -> int:
        rank, _ = resolve_ddp_context()
        base = self.base_seed if self.base_seed is not None else int(torch.initial_seed())
        mixed = (int(base) ^ (worker_id * 1_000_003) ^ (epoch * 1_000_033) ^ (rank * 1_000_039)) & 0xFFFF_FFFF
        return int(mixed)

    def __iter__(self) -> RootLoaderIterator | PartitionedRootLoaderIterator:
        worker_info = torch.utils.data.get_worker_info()

        if worker_info is None:
            worker_id = 0
            processors = copy.deepcopy(self.processors) if self.processors is not None else None
        else:
            worker_id = worker_info.id
            processors = self.processors  # already a per-worker pickled copy

        iterators_df = self.worker_iterators_df[self.worker_iterators_df["worker_id"] == worker_id].copy()

        shuffle_chunks = self.partitioned_config is not None and getattr(
            self.partitioned_config, "shuffle_partitions", False
        )
        shuffle_rows = self.partitioned_config is not None and getattr(
            self.partitioned_config, "shuffle_batch_partitions", False
        )

        partition_shuffle_seed: int | None = None
        if shuffle_chunks or shuffle_rows:
            partition_shuffle_seed = self._shuffle_seed(worker_id, self._resolve_epoch())

        if self.partitioned_config is None:
            return RootLoaderIterator(
                self.name,
                iterators_df,
                processors=processors,
                filter_name=self.filter_name,
                root_files_desc_dct=self.root_files_desc_dct,
                cache_factor=self.cache_factor,
            )

        return PartitionedRootLoaderIterator(
            self.name,
            iterators_df,
            partitioned_config=self.partitioned_config,
            processors=processors,
            filter_name=self.filter_name,
            root_files_desc_dct=self.root_files_desc_dct,
            cache_factor=self.cache_factor,
            shuffle_seed=partition_shuffle_seed,
        )


@dataclass
class PartitionedRootConfig:
    """Configurations that switch `get_root_dataloader` to the partitioned path.

    Fields
    ------
    partitions : dict[str, list[str]] | int | None
        Optional specification of how to group files into partitions. Either a
        dictionary whose keys are partition names and values are lists of regex
        patterns matched against file basenames, or an int N that splits all
        files into N roughly equal partitions (named "partition_0", ..., "partition_{N-1}").
        If None, each file is treated as its own partition.
    partition_mode : "min_size" | "max_size" | "max_size_cycle", default "max_size_cycle"
        Strategy for iterating over partitions:
          - "min_size": Stop iteration when the smallest partition is exhausted.
          - "max_size": Continue iterating until the largest partition is exhausted,
            skipping exhausted partitions.
          - "max_size_cycle": Like "max_size", but when a partition is exhausted,
            restart it from the beginning until the largest partition is exhausted.
            This can help balance iteration when partitions have different sizes.
    shuffle_partitions : bool, default True
        Whether to shuffle the order of partitions at the start of each new cycle
        (only relevant for "max_size_cycle" mode).
    partition_batch_size : int | None, default None
        If specified, after concatenating data from all partitions for a batch,
        split it into smaller batches of this size. If None, do not split and yield
        the entire concatenated batch at once.
    shuffle_batch_partitions : bool, default False
        Whether to shuffle the data across partitions within each batch after concatenation.
        Only relevant if `partition_batch_size` is specified.
    shuffle_batch_partitions_in_eval : bool, default False
        Whether `shuffle_batch_partitions` also applies to val and test.
        `LightningCombinedSourcesDataModule` turns the shuffle off outside training by default, which
        leaves every evaluation batch holding one partition at a time.
    partition_drop_last_batch : bool, default False
        Whether to drop the last batch if it is smaller than the specified batch size.
    equalize_partition_chunks : bool, default False
        If True, split every partition into exactly the same number of chunks
        (`target = max(max(1, min_events // max(step_size, 1)), max_files_in_any_partition,
        num_workers)`, capped at the smallest partition's event count) and assign
        chunks to workers with a per-partition round robin, so within every (rank, worker)
        slice all partitions have equal chunk counts. Requires
        `partition_mode='max_size'` (raises otherwise): every partition then
        exhausts on the same round, so every batch contains every class for the
        entire epoch with no imbalanced tail and no event repetition. Chunks are
        walked in size rank rather than file order, so a round takes a slice of
        the same relative size from each partition instead of pairing one
        partition's small file against another's full one - without that a single
        round can be almost entirely one class. Chunk event
        counts stay proportional to each partition's natural size, so per-batch
        class proportions match the natural distribution - a loss-side
        `class_weights` term then compensates correctly. The other two
        `partition_mode` values are rejected because equalization neutralizes
        their distinguishing behavior (with equal counts cycling never triggers
        and min_size never stops early - all three modes become identical). Only
        used on the `step_size_split=True` path.
    """

    partitions: int | dict[str, list[str]] | None
    partition_mode: Literal["min_size", "max_size", "max_size_cycle"] = "max_size_cycle"
    shuffle_partitions: bool = True
    partition_batch_size: int | None = None
    shuffle_batch_partitions: bool = False
    shuffle_batch_partitions_in_eval: bool = False
    partition_drop_last_batch: bool = False
    equalize_partition_chunks: bool = False

    def __post_init__(self) -> None:
        valid_modes = ("min_size", "max_size", "max_size_cycle")
        if self.partition_mode not in valid_modes:
            raise ValueError(f"Invalid partition_mode {self.partition_mode!r}! Expected one of {valid_modes}.")

        if self.equalize_partition_chunks and self.partition_mode != "max_size":
            raise ValueError(
                f"equalize_partition_chunks=True requires partition_mode='max_size', got {self.partition_mode!r}."
            )

    def resolve_partitions(self, files: list[str]) -> dict[str, list[str]]:
        if not files:
            return {}

        # user provided explicit partitioning
        if isinstance(self.partitions, dict):
            return self.partitions

        partitions: dict[str, list[str]] = {}

        # each file is its own partition
        if self.partitions is None:
            for i, f in enumerate(files):
                partitions[f"partition_{i}"] = [f"^{re.escape(os.path.basename(f))}$"]
            return partitions

        # user provided number of partitions, need to split files into that many groups
        num_partitions = self.partitions
        if num_partitions <= 0:
            raise ValueError(f"Number of partitions must be positive, got {num_partitions}!")

        num_partitions = min(num_partitions, len(files))
        file_groups = np.array_split(np.asarray(files), num_partitions)

        for i, group in enumerate(file_groups):
            if len(group) == 0:
                continue
            partitions[f"partition_{i}"] = [f"^{re.escape(os.path.basename(f))}$" for f in group]

        return partitions


def get_root_dataloader(
    name: str,
    files: list[str],
    key: str,
    step_size: int,
    num_workers: int,
    processors: RootProcessorsType | None = None,
    filter_name: Callable[[str], bool] | None = None,
    root_files_desc_dct: dict[str, dict[str, Any]] | None = None,
    file_entry_ranges: dict[str, tuple[int, int]] | None = None,
    step_size_split: bool = False,
    partitioned_config: PartitionedRootConfig | None = None,
    collate_config: CollateConfig | None = None,
    cache_factor: float = 1.0,
    dataloader_kwargs: dict[str, Any] | None = None,
) -> tuple[DataLoader, int, pd.DataFrame] | None:
    """Create a PyTorch DataLoader for reading ROOT files with parallel processing.

    This function sets up an efficient data loading pipeline for ROOT files using
    uproot iterators and PyTorch's DataLoader. It automatically distributes the
    workload across multiple workers, handles file splitting, and supports custom
    data processing pipelines.

    Parameters
    ----------
    name : str
        Name identifier for the dataset. Used for logging and identification in
        metadata reports.
    files : list of str
        List of ROOT file paths to load. Files must exist and end with '.root'.
    key : str
        Name of the TTree within the ROOT files to read (e.g., 'Events', 'Tree').
    step_size : int
        Number of entries to load per iteration batch. Larger values use more
        memory but may be more efficient. This is the chunk size for uproot's
        iterate() method.
    num_workers : int
        Number of parallel worker processes for data loading. Use -1 to
        automatically use all available CPU cores, 0 for single-threaded mode
        (useful for debugging), or a positive integer for a specific number of
        workers.
    processors : list of callable or ProcessorsGraph, optional
        Data processing pipeline to apply to each batch. Can be either:
        - A list of functions with signature: (ak.Array, dict) -> (ak.Array, dict)
        - A ProcessorsGraph object for more complex processing workflows
        Default is None (no processing).
    filter_name : callable, optional
        Function to filter which branches/columns to load from the ROOT file.
        Signature: (str) -> bool. Should return True to include a branch.
        Default is None (load all branches).
    root_files_desc_dct : dict, optional
        Dictionary mapping base file names (without extensions) to metadata
        dictionaries. This metadata is merged into the reports for each batch.
        Useful for storing per-file metadata. Default is None.
    file_entry_ranges : dict[str, tuple[int, int]], optional
        Dictionary mapping file paths to (start, stop) entry ranges to load only
        specific portions of files. Ranges are inclusive of start, exclusive of
        stop (Python slice convention). Files not in this dictionary will be
        loaded entirely. Example: {"file1.root": (0, 1000), "file2.root": (500, 1500)}
        Default is None (load entire files).
    step_size_split : bool, optional
        If True, splits files into chunks of size step_size regardless of worker
        distribution. This can lead to better event balancing.
    partitioned_config : PartitionedRootConfig, optional
        When provided, switches to `PartitionedRootLoaderIterator` for grouped
        iteration over file partitions.
    collate_config : CollateConfig, optional
        Configuration for the collate function used in the DataLoader. If None,
        no custom collate function is used and DataLoader defaults are applied.
        Used when partitioned_config is provided to specify how to collate batches.
    cache_factor : float, optional
        Factor to determine the size of uproot's object and array caches. A value
        of 1.0 means 100 objects and 100 MB for arrays. A value of 0 disables caching.
    dataloader_kwargs : dict, optional
        Additional keyword arguments to pass to PyTorch's DataLoader constructor.
        Common options include 'prefetch_factor', etc.
        Default is None (use DataLoader defaults).

    Returns
    -------
    dataloader : torch.utils.data.DataLoader
        Configured PyTorch DataLoader that yields batches of (arrays, metadata)
        tuples or ProcessorsGraph objects (if processors are used).
    total_num_entries : int
        Total number of entries across all files (within specified ranges if
        file_entry_ranges is provided).
    worker_iterators_df : pd.DataFrame
        DataFrame describing the work distribution across workers. Columns include:
        - 'worker_id': Worker process identifier
        - 'file': Full file path with key
        - 'start': Starting entry index
        - 'stop': Stopping entry index
        - 'step_size': Chunk size for this file segment
        - 'partition': Partition name if partitions are used, else None

    Notes
    -----
    - The function uses ProcessPoolExecutor for parallel file metadata extraction
      during initialization, which can take some time for large file sets.
    - Files with zero entries (or zero entries in the specified range) are
      automatically skipped with a warning.
    - When num_workers=0, the DataLoader runs in single-threaded mode.
    - The `persistent_workers` flag is passed through from `dataloader_kwargs`;
      it is stripped automatically only when `num_workers=0` (PyTorch rejects
      `persistent_workers=True` without workers).

    """
    if step_size <= 0:
        raise ValueError(f"step_size must be a positive integer, got {step_size}.")

    partitions = partitioned_config.resolve_partitions(files) if partitioned_config is not None else None

    collate_fn = collate_config.resolved_collate_fn() if collate_config is not None else None

    if filter_name is None and collate_config is not None:
        filter_name = collate_config.make_filter_fn()

    if partitioned_config is not None and collate_fn is None:
        raise ValueError("Collate function must be provided in collate_config when using partitioned_config!")

    _, world_size = resolve_ddp_context()

    if world_size > 1 and partitioned_config is None:
        raise RuntimeError(f"ROOT dataset {name!r}: non-partitioned ROOT is not supported under DDP!")

    num_workers = resolve_num_workers(num_workers, world_size=world_size)

    if num_workers == 0:
        single_threaded = True
        num_workers = 1
    else:
        single_threaded = False

    if partitioned_config is not None:
        equalize_partition_chunks = partitioned_config.equalize_partition_chunks
    else:
        equalize_partition_chunks = False

    df_maker = UprootIteratorsDfMaker(
        name,
        files,
        key,
        step_size,
        num_workers,
        file_entry_ranges=file_entry_ranges,
        step_size_split=step_size_split,
        partitions=partitions,
        equalize_partition_chunks=equalize_partition_chunks,
    )
    worker_iterators_df = df_maker.make()

    if len(worker_iterators_df) == 0:
        logging.warning(f"No valid ROOT files with entries found for dataset {name}. Returning None.")
        return None

    total_num_entries = df_maker.total_num_entries

    root_iterable_dataset = RootIterableDataset(
        name,
        worker_iterators_df,
        processors=processors,
        filter_name=filter_name,
        root_files_desc_dct=root_files_desc_dct,
        partitioned_config=partitioned_config,
        cache_factor=cache_factor,
    )

    dataloader_kwargs = dict(dataloader_kwargs) if dataloader_kwargs is not None else {}

    if single_threaded:
        num_workers = 0
        logging.info(f"Using single-threaded DataLoader, setting num_workers to {num_workers}.")

    if num_workers == 0:
        dataloader_kwargs.pop("prefetch_factor", None)
        dataloader_kwargs.pop("multiprocessing_context", None)
        dataloader_kwargs.pop("persistent_workers", None)
    else:
        dataloader_kwargs.setdefault("worker_init_fn", dataloader_worker_init_fn)

    if dataloader_kwargs:
        logging.info(f"DataLoader({name!r}) extra kwargs: {dataloader_kwargs}.")

    root_dataloader = DataLoader(
        root_iterable_dataset,
        batch_size=None,
        num_workers=num_workers,
        collate_fn=collate_fn,  # type: ignore[arg-type]
        **dataloader_kwargs,
    )

    return root_dataloader, total_num_entries, worker_iterators_df
