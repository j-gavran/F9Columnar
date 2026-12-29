from __future__ import annotations

import copy
import glob
import hashlib
import io
import logging
import math
import multiprocessing as mp
import os
import re
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Literal

import awkward as ak
import h5py
import numpy as np
import pandas as pd
import torch
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from torch.utils.data import DataLoader, IterableDataset, default_convert

from f9columnar.ml.collate import AwkwardCollate, CollateConfig, SharedSizes
from f9columnar.ml.imbalanced_sampler import ImbalancedSampler
from f9columnar.pipeline.planner import ChunkPlanner, DivideStrategy
from f9columnar.pipeline.processors import ProcessorsGraph
from f9columnar.pipeline.readers import ChunkReader, PileChunkReader
from f9columnar.pipeline.worker_batch import PackedBatch, WorkerCollate
from f9columnar.utils.helpers import (
    dataloader_worker_init_fn,
    get_file_size,
    resolve_ddp_context,
    resolve_num_workers,
)
from f9columnar.utils.loggers import get_progress
from f9columnar.utils.pile_helpers import get_pile_metadata

ReportsDict = dict[str, Any]
ProcessorsType = list[Callable[[ak.Array, ReportsDict], tuple[ak.Array, ReportsDict]]] | ProcessorsGraph


def _check_same_fields(name: str, arrays: ak.Array, reference: ak.Array) -> None:
    """Refuse to concatenate two records that do not carry the same fields."""
    if set(arrays.fields) == set(reference.fields):
        return None

    differ = sorted(set(arrays.fields) ^ set(reference.fields))
    raise RuntimeError(f"{name}: the records to concatenate differ by the field(s) {differ}.")


def _check_no_union(name: str, arrays: ak.Array) -> ak.Array:
    """Refuse a concatenated record that came out as a union."""
    array_type = str(arrays.type)
    if "union[" not in array_type:
        return arrays

    raise RuntimeError(f"{name}: concatenating built a UnionArray, one field has two layouts: {array_type}.")


@dataclass
class PartitionedConfig:
    """Configurations that switch the chunk dataloaders to the partitioned path.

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
        If `True`, the planner cuts each partition into the same number of chunks, and it gives the
        same number of chunks of each partition to each worker. Thus all the partitions come to an
        end together, and each batch contains all the classes for the full epoch. The planner puts
        the chunks in the sequence of their size, not in the sequence of the files. Thus a round
        takes a part of the same relative size from each partition. The number of entries of a chunk
        stays proportional to the size of its partition, and a `class_weights` term in the loss can
        correct the proportions of the classes. This option needs `partition_mode='max_size'`, and
        it is only for the `step_size_split=True` path. See `EqualPartitionChunks`.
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


@dataclass
class FileEntries:
    """The entry ranges of the files a plan is built from, files without entries left out."""

    entry_ranges_dct: dict[str, tuple[int, int]] = field(default_factory=dict)
    partition_dct: dict[str, str] = field(default_factory=dict)
    total_file_size: float = 0.0

    @property
    def total_num_entries(self) -> int:
        total = 0
        for start, stop in self.entry_ranges_dct.values():
            total += stop - start

        return total


def match_partition(file_name: str, partitions: dict[str, list[str]]) -> str | None:
    """The partition whose patterns match the basename or the parent directory of `file_name`."""
    file_base = os.path.basename(file_name)
    directory = os.path.basename(os.path.dirname(file_name))

    for partition_name, patterns in partitions.items():
        for pattern in patterns:
            if re.search(pattern, file_base) or re.search(pattern, directory):
                return partition_name

    return None


def _count_entries(reader: ChunkReader, files: list[str]) -> dict[str, int | None]:
    counts: dict[str, int | None] = {}
    for file_name in files:
        counts[file_name] = reader.num_entries(file_name)

    return counts


def prepare_file_entries(
    reader: ChunkReader,
    files: list[str],
    prepare_num_workers: int,
    file_entry_ranges: dict[str, tuple[int, int]] | None = None,
    partitions: dict[str, list[str]] | None = None,
) -> FileEntries:
    """Count the entries of every file with `reader`, in parallel, and apply `file_entry_ranges`."""
    for file_name in files:
        if not os.path.isfile(reader.file_path(file_name)):
            raise RuntimeError(f"File {file_name} does not exist.")

    kept = []
    partition_dct: dict[str, str] = {}
    for file_name in files:
        if partitions is None:
            kept.append(file_name)
            continue

        partition = match_partition(file_name, partitions)
        if partition is not None:
            kept.append(file_name)
            partition_dct[file_name] = partition

    dropped = len(files) - len(kept)
    if dropped > 0:
        logging.info(
            f"Dropped {dropped} of {len(files)} files that matched no partition pattern, preparing {len(kept)}."
        )

    counts: dict[str, int | None] = {}
    with get_progress(transient=True) as progress:
        task = progress.add_task("Counting file entries", total=len(kept))

        if prepare_num_workers <= 1 or len(kept) <= 1:
            for file_name in kept:
                counts[file_name] = reader.num_entries(file_name)
                progress.advance(task)
        else:
            try:
                pool_ctx: Any = mp.get_context("forkserver")
            except ValueError:  # forkserver unavailable on this platform
                pool_ctx = mp.get_context()

            with ProcessPoolExecutor(max_workers=prepare_num_workers, mp_context=pool_ctx) as executor:
                futures = []
                for job_idx in np.array_split(np.arange(len(kept)), prepare_num_workers):
                    futures.append(executor.submit(_count_entries, reader, [kept[i] for i in job_idx]))

                for future in as_completed(futures):
                    chunk_counts = future.result()
                    counts.update(chunk_counts)
                    progress.advance(task, len(chunk_counts))

    entries = FileEntries()
    for file_name in kept:
        total_entries = counts[file_name]
        if total_entries is None:
            continue

        start, stop = 0, total_entries
        if file_entry_ranges is not None and file_name in file_entry_ranges:
            start, stop = file_entry_ranges[file_name]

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

        if stop - start == 0:
            logging.warning(f"File {os.path.basename(file_name)} has zero entries. Skipping...")
            continue

        entries.entry_ranges_dct[file_name] = (start, stop)
        entries.total_file_size += get_file_size(reader.file_path(file_name))
        if file_name in partition_dct:
            entries.partition_dct[file_name] = partition_dct[file_name]

    return entries


def _log_dataset_summary(name: str, reader: ChunkReader, entries: FileEntries, divide_strategy: DivideStrategy) -> None:
    """Log the files, size and entry count of a dataset before it is read."""
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column(style="cyan bold", no_wrap=True)
    table.add_column(style="green", no_wrap=True)

    table.add_row("Name:", name)
    table.add_row("Reader:", reader.name)
    table.add_row("Divide strategy:", divide_strategy)
    table.add_row("Number of files:", str(len(entries.entry_ranges_dct)))
    table.add_row("Total size:", f"{entries.total_file_size:.3f} GB")
    table.add_row("Total number of entries:", f"{entries.total_num_entries:,}")

    panel = Panel.fit(table, title="[bold blue]Dataset Summary[/bold blue]", border_style="blue", padding=(1, 2))

    buffer = io.StringIO()
    console = Console(file=buffer, width=120, no_color=True)
    console.print(panel)

    logging.info(buffer.getvalue().strip())


class ChunkLoaderIterator:
    """Read the plan rows of one worker chunk by chunk and run the processors on each chunk.

    Parameters
    ----------
    shuffle_chunks : bool
        Read the plan rows of this worker in a random order.
    shuffle_batch : bool
        Shuffle the events of every chunk before it goes into the batch.
    batch_size : int or None
        Events per batch. `None` yields whatever a chunk holds.
    drop_last : bool
        Drop the final batch when it holds fewer than `batch_size` events.
    imbalanced_sampler : ImbalancedSampler or None
        Class resampling applied to every chunk before the processors run.
    shuffle_seed : int or None
        Seed of both shuffles, set per worker and epoch by `ChunkIterableDataset`.

    Attributes
    ----------
    position : dict[str, Any] or None
        Where the iterator is after its last item: the row and the entry range of the last chunk it
        read, the number of events of that chunk still in the buffer, and the shuffle state before
        that chunk. `resume` continues from it.
    """

    def __init__(
        self,
        name: str,
        iterators_df: pd.DataFrame,
        reader: ChunkReader,
        processors: ProcessorsType | None = None,
        files_desc_dct: dict[str, dict[str, Any]] | None = None,
        shuffle_chunks: bool = False,
        shuffle_batch: bool = False,
        batch_size: int | None = None,
        drop_last: bool = False,
        imbalanced_sampler: ImbalancedSampler | None = None,
        shuffle_seed: int | None = None,
    ) -> None:
        self.name = name
        self._rng = np.random.default_rng(shuffle_seed)

        if shuffle_chunks:
            iterators_df = iterators_df.iloc[self._rng.permutation(len(iterators_df))]

        self.iterators_df = iterators_df.reset_index(drop=True)
        # every iterator owns its file handle, readers never copy open handles
        self.reader = copy.copy(reader)
        self.processors = processors
        self.files_desc_dct = files_desc_dct

        self.shuffle_chunks = shuffle_chunks
        self.shuffle_batch = shuffle_batch
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.imbalanced_sampler = imbalanced_sampler

        self._row_idx = 0
        self._chunks: Iterator[tuple[ak.Array, int, int]] | None = None
        self._current_file: str | None = None
        # the first entry of the next row to open, `resume` sets it
        self._resume_start: int | None = None

        self._buffer_arrays: ak.Array | None = None
        self._buffer_reports: list[ReportsDict] = []

        # the last chunk read: its row, its entry range and the shuffle state before its event shuffle
        self._chunk_row = 0
        self._chunk_range = (0, 0)
        self._chunk_rng_state: Mapping[str, Any] | None = None

        self.position: dict[str, Any] | None = None

    def _make_report(self, start: int, stop: int) -> ReportsDict:
        row = self.iterators_df.iloc[self._row_idx]
        file_path = self.reader.file_path(str(row["file"]))
        file_name = os.path.basename(file_path)

        reports: ReportsDict = {
            "name": self.name,
            "worker_id": row["worker_id"],
            "file_path": file_path,
            "file": file_name,
            "start": start,
            "stop": stop,
            "step_size": int(row["step_size"]),
        }
        reports |= self.reader.report_extras(str(row["file"]))

        if self.files_desc_dct is not None:
            base_file = file_name.replace(".tree.root", "").replace(".tree_metadata.root", "")
            desc = self.files_desc_dct.get(base_file)
            if desc is None:
                desc = self.files_desc_dct.get(file_name)

            if desc is None:
                logging.warning(f"No file description found for {file_name!r}.")
                desc = {}

            reports = reports | desc

        return reports

    def _transform_chunk(self, arrays: ak.Array) -> ak.Array:
        """Resample the classes of one chunk, so every batch of a training epoch is balanced."""
        if self.imbalanced_sampler is None or len(arrays) == 0:
            return arrays

        label_field = self.imbalanced_sampler.label_field
        if label_field not in arrays.fields:
            raise RuntimeError(f"{self.name}: no label field {label_field!r} to sample in {sorted(arrays.fields)}.")

        labels = ak.to_numpy(arrays[label_field])
        self.imbalanced_sampler.fit(np.zeros((len(labels), 1), dtype=np.uint8), labels)

        return arrays[self.imbalanced_sampler.sample_indices()]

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

    def _open_row(self) -> None:
        row = self.iterators_df.iloc[self._row_idx]
        locator = str(row["file"])

        if locator != self._current_file:
            self.reader.close()
            self.reader.open(locator)
            self._current_file = locator

        start = int(row["start"]) if self._resume_start is None else self._resume_start
        self._resume_start = None

        self._chunks = self.reader.iter_chunks(start, int(row["stop"]), int(row["step_size"]))

    def _next_chunk(self) -> tuple[ak.Array, ReportsDict] | dict[str, Any]:
        """The next chunk of this worker, as the processors returned it."""
        while True:
            if self._row_idx >= len(self.iterators_df):
                self.close()
                raise StopIteration

            if self._chunks is None:
                self._open_row()

            try:
                arrays, start, stop = next(self._chunks)  # type: ignore[arg-type]
            except StopIteration:
                self._chunks = None
                self._row_idx += 1
                continue

            self._chunk_row = self._row_idx
            self._chunk_range = (start, stop)

            return self._run_processors(self._transform_chunk(arrays), self._make_report(start, stop))

    def _next_chunk_arrays(self) -> tuple[ak.Array, ReportsDict]:
        """The next chunk as `(arrays, reports)`, whatever shape the processors returned it in."""
        result = self._next_chunk()

        if isinstance(result, tuple):
            return result

        if isinstance(result, dict):
            leaf_payloads = [value for value in result.values() if isinstance(value, dict) and "arrays" in value]
            if len(leaf_payloads) != 1:
                raise TypeError(f"{self.name}: batching expects exactly one leaf node.")

            return leaf_payloads[0]["arrays"], result.get("metadata", {})

        raise TypeError(f"{self.name}: the processors returned an unsupported type {type(result).__name__}.")

    def _next_buffer_chunk(self) -> tuple[ak.Array, ReportsDict]:
        """The next chunk for the buffer, its events in a random order with `shuffle_batch`."""
        arrays, reports = self._next_chunk_arrays()

        if self.shuffle_batch:
            # `resume` gives the chunk the same order again from this state
            self._chunk_rng_state = self._rng.bit_generator.state
            if len(arrays) > 0:
                arrays = arrays[self._rng.permutation(len(arrays))]

        return arrays, reports

    def _fill_buffer(self) -> None:
        """Read chunks until the buffer holds a full batch or the worker runs out of rows."""
        while self._buffer_arrays is None or len(self._buffer_arrays) < int(self.batch_size or 0):
            try:
                arrays, reports = self._next_buffer_chunk()
            except StopIteration:
                break

            if self._buffer_arrays is None:
                self._buffer_arrays = arrays
            else:
                _check_same_fields(self.name, arrays, self._buffer_arrays)
                self._buffer_arrays = _check_no_union(self.name, ak.concatenate([self._buffer_arrays, arrays], axis=0))

            self._buffer_reports.append(reports)

    def _make_position(self, leftover: int) -> dict[str, Any]:
        return {
            "row": self._chunk_row,
            "start": self._chunk_range[0],
            "stop": self._chunk_range[1],
            "leftover": leftover,
            "rng": self._chunk_rng_state,
        }

    def resume(self, position: dict[str, Any]) -> None:
        """Continue after the item that left an iterator at `position`.

        The plan, the shuffle seed and the processors must be the same as in that iterator. The
        iterator does not read the chunks before the last chunk of `position`. It reads that chunk
        again and keeps its leftover events in the buffer. With an imbalanced sampler, that chunk
        gets a new random sample.
        """
        self._row_idx = int(position["row"])
        self.position = position

        if self.batch_size is None:
            # one chunk is one item, the next item is the next chunk
            self._resume_start = int(position["stop"])
            return None

        self._resume_start = int(position["start"])
        if position["rng"] is not None:
            self._rng.bit_generator.state = position["rng"]

        arrays, _ = self._next_buffer_chunk()

        leftover = int(position["leftover"])
        if leftover > 0:
            self._buffer_arrays = ak.to_packed(arrays[len(arrays) - leftover :])

    def __next__(self) -> tuple[ak.Array, ReportsDict] | dict[str, Any]:
        if self.batch_size is None:
            result = self._next_chunk()
            self.position = self._make_position(0)
            return result

        self._fill_buffer()

        if self._buffer_arrays is None or len(self._buffer_arrays) == 0:
            self.close()
            raise StopIteration

        if self.drop_last and len(self._buffer_arrays) < self.batch_size:
            self.close()
            raise StopIteration

        take = min(self.batch_size, len(self._buffer_arrays))

        out_arrays = self._buffer_arrays[:take]

        if take < len(self._buffer_arrays):
            # pack, so that the leftover does not keep the dead content of the buffer it was cut from
            self._buffer_arrays = ak.to_packed(self._buffer_arrays[take:])
        else:
            self._buffer_arrays = None

        # a batch spans several chunks, carry the report of the last one
        reports = self._buffer_reports[-1] if self._buffer_reports else {}
        self._buffer_reports = []

        # the leftover is the end of the last chunk read, `resume` reads that chunk again
        self.position = self._make_position(0 if self._buffer_arrays is None else len(self._buffer_arrays))

        return out_arrays, reports

    def __iter__(self) -> ChunkLoaderIterator:
        return self

    def close(self) -> None:
        self.reader.close()
        self._chunks = None
        self._current_file = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001, S110
            pass


class PartitionedChunkLoaderIterator:
    def __init__(
        self,
        name: str,
        iterators_df: pd.DataFrame,
        partitioned_config: PartitionedConfig,
        reader: ChunkReader,
        processors: ProcessorsType | None = None,
        files_desc_dct: dict[str, dict[str, Any]] | None = None,
        shuffle_seed: int | None = None,
    ) -> None:
        self.name = name
        self.iterators_df = iterators_df
        self.reader = reader
        self.processors = processors
        self.files_desc_dct = files_desc_dct
        self.partitioned_config = partitioned_config

        # equalized partitions must share one chunk permutation, so a missing seed is drawn once here
        if (
            shuffle_seed is None
            and partitioned_config.equalize_partition_chunks
            and partitioned_config.shuffle_partitions
        ):
            shuffle_seed = int(np.random.default_rng().integers(2**32))

        self._shuffle_seed = shuffle_seed

        self._rng: np.random.Generator | None = None
        if shuffle_seed is not None:
            self._rng = np.random.default_rng(shuffle_seed)

        available_partitions = self.iterators_df["partition"].dropna().unique().tolist()

        self._partition_chunk_counts: dict[str, int] = {}
        self._sub_iterators: dict[str, ChunkLoaderIterator] = {}
        self._yielded_counts: dict[str, int] = {}
        self._yielded_events: dict[str, int] = {}

        for partition in available_partitions:
            self._partition_chunk_counts[partition] = self._count_partition_chunks(partition)
            self._sub_iterators[partition] = self._make_sub_iterator(partition)
            self._yielded_counts[partition] = 0
            self._yielded_events[partition] = 0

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

        # the number of items given, `resume` reads as many again
        self._items = 0
        self.position: dict[str, Any] | None = None

    @staticmethod
    def _row_chunk_sizes(start: Any, stop: Any, step_size: Any) -> list[int]:
        """Event sizes of the steps a single df row yields (full steps + remainder)."""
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

        count = 0
        for _, row in partition_df.iterrows():
            count += len(self._row_chunk_sizes(row["start"], row["stop"], row["step_size"]))

        return count

    def _chunk_order(self, count: int) -> np.ndarray | None:
        """Row order for one partition's chunks, or `None` to read them as they come."""
        if not self.partitioned_config.shuffle_partitions:
            return None

        if self.partitioned_config.equalize_partition_chunks:
            return np.random.default_rng(self._shuffle_seed).permutation(count)

        if self._rng is not None:
            return self._rng.permutation(count)

        return np.random.permutation(count)

    def _make_sub_iterator(self, partition_name: str) -> ChunkLoaderIterator:
        partition_df = self.iterators_df[self.iterators_df["partition"] == partition_name]

        order = self._chunk_order(len(partition_df))
        if order is not None:
            partition_df = partition_df.iloc[order].reset_index(drop=True)
        else:
            partition_df = partition_df.reset_index(drop=True)

        return self._new_sub_iterator(partition_df)

    def _new_sub_iterator(self, partition_df: pd.DataFrame) -> ChunkLoaderIterator:
        return ChunkLoaderIterator(
            self.name,
            partition_df,
            self.reader,
            processors=self.processors,
            files_desc_dct=self.files_desc_dct,
        )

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
                    raise TypeError(f"{self.name}: batching expects exactly one leaf node.")

                arrays = leaf_payloads[0]["arrays"]
                reports = result.get("metadata", {})
            else:
                raise TypeError(f"Sub-iterator returned unsupported type {type(result).__name__} for {partition!r}.")

            if arrays_list:
                _check_same_fields(self.name, arrays, arrays_list[0])

            arrays_list.append(arrays)
            reports_dct[partition] = reports
            self._yielded_counts[partition] += 1
            self._yielded_events[partition] += len(arrays)

        if not arrays_list:
            raise StopIteration

        concatenated = _check_no_union(self.name, ak.concatenate(arrays_list, axis=0))

        return concatenated, reports_dct

    def resume(self, position: dict[str, Any]) -> None:
        """Continue after the item that left an iterator at `position`.

        The partitions cannot skip their chunks, so the iterator reads the items before `position` again
        and drops them.
        """
        for _ in range(int(position["items"])):
            try:
                next(self)
            except StopIteration:
                return None

    def __next__(self) -> tuple[ak.Array, dict[str, ReportsDict]]:
        item = self._next_item()

        self._items += 1
        self.position = {"items": self._items}

        return item

    def _next_item(self) -> tuple[ak.Array, dict[str, ReportsDict]]:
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
                _check_same_fields(self.name, arrays, self._buffer_arrays)
                self._buffer_arrays = _check_no_union(self.name, ak.concatenate([self._buffer_arrays, arrays], axis=0))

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

        if take < len(self._buffer_arrays):
            self._buffer_arrays = ak.to_packed(self._buffer_arrays[take:])
        else:
            self._buffer_arrays = None

        out_reports = self._buffer_reports
        self._buffer_reports = []

        # collapse list of step-reports into a single report (carry the latest step's metadata)
        merged_report = out_reports[-1] if out_reports else {}

        return out_arrays, merged_report

    def __iter__(self) -> PartitionedChunkLoaderIterator:
        return self

    def close(self) -> None:
        for sub in getattr(self, "_sub_iterators", {}).values():
            sub.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001, S110
            pass


class ChunkIterableDataset(IterableDataset):
    """Give each worker the iterator of its rows of the plan.

    With `resumable`, the dataset gives each item together with the worker and its position, for a
    `ResumableDataLoader`. A resumable dataset that shuffles needs `base_seed`, so that a resumed
    run reads the rows in the same order.
    """

    def __init__(
        self,
        name: str,
        worker_iterators_df: pd.DataFrame,
        reader: ChunkReader,
        processors: ProcessorsType | None = None,
        files_desc_dct: dict[str, dict[str, Any]] | None = None,
        partitioned_config: PartitionedConfig | None = None,
        shuffle_chunks: bool = False,
        shuffle_batch: bool = False,
        batch_size: int | None = None,
        drop_last: bool = False,
        imbalanced_sampler: ImbalancedSampler | None = None,
        base_seed: int | None = None,
        resumable: bool = False,
    ) -> None:
        self.name = name
        self.worker_iterators_df = worker_iterators_df
        self.reader = reader
        self.processors = processors
        self.files_desc_dct = files_desc_dct
        self.partitioned_config = partitioned_config
        self.shuffle_chunks = shuffle_chunks
        self.shuffle_batch = shuffle_batch
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.imbalanced_sampler = imbalanced_sampler
        self.base_seed = base_seed
        self.resumable = resumable

        if resumable and base_seed is None and self._shuffle_is_on():
            raise ValueError(f"Dataset {name!r}: a resumable dataset that shuffles needs a base_seed.")

        if resumable and isinstance(processors, ProcessorsGraph) and processors.payloads_at_end:
            raise ValueError(f"Dataset {name!r}: a resumable dataset cannot send its payloads at the end.")

        # worker -> position, each worker continues from its position once, see `ResumableDataLoader.resume`
        self.resume_positions: dict[int, dict[str, Any]] | None = None

        # shuffle epoch lives in shared memory
        self._epoch_shared = torch.zeros((), dtype=torch.long).share_memory_()
        self._epoch_is_external = torch.zeros((), dtype=torch.bool).share_memory_()
        self._epoch_counter: int = 0

    def set_epoch(self, epoch: int) -> None:
        """Pin the shuffle epoch for the next iteration (reaches persistent workers)."""
        self._epoch_shared.fill_(int(epoch))
        self._epoch_is_external.fill_(True)

    def pinned_epoch(self) -> int | None:
        """The epoch that `set_epoch` pinned, or `None` if the workers count the epochs."""
        if bool(self._epoch_is_external.item()):
            return int(self._epoch_shared.item())

        return None

    def plan_hash(self) -> str:
        """A hash of the plan and of the settings that give the item order. A resumed epoch needs the same."""
        digest = hashlib.sha256(pd.util.hash_pandas_object(self.worker_iterators_df, index=False).to_numpy().tobytes())

        settings = (
            self.shuffle_chunks,
            self.shuffle_batch,
            self.batch_size,
            self.drop_last,
            self.base_seed,
            self.partitioned_config,
        )
        digest.update(repr(settings).encode())

        return digest.hexdigest()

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

    def __iter__(self) -> Iterator[Any]:
        worker_info = torch.utils.data.get_worker_info()

        if worker_info is None:
            worker_id = 0
            processors = copy.deepcopy(self.processors) if self.processors is not None else None
        else:
            worker_id = worker_info.id
            processors = self.processors  # already a per-worker pickled copy

        iterators_df = self.worker_iterators_df[self.worker_iterators_df["worker_id"] == worker_id].copy()

        shuffle_seed: int | None = None
        if self._shuffle_is_on():
            shuffle_seed = self._shuffle_seed(worker_id, self._resolve_epoch())

        iterator = self._make_iterator(iterators_df, processors, shuffle_seed)

        if self.resume_positions is not None:
            position = self.resume_positions.get(worker_id)
            # this is the copy of one worker, its next pass starts at the first item
            self.resume_positions = None

            if position is not None:
                iterator.resume(position)

        if self.resumable:
            return self._items_with_positions(iterator, worker_id)

        if isinstance(processors, ProcessorsGraph) and processors.payloads_at_end:
            return self._items_with_end_results(iterator, processors, worker_id)

        return iterator

    @staticmethod
    def _items_with_positions(
        iterator: ChunkLoaderIterator | PartitionedChunkLoaderIterator, worker_id: int
    ) -> Iterator[tuple[Any, tuple[int, dict[str, Any] | None]]]:
        """Give each item of `iterator` with the worker and the position of the iterator after the item."""
        for item in iterator:
            yield item, (worker_id, iterator.position)

    def _items_with_end_results(
        self,
        iterator: ChunkLoaderIterator | PartitionedChunkLoaderIterator,
        processors: ProcessorsGraph,
        worker_id: int,
    ) -> Iterator[Any]:
        """Give each item of `iterator`, then the end results of the processors of this worker."""
        yield from iterator

        # a worker without rows never ran the processors, so they do not have its id yet
        processors.set_worker_id(worker_id)
        yield processors.end_results(self.name)

    def _shuffle_is_on(self) -> bool:
        """Whether the iterator needs a per-worker, per-epoch seed."""
        if self.shuffle_chunks or self.shuffle_batch:
            return True

        if self.partitioned_config is None:
            return False

        return self.partitioned_config.shuffle_partitions or self.partitioned_config.shuffle_batch_partitions

    def _make_iterator(
        self,
        iterators_df: pd.DataFrame,
        processors: ProcessorsType | None,
        shuffle_seed: int | None,
    ) -> ChunkLoaderIterator | PartitionedChunkLoaderIterator:
        """The iterator this dataset hands to one worker."""
        if self.partitioned_config is None:
            return ChunkLoaderIterator(
                self.name,
                iterators_df,
                self.reader,
                processors=processors,
                files_desc_dct=self.files_desc_dct,
                shuffle_chunks=self.shuffle_chunks,
                shuffle_batch=self.shuffle_batch,
                batch_size=self.batch_size,
                drop_last=self.drop_last,
                imbalanced_sampler=self.imbalanced_sampler,
                shuffle_seed=shuffle_seed,
            )

        return PartitionedChunkLoaderIterator(
            self.name,
            iterators_df,
            partitioned_config=self.partitioned_config,
            reader=self.reader,
            processors=processors,
            files_desc_dct=self.files_desc_dct,
            shuffle_seed=shuffle_seed,
        )


class PositionCollate:
    """Collate the item of an `(item, position)` pair and keep the position with it."""

    def __init__(self, collate_fn: Callable[..., Any] | None) -> None:
        self.collate_fn = collate_fn

    def __call__(self, data: tuple[Any, Any]) -> tuple[Any, Any]:
        item, position = data

        if self.collate_fn is None:
            return default_convert(item), position

        return self.collate_fn(item), position


class UnpackingDataLoader(DataLoader):
    """A `DataLoader` that unpacks the batches of its workers, see `PackedBatch`."""

    # the GPU that gets the batches of the workers, `None` leaves them on the CPU
    device: torch.device | None = None

    def __iter__(self) -> Iterator[Any]:  # type: ignore[override]
        # the workers start here and not at the first batch, so those of several loaders start together
        return self._unpack(super().__iter__())

    def _unpack(self, iterator: Iterator[Any]) -> Iterator[Any]:
        for item in iterator:
            yield item.unpack(self.device) if isinstance(item, PackedBatch) else item


class ResumableDataLoader(DataLoader):
    """A `DataLoader` of a resumable `ChunkIterableDataset` that knows where each worker is in the epoch.

    An epoch starts when `set_epoch` of the dataset sets a new epoch. A combined loader can start
    this loader again in the same epoch, that is a new pass of the same epoch.
    """

    dataset: ChunkIterableDataset

    # as in `UnpackingDataLoader`
    device: torch.device | None = None

    def __init__(self, dataset: ChunkIterableDataset, **kwargs: Any) -> None:
        super().__init__(dataset, **kwargs)

        # the number of items that training used since it started, over all epochs
        self.trained_items: Callable[[], int] | None = None

        self._epoch: int | None = None
        self.pass_index = 0
        self._pass_ended = False

        # the items of this epoch count from 0, `trained_items` was `_base` before the first one
        self._base = 0
        self._next_item = 0

        # the worker positions after the trained items, and the pass they are in
        self._trained: dict[int, dict[str, Any]] = {}
        self._trained_pass = 0

        # `(item, pass, worker, position)` of the items that training did not use yet
        self._waiting: deque[tuple[int, int, int, dict[str, Any]]] = deque()

        self._resume_state: dict[str, Any] | None = None

    def __iter__(self) -> Iterator[Any]:  # type: ignore[override]
        epoch = self.dataset.pinned_epoch()

        # a combined loader starts this loader again after a pass of the epoch ends, any other start begins an epoch
        if self._resume_state is None and epoch is not None and epoch == self._epoch and self._pass_ended:
            self.pass_index += 1
        else:
            state = self._resume_state

            self._epoch = epoch
            self.pass_index = 0 if state is None else int(state["pass"])
            self._base = 0 if self.trained_items is None else self.trained_items()
            self._next_item = 0
            self._trained = {} if state is None else dict(state["workers"])
            self._trained_pass = self.pass_index
            self._waiting.clear()

        self._resume_state = None
        self._pass_ended = False

        iterator = super().__iter__()

        # every worker holds its own copy of the positions now
        self.dataset.resume_positions = None

        return self._record_positions(iterator)

    def _record_positions(self, iterator: Iterator[Any]) -> Iterator[Any]:
        for item, (worker, position) in iterator:
            if self.trained_items is not None:
                self._waiting.append((self._next_item, self.pass_index, worker, position))
                self._next_item += 1
                self._update_trained()

            yield item.unpack(self.device) if isinstance(item, PackedBatch) else item

        self._pass_ended = True

    def _update_trained(self) -> None:
        if self.trained_items is None:
            raise RuntimeError(f"Dataset {self.dataset.name!r}: set `trained_items` before asking for positions.")

        trained = self.trained_items() - self._base

        while self._waiting and self._waiting[0][0] < trained:
            _, pass_index, worker, position = self._waiting.popleft()

            if pass_index != self._trained_pass:
                self._trained = {}
                self._trained_pass = pass_index

            self._trained[worker] = position

    def positions(self) -> dict[str, Any]:
        """The epoch, the pass, the plan hash and the worker positions after the trained items."""
        self._update_trained()

        return {
            "epoch": self._epoch,
            "pass": self._trained_pass,
            "plan_hash": self.dataset.plan_hash(),
            "workers": dict(self._trained),
        }

    def resume(self, state: dict[str, Any]) -> None:
        """Continue the epoch of `state` from its worker positions. Call it before `iter`."""
        if state["plan_hash"] != self.dataset.plan_hash():
            raise RuntimeError(f"Dataset {self.dataset.name!r}: the plan or the batching changed since the checkpoint.")

        self.dataset.resume_positions = dict(state["workers"])
        self._resume_state = state

        logging.info(
            f"Dataset {self.dataset.name!r}: {len(state['workers'])} worker(s) continue epoch {state['epoch']}."
        )


def _make_dataloader(
    name: str,
    dataset: IterableDataset,
    num_workers: int,
    collate_fn: Callable[..., Any] | None,
    dataloader_kwargs: dict[str, Any] | None,
) -> DataLoader:
    """Wrap `dataset` in a `DataLoader` that yields whole chunks, `num_workers == 0` runs in process."""
    dataloader_kwargs = dict(dataloader_kwargs) if dataloader_kwargs is not None else {}

    if num_workers == 0:
        dataloader_kwargs.pop("prefetch_factor", None)
        dataloader_kwargs.pop("multiprocessing_context", None)
        dataloader_kwargs.pop("persistent_workers", None)
    else:
        dataloader_kwargs.setdefault("worker_init_fn", dataloader_worker_init_fn)

        if collate_fn is not None:
            collate_fn = WorkerCollate(collate_fn)

    if dataloader_kwargs:
        logging.info(f"DataLoader({name!r}) extra kwargs: {dataloader_kwargs}.")

    if isinstance(dataset, ChunkIterableDataset) and dataset.resumable:
        return ResumableDataLoader(
            dataset,
            batch_size=None,
            num_workers=num_workers,
            collate_fn=PositionCollate(collate_fn),
            **dataloader_kwargs,
        )

    return UnpackingDataLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
        collate_fn=collate_fn,  # type: ignore[arg-type]
        **dataloader_kwargs,
    )


def resolve_pile_files(files: str | list[str]) -> list[str]:
    """The pile files to read, expanding a wildcard that ends with `*`."""
    if type(files) is str and files.endswith("*"):
        # sorted, so that every run makes the same plan
        files = sorted(glob.glob(f"{files}.hdf5"))
        logging.info(f"Wildcard found {len(files)} pile files.")

    if type(files) is not list:
        raise TypeError("Files must be a wildcard * string or a list of strings!")

    if len(files) == 0:
        raise RuntimeError("No HDF5 files found!")

    return files


def _stage_pile_indices(stage_split_piles: dict[str, list[int] | int], stage: str) -> list[int]:
    """The pile indices of `stage`, given either the piles of every stage or how many each gets."""
    first_value = stage_split_piles[list(stage_split_piles.keys())[0]]

    if isinstance(first_value, int):
        split_piles: dict[str, list[int]] = {}
        current_idx = 0
        for stage_name, n_piles in stage_split_piles.items():
            count = int(n_piles)  # type: ignore[arg-type]
            split_piles[stage_name] = list(range(current_idx, current_idx + count))
            current_idx += count
    else:
        logging.info("Using custom stage split piles.")
        split_piles = {stage_name: list(piles) for stage_name, piles in stage_split_piles.items()}  # type: ignore[arg-type]

    valid_idx = split_piles[stage]
    if len(valid_idx) == 0:
        raise ValueError(f"No piles specified for stage '{stage}'!")

    return valid_idx


def _select_stage_piles(
    files: list[str],
    modalities: dict[str, list[str]],
    is_varlen: bool,
    stage_split_piles: dict[str, list[int] | int] | None = None,
    stage: str | None = None,
) -> list[str]:
    """The pile files of `stage` that hold the datasets `modalities` asks for."""
    if stage_split_piles is not None and stage is None:
        raise ValueError("stage_split_piles needs the stage to read, set `data.stage`.")

    stage_idx = None if stage_split_piles is None or stage is None else _stage_pile_indices(stage_split_piles, stage)

    needed = ["events"] if is_varlen else list(modalities)

    stage_files = []
    for file_name in files:
        with h5py.File(file_name, "r") as handle:
            missing = [dataset for dataset in needed if dataset not in handle]

        if missing:
            logging.warning(f"Datasets {missing} not found in {file_name}. Skipping!")
            continue

        if stage_idx is not None:
            # p<index>.hdf5 from the writer, an upload to rucio puts the folders in front
            pile_name = re.search(r"(?:^|\.)p(\d+)\.\w+$", os.path.basename(file_name))
            if pile_name is None:
                raise ValueError(f"stage_split_piles needs files named p<index>.hdf5, got {file_name}.")

            if int(pile_name[1]) not in stage_idx:
                continue

        stage_files.append(file_name)

    if not stage_files:
        raise RuntimeError("No HDF5 piles left after the stage selection!")

    return stage_files


def pile_varlen(files: list[str]) -> bool:
    """`True` if the writer packed the piles, from the metadata of the first pile."""
    is_varlen = bool(get_pile_metadata(files[0]).get("varlen", False))
    if is_varlen:
        logging.info("Packed variable-length dataset detected.")

    return is_varlen


def merge_pile_modalities(
    *modality_dicts: dict[str, list[str]] | dict[str, list[str] | None] | None,
) -> dict[str, list[str]]:
    """The fields of each dataset that the collate config asks for, in the sequence of the fields."""
    merged: dict[str, list[str]] = {}
    for modality_dict in modality_dicts:
        if not modality_dict:
            continue

        for modality, fields in modality_dict.items():
            if not fields:
                continue

            if modality not in merged:
                merged[modality] = []

            for field_name in fields:
                if field_name not in merged[modality]:
                    merged[modality].append(field_name)

    return merged


def _total_pile_entries(reader: ChunkReader, files: list[str]) -> int:
    """The entries of every pile together, the step size that reads a pile in one chunk."""
    total = 0
    for file_name in files:
        entries = reader.num_entries(file_name)
        if entries is not None:
            total += entries

    return max(total, 1)


def _size_pile_batches(collate: AwkwardCollate, sizes: SharedSizes, files: list[str], batch_size: int) -> None:
    """Set the sizes that batches of packed piles are filled to, from the objects per event of a few piles.

    A size that grows during the training makes a compiled model record its graph again, and under DDP all
    ranks wait for the one that does. The files are the same on every rank, and so are these sizes.
    """
    # every pile is a random mix of all the events, so about eight of them say what a batch needs
    for file_name in files[:: max(1, len(files) // 8)]:
        objects: dict[str, np.ndarray] = {}
        with h5py.File(file_name, "r") as handle:
            for modality in collate.modalities:
                if f"{modality}_culens" in handle:
                    counts = np.diff(handle[f"{modality}_culens"][:])
                    objects[modality] = np.minimum(counts, collate.max_length_for(modality) or counts.max())

        if not objects:
            continue

        combined = np.sum(list(objects.values()), axis=0)
        # the piles that are not read can have a slightly longer event
        sizes.at_least("combined_max_seqlen", int(combined.max()) + 2, room=False)
        objects["combined_num_pairs"] = combined * (combined + 1) // 2

        for name, counts in objects.items():
            # a batch of random events practically never has more than six standard deviations above the mean
            n_events = min(batch_size, len(counts))
            size = n_events * counts.mean() + 6.0 * math.sqrt(n_events) * counts.std()
            sizes.at_least(name, math.ceil(size) + 8, room=False)


def get_chunk_dataloader(
    name: str,
    files: str | list[str],
    reader: ChunkReader,
    step_size: int | None,
    num_workers: int,
    processors: ProcessorsType | None = None,
    files_desc_dct: dict[str, dict[str, Any]] | None = None,
    file_entry_ranges: dict[str, tuple[int, int]] | None = None,
    step_size_split: bool = False,
    partitioned_config: PartitionedConfig | None = None,
    collate_config: CollateConfig | None = None,
    shuffle_chunks: bool = False,
    shuffle_batch: bool = False,
    batch_size: int | None = None,
    drop_last: bool = False,
    imbalanced_sampler: ImbalancedSampler | None = None,
    base_seed: int | None = None,
    resumable: bool = False,
    prepare_num_workers: int | None = None,
    dataloader_kwargs: dict[str, Any] | None = None,
    stage: str | None = None,
    stage_split_piles: dict[str, list[int] | int] | None = None,
) -> tuple[DataLoader, int, pd.DataFrame] | None:
    """Make a `DataLoader` that reads the files with `reader`, chunk by chunk, in parallel workers.

    The function counts the entries of each file, makes the plan of the chunks with `ChunkPlanner`,
    and gives each worker the rows of the plan that belong to it. Each worker reads its chunks and
    runs the processors on them.

    Parameters
    ----------
    name : str
        The name of the dataset. The function puts this name in the reports and in its messages.
    files : str | list[str]
        The files to read. Only the `piles` reader accepts a wildcard that ends with `*`.
    reader : ChunkReader
        The reader of the format of the files, see `get_chunk_reader`.
    step_size : int | None
        The number of entries in one read step. Only the `piles` reader accepts `None`, which reads
        each pile in one chunk.
    num_workers : int
        The number of dataloader workers. Give `0` to read in this process, or `-1` to use all the
        cores. Under DDP the function divides the cores between the ranks.
    processors : ProcessorsType | None
        The processors to run on each chunk, as a list or as a `ProcessorsGraph`.
    files_desc_dct : dict[str, dict[str, Any]] | None
        More report fields for each file, as `basename -> fields`.
    file_entry_ranges : dict[str, tuple[int, int]] | None
        The entries to read of a file, as `file -> (start, stop)`. A file that is not in this data is
        read fully.
    step_size_split : bool
        If `True`, each worker gets windows of `step_size` entries from all the files, in turn. Use
        this if each file contains only one class. If `False`, each worker gets a continuous part of
        the files.
    partitioned_config : PartitionedConfig | None
        Makes the loader read the partitions in parallel and put them in one batch. This is the only
        way to give all the classes to each DDP rank if the files are in the sequence of the classes.
    collate_config : CollateConfig | None
        How to make a torch batch from the arrays. `partitioned_config` needs it.
    shuffle_chunks : bool
        Read the chunks of a worker in a random sequence.
    shuffle_batch : bool
        Mix the events of each chunk before they go into a batch.
    batch_size : int
        The number of events in one batch. If this is `None`, one chunk is one batch.
    drop_last : bool
        Do not give the last batch if it has fewer events than `batch_size`.
    imbalanced_sampler : ImbalancedSampler | None
        Makes the classes of each chunk equal before the processors run. DDP does not permit it.
    base_seed : int | None
        The seed of the shuffles. Each worker and each epoch gets its own seed from this number.
    resumable : bool
        Give a `ResumableDataLoader`, which can continue an epoch from a checkpoint. A loader that
        shuffles needs `base_seed` for this.
    prepare_num_workers : int | None
        The number of processes that count the entries of the files. The `piles` reader uses 1,
        because a pile gives its count in its metadata.
    dataloader_kwargs : dict[str, Any] | None
        More arguments for the torch `DataLoader`, for example `prefetch_factor`.
    stage : str | None
        The stage to read, for the `piles` reader only. Give it together with `stage_split_piles`.
    stage_split_piles : dict[str, list[int] | int] | None
        Which piles each stage gets, for the `piles` reader only. Give the piles of each stage, as
        `{"train": [0, 1], "val": [2]}`, or how many piles each stage gets, as `{"train": 8, "val": 2}`.

    Returns
    -------
    tuple[DataLoader, int, pd.DataFrame] | None
        The dataloader, the number of entries of all the files, and the plan of the chunks. It is
        `None` if no file has entries.
    """
    logging.info(f"Started constructing DataLoader for {name} dataset.")

    if isinstance(reader, PileChunkReader):
        files = resolve_pile_files(files)
        files = _select_stage_piles(files, reader.modalities, reader.varlen, stage_split_piles, stage)

        if step_size is None:
            step_size = _total_pile_entries(reader, files)

        if prepare_num_workers is None:
            # counting the entries of a pile is a cheap metadata read, a process pool only costs time
            prepare_num_workers = 1

        if dataloader_kwargs is not None:
            dataloader_kwargs = dict(dataloader_kwargs)
            dataloader_kwargs.pop("batch_size", None)
    elif stage is not None or stage_split_piles is not None:
        raise ValueError(f"Dataset {name!r}: `stage` splits piles by index, not {reader.name!r} files.")

    if not isinstance(files, list):
        raise TypeError(f"Dataset {name!r}: only the piles reader takes a wildcard, give a list of files.")

    if step_size is None:
        raise ValueError(f"Dataset {name!r}: only the piles reader reads without a step_size.")

    if step_size <= 0:
        raise ValueError(f"step_size must be a positive integer, got {step_size}.")

    partitions = partitioned_config.resolve_partitions(files) if partitioned_config is not None else None

    collate_fn = collate_config.resolved_collate_fn() if collate_config is not None else None

    if partitioned_config is not None and partitioned_config.equalize_partition_chunks and reader.whole_file:
        raise ValueError(f"Dataset {name!r}: {reader.name!r} reads whole files, set equalize_partition_chunks=False.")

    if partitioned_config is not None and collate_fn is None:
        raise ValueError("Collate function must be provided in collate_config when using partitioned_config!")

    _, world_size = resolve_ddp_context()

    if world_size > 1 and partitioned_config is None and reader.ddp_needs_partitions:
        raise RuntimeError(f"Dataset {name!r}: DDP needs a `partitioned` block to read {reader.name!r} files.")

    if imbalanced_sampler is not None and world_size > 1:
        raise RuntimeError(
            f"Dataset {name!r}: imbalanced_sampler is not supported under DDP (world_size={world_size})."
        )

    num_workers = resolve_num_workers(num_workers, world_size=world_size)

    single_threaded = num_workers == 0
    if single_threaded:
        num_workers = 1

    if prepare_num_workers is None:
        prepare_num_workers = min(len(files), num_workers) if files else 1

    entries = prepare_file_entries(reader, files, prepare_num_workers, file_entry_ranges, partitions)

    equalize = partitioned_config is not None and partitioned_config.equalize_partition_chunks

    if step_size_split and reader.whole_file:
        divide_strategy: DivideStrategy = "whole_file"
        logging.info(f"Dataset {name!r}: reader {reader.name!r} decodes whole files, assigning files to workers.")
    elif equalize:
        divide_strategy = "equal_partition_chunks"
    elif step_size_split:
        divide_strategy = "step_size"
    else:
        divide_strategy = "contiguous"

    _log_dataset_summary(name, reader, entries, divide_strategy)

    if partitioned_config is not None:
        ignored = [
            key
            for key, value in (
                ("batch_size", batch_size),
                ("drop_last", drop_last),
                ("imbalanced_sampler", imbalanced_sampler),
                ("shuffle_chunks", shuffle_chunks),
                ("shuffle_batch", shuffle_batch),
            )
            if value
        ]
        if ignored:
            raise ValueError(f"Dataset {name!r}: `partitioned_config` batches and shuffles, remove {ignored}.")

    planner = ChunkPlanner(
        name,
        entries.entry_ranges_dct,
        step_size,
        num_workers,
        divide_strategy=divide_strategy,
        partition_dct=entries.partition_dct,
        partitions=partitions,
    )
    plan = planner.make()

    if len(plan) == 0:
        if world_size > 1 and entries.total_num_entries > 0:
            # the plan is built before the DDP cut, so every rank reaches this together
            raise RuntimeError(f"Dataset {name!r}: {entries.total_num_entries:,} entries miss {world_size} ranks.")

        logging.warning(f"No valid files with entries found for dataset {name}. Returning None.")
        return None

    if isinstance(reader, PileChunkReader) and isinstance(collate_fn, AwkwardCollate) and batch_size is not None:
        if collate_fn.sizes is not None:
            _size_pile_batches(collate_fn, collate_fn.sizes, list(entries.entry_ranges_dct), batch_size)

    dataset = ChunkIterableDataset(
        name,
        plan,
        reader,
        processors=processors,
        files_desc_dct=files_desc_dct,
        partitioned_config=partitioned_config,
        shuffle_chunks=shuffle_chunks,
        shuffle_batch=shuffle_batch,
        batch_size=batch_size,
        drop_last=drop_last,
        imbalanced_sampler=imbalanced_sampler,
        base_seed=base_seed,
        resumable=resumable,
    )

    if single_threaded:
        num_workers = 0
        logging.info(f"Using single-threaded DataLoader, setting num_workers to {num_workers}.")

    dataloader = _make_dataloader(name, dataset, num_workers, collate_fn, dataloader_kwargs)

    logging.info(f"Done constructing DataLoader for {name} dataset.")

    return dataloader, entries.total_num_entries, plan
