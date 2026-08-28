import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal, get_args

import pandas as pd

from f9columnar.utils.helpers import resolve_ddp_context

PLAN_COLUMNS = ("worker_id", "file", "start", "stop", "step_size", "partition")

DivideStrategy = Literal["contiguous", "step_size", "whole_file", "equal_partition_chunks"]

# one chunk to read: `(worker_id, file, start, stop, step_size)`
PlanRow = tuple[int, str, int, int, int]


@dataclass
class DivideChunks(ABC):
    """One way to divide the entries of the files between the workers.

    A subclass for chunk strategy. `ChunkPlanner` puts them into the plan, and then it
    cuts the plan to the DDP rank.

    Parameters
    ----------
    entry_ranges_dct : dict[str, tuple[int, int]]
        The entries to read, as `file -> (start, stop)`, in the sequence of the files.
    partition_dct : dict[str, str]
        The partition of each file, as `file -> partition name`. This data is empty if the plan has
        no partitions.
    step_size : int
        The number of entries in one read step.
    num_workers : int
        The number of workers that read the chunks. Under DDP this is the number of all the workers
        of all the ranks.
    """

    entry_ranges_dct: dict[str, tuple[int, int]]
    partition_dct: dict[str, str]
    step_size: int
    num_workers: int

    @abstractmethod
    def rows(self) -> list[PlanRow]:
        """The chunks to read. An empty list means that there is nothing to read."""
        pass

    def _entries_of(self, files: list[str]) -> list[int]:
        """The number of entries of each file."""
        entries = []
        for file_name in files:
            start, stop = self.entry_ranges_dct[file_name]
            entries.append(stop - start)

        return entries


@dataclass
class ContiguousChunks(DivideChunks):
    """Give each worker one continuous part of the sequence of all the entries."""

    def rows(self) -> list[PlanRow]:
        num_entries_left = {}
        for file_name, (range_start, range_stop) in self.entry_ranges_dct.items():
            num_entries_left[file_name] = range_stop - range_start

        total_num_entries = sum(num_entries_left.values())

        splits = [total_num_entries // self.num_workers] * self.num_workers
        splits[-1] += total_num_entries % self.num_workers

        # keep track of the start and stop entries for each file
        files_start_dct: dict[str, int] = {file_name: 0 for file_name in self.entry_ranges_dct}

        split_result: list[dict[str, list[int]]] = [{} for _ in range(len(splits))]

        done = []
        for i, split in enumerate(splits):
            total = 0
            for file_name, num_entries in num_entries_left.items():
                if file_name in done:
                    continue

                # get the relative start within the custom range
                entry_start_relative = files_start_dct[file_name]

                # get the absolute start from the custom range
                absolute_range_start = self.entry_ranges_dct[file_name][0]

                # calculate absolute entry positions
                entry_start_absolute = absolute_range_start + entry_start_relative

                total += num_entries

                if total <= split:
                    entry_stop_absolute = self.entry_ranges_dct[file_name][1]
                    split_result[i][file_name] = [entry_start_absolute, entry_stop_absolute]
                    done.append(file_name)

                    if total == split:
                        break
                    else:
                        continue

                if total > split:
                    delta = num_entries - (total - split)
                    entry_stop_absolute = entry_start_absolute + delta
                    split_result[i][file_name] = [entry_start_absolute, entry_stop_absolute]
                    files_start_dct[file_name] += delta
                    num_entries_left[file_name] -= delta
                    break

        rows: list[PlanRow] = []
        for i, result_dct in enumerate(split_result):
            for file_name, (entry_start, entry_stop) in result_dct.items():
                delta_entry = entry_stop - entry_start
                if delta_entry == 0:
                    continue

                range_start, range_stop = self.entry_ranges_dct[file_name]
                num_entries = range_stop - range_start

                if self.step_size > delta_entry:
                    step_size = delta_entry
                elif self.step_size > num_entries:
                    step_size = num_entries
                else:
                    step_size = self.step_size

                rows.append((i, file_name, entry_start, entry_stop, step_size))

        return rows


@dataclass
class StepSizeChunks(DivideChunks):
    """Give each worker windows of `step_size` entries from all the files, in turn."""

    def rows(self) -> list[PlanRow]:
        rows: list[PlanRow] = []

        full_idx: dict[str | None, int] = {}
        tails: dict[str | None, list[tuple[str, int, int]]] = {}
        for file_name, (range_start, range_stop) in self.entry_ranges_dct.items():
            partition = self.partition_dct.get(file_name)

            start = range_start
            while start < range_stop:
                stop = min(start + self.step_size, range_stop)
                if stop - start == self.step_size:
                    worker_id = full_idx.get(partition, 0)
                    rows.append((worker_id % self.num_workers, file_name, start, stop, stop - start))
                    full_idx[partition] = worker_id + 1
                else:
                    tails.setdefault(partition, []).append((file_name, start, stop))
                start = stop

        for partition, partition_tails in tails.items():
            worker_id = full_idx.get(partition, 0)
            for file_name, start, stop in partition_tails:
                rows.append((worker_id % self.num_workers, file_name, start, stop, stop - start))
                worker_id += 1

        return rows


@dataclass
class WholeFileChunks(DivideChunks):
    """Give each worker full files, in turn, for a reader that reads a full file."""

    def rows(self) -> list[PlanRow]:
        rows: list[PlanRow] = []

        file_idx: dict[str | None, int] = {}
        for file_name, (range_start, range_stop) in self.entry_ranges_dct.items():
            partition = self.partition_dct.get(file_name)
            worker_id = file_idx.get(partition, 0)

            step_size = min(self.step_size, range_stop - range_start)
            rows.append((worker_id % self.num_workers, file_name, range_start, range_stop, step_size))
            file_idx[partition] = worker_id + 1

        return rows


@dataclass
class EqualPartitionChunks(DivideChunks):
    """Cut each partition into the same number of chunks and deal them to the workers."""

    partitions: dict[str, list[str]] | None = None

    def rows(self) -> list[PlanRow]:
        """The chunks to read, or an empty list if no file matched a partition."""
        partition_files = self._files_per_partition()
        if not partition_files:
            return []

        if isinstance(self.partitions, dict):
            missing = set(self.partitions) - set(partition_files)
            if missing:
                logging.warning(f"Skipping partition(s) {sorted(missing)} with no surviving files.")

        target = self._target_chunks(partition_files)

        rows: list[PlanRow] = []
        for files in partition_files.values():
            for position, (file_name, start, stop) in enumerate(self._partition_chunks(files, target)):
                rows.append((self._snake_worker(position), file_name, start, stop, stop - start))

        return rows

    def _files_per_partition(self) -> dict[str, list[str]]:
        """The files of each partition, in the sequence of the files."""
        partition_files: dict[str, list[str]] = {}

        for file_name in self.entry_ranges_dct:
            partition = self.partition_dct.get(file_name)
            if partition is not None:
                partition_files.setdefault(partition, []).append(file_name)

        return partition_files

    def _snake_worker(self, position: int) -> int:
        """The worker of the chunk at `position`, counted forward and then backward.

        The chunks come from the largest one to the smallest one. Thus each worker gets large chunks
        and small chunks, and no worker reads many more entries than the others.
        """
        round_idx, seat = divmod(position, self.num_workers)

        return seat if round_idx % 2 == 0 else self.num_workers - 1 - seat

    def _partition_chunks(self, files: list[str], target: int) -> list[tuple[str, int, int]]:
        """Divide the files of one partition into `target` chunks, the largest chunk first."""
        counts = self._distribute_chunk_counts(self._entries_of(files), target)

        chunks: list[tuple[str, int, int]] = []
        for file_name, count in zip(files, counts):
            range_start, range_stop = self.entry_ranges_dct[file_name]
            for start, stop in self._split_range(range_start, range_stop, count):
                chunks.append((file_name, start, stop))

        chunks.sort(key=lambda chunk: chunk[1] - chunk[2])

        return chunks

    def _target_chunks(self, partition_files: dict[str, list[str]]) -> int:
        """Number of chunks every partition is split into so `max_size` never skips."""
        min_events = min(sum(self._entries_of(files)) for files in partition_files.values())
        max_files = max(len(files) for files in partition_files.values())
        target = max(max(1, min_events // max(self.step_size, 1)), max_files, self.num_workers)

        # rounded up to whole rounds of workers, or the low workers take more chunks than the high ones
        target = -(-target // self.num_workers) * self.num_workers

        if target > min_events:
            raise ValueError(f"Cannot divide the smallest partition ({min_events} events) into {target} chunks.")

        return target

    @staticmethod
    def _distribute_chunk_counts(file_events: list[int], target: int) -> list[int]:
        if target < len(file_events):
            raise RuntimeError(f"Chunk distribution can not be done (target={target} < files={len(file_events)}).")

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
                raise RuntimeError("Chunk distribution can not be done.")

            counts[best_idx] += 1

        return counts

    @staticmethod
    def _split_range(start: int, stop: int, count: int) -> list[tuple[int, int]]:
        """Divide `[start, stop)` into `count` chunks that follow each other and have almost the same size."""
        if not 1 <= count <= stop - start:
            raise RuntimeError(f"Cannot divide [{start}, {stop}) into {count} non-empty chunks.")

        base, remainder = divmod(stop - start, count)
        chunks: list[tuple[int, int]] = []
        edge = start
        for i in range(count):
            size = base + (1 if i < remainder else 0)
            chunks.append((edge, edge + size))
            edge += size

        return chunks


@dataclass
class ChunkPlanner:
    """Divide the entries of the files into rows of `(worker_id, file, start, stop, step_size)`.

    Parameters
    ----------
    name : str
        The name of the dataset. The planner puts this name in its error messages.
    entry_ranges_dct : dict[str, tuple[int, int]]
        The entries to read, as `file -> (start, stop)`, in the sequence of the files. Files with no
        entries are not in this data.
    step_size : int
        The number of entries in one read step. The loader reads a row in windows of this number of
        entries. If a row is shorter than this number, the planner makes the window smaller.
    num_workers : int
        The number of dataloader workers of this rank.
    divide_strategy : "contiguous" | "step_size" | "whole_file" | "equal_partition_chunks"
        How the planner divides the entries between the workers:
          - `"contiguous"`: each worker gets one continuous part of the files.
          - `"step_size"`: each worker gets windows of `step_size` entries from all the files, in
            turn. Use this if each file contains only one class, because then each worker gets all
            the classes.
          - `"whole_file"`: each worker gets full files, in turn. Use this for a reader that reads a
            full file, for example the parquet reader or the npz reader.
          - `"equal_partition_chunks"`: the planner divides each partition into the same number of
            chunks, and gives the same number of chunks of each partition to each worker. Thus each
            batch contains all the classes, from the first batch to the last one. Use this with
            `partition_mode='max_size'`. You must also give `partitions`.
    partition_dct : dict[str, str]
        The partition of each file, as `file -> partition name`. This data is empty if the plan has
        no partitions.
    partitions : dict[str, list[str]] | None
        The partitions of the plan, or `None` for no partitions. Holds {partition name: [regex pattern, ...]}.
    rank : int | None
        The DDP rank of this process. If this is `None`, the planner reads the rank from the environment.
    world_size : int | None
        The number of DDP ranks. If this is `None`, the planner reads the number from the environment.
    """

    name: str
    entry_ranges_dct: dict[str, tuple[int, int]]
    step_size: int
    num_workers: int
    divide_strategy: DivideStrategy = "contiguous"
    partition_dct: dict[str, str] = field(default_factory=dict)
    partitions: dict[str, list[str]] | None = None
    rank: int | None = None
    world_size: int | None = None

    def __post_init__(self) -> None:
        self.rank, self.world_size = resolve_ddp_context(self.rank, self.world_size)
        self.local_num_workers = self.num_workers
        self.num_workers = self.num_workers * self.world_size

        self.total_num_entries = 0
        for start, stop in self.entry_ranges_dct.values():
            self.total_num_entries += stop - start

        if self.divide_strategy not in get_args(DivideStrategy):
            raise ValueError(f"Invalid divide_strategy, has to be one of {list(get_args(DivideStrategy))}.")

        if self.divide_strategy == "equal_partition_chunks" and self.partitions is None:
            raise ValueError("divide_strategy='equal_partition_chunks' needs `partitions` to divide.")

    def _divider(self) -> DivideChunks:
        """The object that gives the chunks of the strategy of this plan."""
        args = (self.entry_ranges_dct, self.partition_dct, self.step_size, self.num_workers)

        if self.divide_strategy == "whole_file":
            return WholeFileChunks(*args)
        elif self.divide_strategy == "step_size":
            return StepSizeChunks(*args)
        elif self.divide_strategy == "equal_partition_chunks":
            return EqualPartitionChunks(*args, partitions=self.partitions)
        else:
            return ContiguousChunks(*args)

    def _new_plan(self) -> dict[str, list]:
        return {column: [] for column in PLAN_COLUMNS}

    def _add_row(self, plan: dict[str, list], worker_id: int, file_name: str, start: int, stop: int, step: int) -> None:
        plan["worker_id"].append(worker_id)
        plan["file"].append(file_name)
        plan["start"].append(start)
        plan["stop"].append(stop)
        plan["step_size"].append(step)
        plan["partition"].append(self.partition_dct.get(file_name))

    def _check_total(self, plan: dict[str, list]) -> None:
        check_total = 0
        for start, stop in zip(plan["start"], plan["stop"]):
            check_total += stop - start

        if check_total != self.total_num_entries:
            raise ValueError("Total number of entries does not match.")

    def _check_worker_partitions(self, df: pd.DataFrame) -> None:
        """Every worker that reads anything must read every partition, or its batches hold one class."""
        if self.partitions is None or len(df) == 0:
            return None

        all_partitions = set(df["partition"].dropna().unique().tolist())

        for worker_id, worker_df in df.groupby("worker_id"):
            missing = all_partitions - set(worker_df["partition"].dropna().unique().tolist())
            if missing:
                raise ValueError(f"Worker {worker_id} reads no {sorted(missing)} partition(s).")

        return None

    def _check_ranks_have_rows(self, df: pd.DataFrame) -> None:
        """No rank may end up with nothing to read while the others train, that hangs the run."""
        if self.world_size is None or self.world_size == 1 or len(df) == 0:
            return None

        reading_ranks = {int(worker_id) // self.local_num_workers for worker_id in df["worker_id"].unique()}
        starved = sorted(set(range(self.world_size)) - reading_ranks)

        if starved:
            raise ValueError(f"Rank(s) {starved} of {self.world_size} would read none of the {len(df)} chunk(s).")

        return None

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
                raise RuntimeError(f"Rank {self.rank}/{self.world_size} has no chunks of {sorted(missing)}.")

        return df

    def make(self) -> pd.DataFrame:
        """Return the plan for this rank, one row per `(worker, file, range)`."""
        rows = self._divider().rows()

        plan = self._new_plan()
        for worker_id, file_name, start, stop, step_size in rows:
            self._add_row(plan, worker_id, file_name, start, stop, step_size)

        if rows:
            self._check_total(plan)

        df = pd.DataFrame(plan)

        self._check_worker_partitions(df)
        self._check_ranks_have_rows(df)

        return self._apply_ddp_shard(df)
