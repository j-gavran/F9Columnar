from __future__ import annotations

import copy
import glob
import logging
import math
import os
from itertools import product
from typing import Any, Callable

import awkward as ak
import h5py
import hdf5plugin  # noqa: F401  # register hdf5plugin filters (e.g., lz4)
import numpy as np
import pandas as pd
import torch
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from torch import multiprocessing
from torch.utils.data import DataLoader, IterableDataset

from f9columnar.ak_collate_fn import CollateConfig
from f9columnar.ml.imbalanced_sampler import ImbalancedSampler
from f9columnar.processors import ProcessorsGraph
from f9columnar.utils.hdf5_dataloader_helpers import get_hdf5_metadata
from f9columnar.utils.helpers import (
    dataloader_worker_init_fn,
    equalize_worker_batch_counts,
    get_file_size,
    resolve_ddp_context,
    resolve_num_workers,
)

ReportsDict = dict[str, Any]
Hdf5ProcessorsType = list[Callable[[ak.Array, ReportsDict], tuple[ak.Array, ReportsDict]]] | ProcessorsGraph


class Hdf5Iterator:
    def __init__(
        self,
        name: str,
        file: str,
        modalities: dict[str, list[str]],
        start_entry: int,
        stop_entry: int,
        step_size: int,
        is_varlen: bool,
        pad_values: dict[str, float] | float | None = None,
        worker_id: int = 0,
        processors: Hdf5ProcessorsType | None = None,
        imbalanced_sampler: ImbalancedSampler | None = None,
    ) -> None:
        self.name = name
        self.modalities = modalities
        self.start_entry = start_entry
        self.stop_entry = stop_entry
        self.step_size = step_size
        self.is_varlen = is_varlen
        self.pad_values = pad_values
        self.worker_id = worker_id
        self.processors = processors
        self.imbalanced_sampler = imbalanced_sampler

        split_file = file.split(":")
        self.file_path = split_file[0]
        self.pile_name = split_file[1] if len(split_file) > 1 else ""

        self.handle = h5py.File(self.file_path, "r")

        self._available_dtype_fields: dict[str, set[str]] = {}
        self._is_flat: dict[str, bool] = {}
        for ds_name in self.modalities:
            if ds_name in self.handle and self.handle[ds_name].dtype.names is not None:
                ds = self.handle[ds_name]
                self._available_dtype_fields[ds_name] = set(ds.dtype.names)
                self._is_flat[ds_name] = ds.ndim == 1 and f"{ds_name}_culens" not in self.handle
            else:
                self._available_dtype_fields[ds_name] = set()
                self._is_flat[ds_name] = False

        self._current_start = start_entry
        self._current_stop = min(start_entry + step_size, stop_entry)

    def _pad_value_for(self, modality: str) -> float | None:
        if self.pad_values is None:
            return None

        if isinstance(self.pad_values, (int, float)):
            return float(self.pad_values)

        return self.pad_values.get(modality)

    def _resolved_fields(self, ds_name: str) -> list[str]:
        available = self._available_dtype_fields.get(ds_name, set())
        return [f for f in self.modalities.get(ds_name, []) if f in available]

    def _load_events(self, ds_name: str, evt_slc: slice) -> dict[str, np.ndarray]:
        fields = self._resolved_fields(ds_name)
        if not fields:
            return {}

        structured = self.handle[ds_name].fields(fields)[evt_slc]
        return {f: np.array(structured[f], copy=True) for f in fields}

    def _load_varlen(self, ds_name: str, evt_slc: slice) -> tuple[dict[str, ak.Array], np.ndarray]:
        fields = self._resolved_fields(ds_name)
        if not fields:
            return {}, np.zeros(evt_slc.stop - evt_slc.start, dtype=np.int64)

        cu_seqlens = self.handle[f"{ds_name}_culens"][evt_slc.start : evt_slc.stop + 1]
        packed_slc = slice(int(cu_seqlens[0]), int(cu_seqlens[-1]))
        counts = np.diff(cu_seqlens).astype(np.int64)

        structured = self.handle[ds_name].fields(fields)[packed_slc]

        out: dict[str, ak.Array] = {}
        for f in fields:
            packed = np.array(structured[f], copy=True)
            out[f] = ak.unflatten(packed, counts)

        return out, counts

    def _load_padded(self, ds_name: str, evt_slc: slice) -> tuple[dict[str, ak.Array], np.ndarray]:
        fields = self._resolved_fields(ds_name)
        if not fields:
            return {}, np.zeros(evt_slc.stop - evt_slc.start, dtype=np.int64)

        load_fields = list(fields)
        has_valid = "valid" in self._available_dtype_fields.get(ds_name, set())
        valid_was_requested = "valid" in load_fields
        if has_valid and not valid_was_requested:
            load_fields.append("valid")

        structured = self.handle[ds_name].fields(load_fields)[evt_slc]

        if has_valid:
            valid_2d = np.array(structured["valid"], copy=True)
        else:
            pad_value = self._pad_value_for(ds_name)
            if pad_value is None:
                raise RuntimeError(
                    f"Padded modality {ds_name!r} has no 'valid' column and no pad_value configured. "
                    f"Cannot reconstruct jagged structure!"
                )
            ref_field = next(f for f in fields if f != "valid")
            valid_2d = np.array(structured[ref_field], copy=True) != pad_value

        counts = valid_2d.sum(axis=1).astype(np.int64)

        out: dict[str, ak.Array] = {}
        for f in fields:
            data_2d = np.array(structured[f], copy=True)
            flat = data_2d[valid_2d]
            out[f] = ak.unflatten(flat, counts)

        return out, counts

    def _make_report(self) -> ReportsDict:
        return {
            "name": self.name,
            "worker_id": self.worker_id,
            "file_path": self.file_path,
            "file": os.path.basename(self.file_path),
            "pile_name": self.pile_name,
            "start": self._current_start,
            "stop": self._current_stop,
            "step_size": self.step_size,
        }

    def _run_processors(self, arrays: ak.Array, reports: ReportsDict) -> tuple[ak.Array, ReportsDict] | dict[str, Any]:
        if self.processors is None:
            return arrays, reports

        if type(self.processors) is list:
            for proc in self.processors:
                arrays, reports = proc(arrays, reports)
            return arrays, reports

        if type(self.processors) is ProcessorsGraph:
            self.processors.set_worker_id(reports["worker_id"])
            return self.processors.fit(arrays, reports)

        raise ValueError(f"Processors {self.processors} is not a valid type.")

    def close(self) -> None:
        handle = getattr(self, "handle", None)
        if handle is not None:
            try:
                handle.close()
            except Exception:  # noqa: BLE001 - best-effort handle release
                pass
            self.handle = None

    def __del__(self) -> None:
        self.close()

    def __iter__(self) -> Hdf5Iterator:
        return self

    def __next__(self) -> tuple[ak.Array, ReportsDict] | dict[str, Any]:
        if self._current_start >= self.stop_entry:
            raise StopIteration

        evt_slc = slice(self._current_start, self._current_stop)

        combined: dict[str, np.ndarray | ak.Array] = {}

        for ds_name in self.modalities:
            if ds_name not in self.handle:
                continue

            if self._is_flat[ds_name]:
                fields = self._load_events(ds_name, evt_slc)
                combined.update(fields)
                continue

            if self.is_varlen:
                fields, _ = self._load_varlen(ds_name, evt_slc)
            else:
                fields, _ = self._load_padded(ds_name, evt_slc)

            for f, arr in fields.items():
                if f in combined:
                    raise RuntimeError(f"Field name collision for {f}. HDF5 fields must be globally unique!")
                combined[f] = arr

        arrays = ak.Array(combined) if combined else ak.Array([])

        if self.imbalanced_sampler is not None and len(arrays) > 0:
            label_field = self.imbalanced_sampler.label_field
            if label_field not in arrays.fields:
                raise RuntimeError(
                    f"Hdf5Iterator: imbalanced sampling requested but label field {label_field!r} "
                    f"not in arrays (available: {sorted(arrays.fields)}). Make sure the label is "
                    "declared in `modalities` or `modalities_metadata` so it is loaded by the iterator."
                )

            y = ak.to_numpy(arrays[label_field])
            self.imbalanced_sampler.fit(np.zeros((len(y), 1), dtype=np.uint8), y)
            arrays = arrays[self.imbalanced_sampler.sample_indices()]

        reports = self._make_report()

        self._current_start = self._current_stop
        self._current_stop = min(self._current_start + self.step_size, self.stop_entry)

        return self._run_processors(arrays, reports)


class Hdf5IteratorDfMaker:
    def __init__(
        self,
        name: str,
        hdf5_files_metadata: dict[str, dict[str, Any]],
        step_size: int | None,
        num_workers: int,
        shape: tuple[int, ...],
        rank: int | None = None,
        world_size: int | None = None,
    ) -> None:
        self.name = name
        self.hdf5_files_metadata = hdf5_files_metadata
        self.step_size = step_size
        self.shape = shape

        # DDP sharding: build the df as if there were `world_size * num_workers` dataloader workers
        self.rank, self.world_size = resolve_ddp_context(rank, world_size)
        self.local_num_workers = num_workers
        self.num_workers = num_workers * self.world_size

        self.total_num_entries = shape[0]
        self.all_num_entries_dct: dict[str, int] = {}

    def _log_info(self) -> None:
        all_hdf5_files = list(self.hdf5_files_metadata.keys())
        hdf5_files = set([f.split(":")[0] for f in all_hdf5_files])

        total_files_size = sum([get_file_size(file) for file in hdf5_files])

        console = Console()

        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column(style="cyan bold", no_wrap=True)
        table.add_column(style="green", no_wrap=True)

        table.add_row("Name:", self.name)
        table.add_row("Number of HDF5 files:", str(len(hdf5_files)))
        table.add_row("Total size:", f"{total_files_size:.3f} GB")
        table.add_row("Total number of entries:", f"{self.total_num_entries:,}")

        panel = Panel.fit(table, title="[bold blue]Dataset Summary[/bold blue]", border_style="blue", padding=(1, 2))

        console.print(panel)

    def _split(self) -> list[dict[str, list[int]]]:
        self._log_info()

        splits = [self.total_num_entries // self.num_workers] * self.num_workers
        splits[-1] += self.total_num_entries % self.num_workers

        self.all_num_entries_dct = {file: metadata["shape"][0] for file, metadata in self.hdf5_files_metadata.items()}
        num_entries_dct = copy.deepcopy(self.all_num_entries_dct)

        hdf5_files_start_dct: dict[str, int] = {file: 0 for file in self.hdf5_files_metadata.keys()}

        result: list[dict[str, list[int]]] = [{} for _ in range(len(splits))]

        done = []
        for i, split in enumerate(splits):
            total = 0
            for hdf5_file, num_entries in num_entries_dct.items():
                if hdf5_file in done:
                    continue

                start_entry = hdf5_files_start_dct[hdf5_file]

                total += num_entries

                if total <= split:
                    result[i][hdf5_file] = [start_entry, self.all_num_entries_dct[hdf5_file]]
                    done.append(hdf5_file)

                    if total == split:
                        break
                    else:
                        continue

                if total > split:
                    delta = num_entries - (total - split)
                    result[i][hdf5_file] = [start_entry, start_entry + delta]
                    hdf5_files_start_dct[hdf5_file] += delta
                    num_entries_dct[hdf5_file] -= delta
                    break

        return result

    def _apply_ddp_shard(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.world_size == 1:
            return df

        mask = (df["worker_id"] // self.local_num_workers) == self.rank
        df = df[mask].copy()
        df["worker_id"] = df["worker_id"] % self.local_num_workers
        df = df.reset_index(drop=True)
        return df

    def make(self) -> pd.DataFrame:
        split_result = self._split()

        worker_df: dict[str, list] = {"worker_id": [], "file": [], "start": [], "stop": [], "step_size": []}

        check_total = 0
        for i, result_dct in enumerate(split_result):
            for hdf5_file, start_stop in result_dct.items():
                entry_start, entry_stop = start_stop
                check_total += entry_stop - entry_start

                delta_entry = entry_stop - entry_start

                if self.step_size is None:
                    step_size = delta_entry
                else:
                    num_entries = self.all_num_entries_dct[hdf5_file]

                    if self.step_size > delta_entry:
                        step_size = delta_entry
                    elif self.step_size > num_entries:
                        step_size = num_entries
                    else:
                        step_size = self.step_size

                worker_df["worker_id"].append(i)
                worker_df["file"].append(hdf5_file)
                worker_df["start"].append(entry_start)
                worker_df["stop"].append(entry_stop)
                worker_df["step_size"].append(step_size)

        if check_total != self.total_num_entries:
            raise ValueError("Total number of entries does not match.")

        return self._apply_ddp_shard(pd.DataFrame(worker_df))


class Hdf5LoaderIterator:
    def __init__(
        self,
        name: str,
        modalities: dict[str, list[str]],
        iterators_df: pd.DataFrame,
        worker_id: int,
        is_varlen: bool,
        pad_values: dict[str, float] | float | None = None,
        processors: Hdf5ProcessorsType | None = None,
        shuffle_files: bool = False,
        shuffle_batch: bool = False,
        batch_size: int | None = None,
        drop_last: bool = False,
        imbalanced_sampler: ImbalancedSampler | None = None,
        shuffle_seed: int | None = None,
        max_batches: int | None = None,
    ) -> None:
        self.name = name
        self.modalities = modalities
        self.worker_id = worker_id
        self.is_varlen = is_varlen
        self.pad_values = pad_values
        self.processors = processors
        self.shuffle_files = shuffle_files
        self.shuffle_batch = shuffle_batch
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.imbalanced_sampler = imbalanced_sampler
        self.max_batches = max_batches
        self._n_returned = 0
        self._rng = np.random.default_rng(shuffle_seed)

        if shuffle_files:
            perm = self._rng.permutation(len(iterators_df))
            iterators_df = iterators_df.iloc[perm].reset_index(drop=True)
        else:
            iterators_df = iterators_df.reset_index(drop=True)

        self.iterators_df = iterators_df

        self._current_iterator_idx = 0
        self._current_df_idx = 0
        self._iterator: Hdf5Iterator | None = None

        self._buffer_arrays: ak.Array | None = None
        self._buffer_reports: list[ReportsDict] = []

    def _make_hdf5_iterator(self, df: pd.Series) -> Hdf5Iterator:
        return Hdf5Iterator(
            name=self.name,
            file=df["file"],
            modalities=self.modalities,
            start_entry=int(df["start"]),
            stop_entry=int(df["stop"]),
            step_size=int(df["step_size"]),
            is_varlen=self.is_varlen,
            pad_values=self.pad_values,
            worker_id=self.worker_id,
            processors=self.processors,
            imbalanced_sampler=self.imbalanced_sampler,
        )

    def _iterate_df(self) -> None:
        df = self.iterators_df.iloc[self._current_iterator_idx]
        self._iterator = self._make_hdf5_iterator(df)
        self._current_df_idx += 1

    def _next_step(self) -> tuple[ak.Array, ReportsDict] | dict[str, Any]:
        if self._current_iterator_idx >= len(self.iterators_df):
            raise StopIteration

        try:
            if self._current_df_idx == self._current_iterator_idx:
                self._iterate_df()

            assert self._iterator is not None
            result = next(self._iterator)

        except StopIteration:
            if self._iterator is not None:
                self._iterator.close()

            self._current_iterator_idx += 1

            if self._current_iterator_idx >= len(self.iterators_df):
                raise StopIteration

            if self._current_df_idx == self._current_iterator_idx:
                self._iterate_df()

            assert self._iterator is not None
            result = next(self._iterator)

        return result

    def close(self) -> None:
        it = getattr(self, "_iterator", None)
        if it is not None:
            it.close()
            self._iterator = None

    def __del__(self) -> None:
        self.close()

    def __iter__(self) -> Hdf5LoaderIterator:
        return self

    def __next__(self) -> tuple[ak.Array, ReportsDict] | dict[str, Any]:
        # DDP batch-count cap: stop at the global-minimum number of batches.
        if self.max_batches is not None and self._n_returned >= self.max_batches:
            self.close()
            raise StopIteration

        if self.batch_size is None:
            try:
                result = self._next_step()
            except StopIteration:
                self.close()
                raise StopIteration

            self._n_returned += 1
            return result

        while self._buffer_arrays is None or len(self._buffer_arrays) < self.batch_size:
            try:
                result = self._next_step()
            except StopIteration:
                break

            if isinstance(result, tuple):
                arrays, reports = result
            elif isinstance(result, dict):
                leaf_payloads = [v for v in result.values() if isinstance(v, dict) and "arrays" in v]
                if len(leaf_payloads) != 1:
                    raise TypeError(
                        "Hdf5LoaderIterator batching expects exactly one leaf node with `arrays`. "
                        f"Got {len(leaf_payloads)}."
                    )
                arrays = leaf_payloads[0]["arrays"]
                reports = result.get("metadata", {})
            else:
                raise TypeError(f"Hdf5LoaderIterator: sub-iterator returned unsupported type {type(result).__name__}.")

            if self.shuffle_batch and len(arrays) > 0:
                indices = self._rng.permutation(len(arrays))
                arrays = arrays[indices]

            if self._buffer_arrays is None:
                self._buffer_arrays = arrays
            else:
                self._buffer_arrays = ak.concatenate([self._buffer_arrays, arrays], axis=0)

            self._buffer_reports.append(reports)

        if self._buffer_arrays is None or len(self._buffer_arrays) == 0:
            self.close()
            raise StopIteration

        if self.drop_last and len(self._buffer_arrays) < self.batch_size:
            self.close()
            raise StopIteration

        take = min(self.batch_size, len(self._buffer_arrays))

        out_arrays = self._buffer_arrays[:take]
        self._buffer_arrays = self._buffer_arrays[take:] if take < len(self._buffer_arrays) else None

        out_reports = self._buffer_reports
        self._buffer_reports = []

        # collapse list of step-reports into a single report (carry the latest step's metadata)
        merged_report = out_reports[-1] if out_reports else {}

        self._n_returned += 1
        return out_arrays, merged_report


class Hdf5IterableDataset(IterableDataset):
    def __init__(
        self,
        name: str,
        files: str | list[str],
        modalities: dict[str, list[str]],
        step_size: int | None,
        num_workers: int,
        stage_split_piles: dict[str, list[int] | int] | None = None,
        stage: str | None = None,
        processors: Hdf5ProcessorsType | None = None,
        pad_values: dict[str, float] | float | None = None,
        shuffle_files: bool = False,
        shuffle_batch: bool = False,
        batch_size: int | None = None,
        drop_last: bool = False,
        imbalanced_sampler: ImbalancedSampler | None = None,
        base_seed: int | None = None,
    ) -> None:
        super().__init__()

        if (stage is None) != (stage_split_piles is None):
            raise ValueError("stage and stage_split_piles must be set together.")

        if type(files) is str and files.endswith("*"):
            files = glob.glob(f"{files}.hdf5")
            logging.info(f"Wildcard found {len(files)} hdf5 files.")

        if type(files) is not list:
            raise TypeError("Files must be a wildcard * string or a list of strings!")

        if len(files) == 0:
            raise RuntimeError("No HDF5 files found!")

        self.files = files
        self.name = name
        self.modalities = modalities
        self.step_size = step_size
        self.processors = processors
        self.pad_values = pad_values
        self.shuffle_files = shuffle_files
        self.shuffle_batch = shuffle_batch
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.imbalanced_sampler = imbalanced_sampler
        self.base_seed = base_seed

        # shuffle epoch lives in shared memory
        self._epoch_shared = torch.zeros((), dtype=torch.long).share_memory_()
        self._epoch_is_external = torch.zeros((), dtype=torch.bool).share_memory_()
        self._epoch_counter: int = 0

        if num_workers == -1:
            self.num_workers = multiprocessing.cpu_count()
        else:
            self.num_workers = num_workers

        self.stage_idx: list[int] | None = None
        self.total_stage_split: int = 0

        if stage_split_piles is not None:
            if stage is None:
                raise ValueError("stage must be specified if stage_split_piles is provided.")

            if isinstance(stage_split_piles[list(stage_split_piles.keys())[0]], int):
                self.stage_idx, self.total_stage_split = self._get_stage_split_piles_from_int(stage_split_piles, stage)  # type: ignore[arg-type]
            else:
                logging.info("Using custom stage split piles.")
                self.stage_idx, self.total_stage_split = self._get_stage_split_piles_from_lst(stage_split_piles, stage)  # type: ignore[arg-type]

        self.is_varlen = get_hdf5_metadata(self.files[0]).get("varlen", False)
        if self.is_varlen:
            logging.info("Packed variable-length dataset detected.")

        self.metadata = self._setup_piles()
        self.shape = self._get_total_shape()

        self.worker_iterators_df = self._get_df_iterators()

        # DDP: precompute each rank's per-local-worker batch count and MIN-reduce it
        # across ranks, so every rank yields the same number of batches
        _, world_size = resolve_ddp_context()
        self.worker_max_batches: np.ndarray | None = None
        if world_size > 1:
            local_counts = _hdf5_worker_batch_counts(
                self.worker_iterators_df, self.num_workers, self.batch_size, self.drop_last
            )
            self.worker_max_batches = equalize_worker_batch_counts(local_counts, world_size=world_size)
            if int(np.asarray(self.worker_max_batches).sum()) == 0:
                raise RuntimeError(
                    f"DDP dataset {self.name!r}: a rank produces zero batches for world_size={world_size}, "
                    f"num_workers={self.num_workers}. The shard is too small - decrease num_workers or "
                    "world_size so every rank receives at least one batch."
                )

    def _get_stage_split_piles_from_lst(
        self, stage_split_piles: dict[str, list[int]], stage: str
    ) -> tuple[list[int], int]:
        valid_idx = list(stage_split_piles[stage])

        if len(valid_idx) == 0:
            raise ValueError(f"No piles specified for stage '{stage}'!")

        return valid_idx, len(valid_idx)

    def _get_stage_split_piles_from_int(self, stage_split_piles: dict[str, int], stage: str) -> tuple[list[int], int]:
        _split_n_piles, current_idx = {}, 0

        for k in stage_split_piles.keys():
            _split_n_piles[k] = [i for i in range(current_idx, current_idx + stage_split_piles[k])]
            current_idx += stage_split_piles[k]

        valid_idx = _split_n_piles[stage]

        if len(valid_idx) == 0:
            raise ValueError(f"No piles specified for stage '{stage}'!")

        return valid_idx, sum([len(v) for v in _split_n_piles.values()])

    @staticmethod
    def _get_keys(file_path: str) -> list[str]:
        with h5py.File(file_path, "r") as f:
            keys = list(f.keys())

        return keys

    @staticmethod
    def _get_pile_shape(file_path: str, dataset_name: str) -> tuple[int, ...]:
        with h5py.File(file_path, "r") as f:
            obj = f[dataset_name]
            shape = obj.shape

        return shape

    def _setup_piles(self) -> dict[str, dict[str, Any]]:
        piles_metadata: dict[str, dict[str, Any]] = {}

        modality_names = list(self.modalities.keys())
        shape_dataset_names = ["events"] if self.is_varlen else modality_names

        for file, dataset_name in product(self.files, shape_dataset_names):
            if dataset_name not in self._get_keys(file):
                logging.warning(f"Dataset {dataset_name} not found in {file}. Skipping!")
                continue

            pile_name = os.path.basename(file).split(".")[0]
            pile_idx = int(pile_name[1:])
            pile_key = f"{file}:p{pile_idx}"

            if self.stage_idx is not None and pile_idx not in self.stage_idx:
                continue

            if file not in piles_metadata:
                piles_metadata[pile_key] = {}

            piles_metadata[pile_key]["shape"] = self._get_pile_shape(file, dataset_name)

        return piles_metadata

    def _get_total_shape(self) -> tuple[int, ...]:
        total_shapes: dict[int, list[int]] = {}

        for _, metadata_shape in enumerate(self.metadata.values()):
            shape = metadata_shape["shape"]

            for i, s in enumerate(shape):
                if i not in total_shapes:
                    total_shapes[i] = []

                total_shapes[i].append(s)

        total_shape = []
        for i, v in total_shapes.items():
            if i == 0:
                total_shape.append(sum(v))
            else:
                total_shape += list(set(v))

        return tuple(total_shape)

    def _get_df_iterators(self) -> pd.DataFrame:
        df = Hdf5IteratorDfMaker(
            self.name,
            self.metadata,
            self.step_size,
            self.num_workers,
            self.shape,
        ).make()

        return df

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

    def __iter__(self) -> Hdf5LoaderIterator:
        worker_info = torch.utils.data.get_worker_info()

        worker_id = 0 if worker_info is None else worker_info.id

        iterators_df = self.worker_iterators_df[self.worker_iterators_df["worker_id"] == worker_id].copy()

        if self.shuffle_files or self.shuffle_batch:
            shuffle_seed: int | None = self._shuffle_seed(worker_id, self._resolve_epoch())
        else:
            shuffle_seed = None

        if self.worker_max_batches is not None and worker_id < len(self.worker_max_batches):
            max_batches: int | None = int(self.worker_max_batches[worker_id])
        else:
            max_batches = None

        return Hdf5LoaderIterator(
            name=self.name,
            modalities=self.modalities,
            iterators_df=iterators_df,
            worker_id=worker_id,
            is_varlen=self.is_varlen,
            pad_values=self.pad_values,
            processors=self.processors,
            shuffle_files=self.shuffle_files,
            shuffle_batch=self.shuffle_batch,
            batch_size=self.batch_size,
            drop_last=self.drop_last,
            imbalanced_sampler=self.imbalanced_sampler,
            shuffle_seed=shuffle_seed,
            max_batches=max_batches,
        )


def _merge_modalities(
    *modality_dicts: dict[str, list[str]] | dict[str, list[str] | None] | None,
) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {}
    for d in modality_dicts:
        if not d:
            continue

        for k, v in d.items():
            if not v:
                continue

            if k not in merged:
                merged[k] = []

            for f in v:
                if f not in merged[k]:
                    merged[k].append(f)

    return merged


def _hdf5_worker_batch_counts(
    df: pd.DataFrame, local_num_workers: int, batch_size: int | None, drop_last: bool
) -> np.ndarray:
    """Per-local-worker batch count for the HDF5 path."""
    counts = np.zeros(int(local_num_workers), dtype=np.int64)
    if len(df) == 0:
        return counts

    for wid in range(int(local_num_workers)):
        wdf = df[df["worker_id"] == wid]
        if len(wdf) == 0:
            continue

        if batch_size is None:
            total = 0
            for _, row in wdf.iterrows():
                n = int(row["stop"]) - int(row["start"])
                step = int(row["step_size"]) if int(row["step_size"]) > 0 else n
                if n > 0:
                    total += int(math.ceil(n / step))
            counts[wid] = total
        else:
            total_events = int((wdf["stop"] - wdf["start"]).sum())
            if drop_last:
                counts[wid] = total_events // batch_size
            elif total_events > 0:
                counts[wid] = int(math.ceil(total_events / batch_size))

    return counts


def get_hdf5_dataloader(
    name: str,
    files: str | list[str],
    collate_config: CollateConfig,
    step_size: int | None = None,
    num_workers: int | None = None,
    stage_split_piles: dict[str, list[int] | int] | None = None,
    stage: str | None = None,
    processors: Hdf5ProcessorsType | None = None,
    shuffle_files: bool = False,
    shuffle_batch: bool = False,
    batch_size: int | None = None,
    drop_last: bool = False,
    imbalanced_sampler: ImbalancedSampler | None = None,
    dataloader_kwargs: dict[str, Any] | None = None,
    base_seed: int | None = None,
) -> tuple[DataLoader, int]:
    iterator_modalities = _merge_modalities(collate_config.modalities, collate_config.modalities_metadata)

    _, world_size = resolve_ddp_context()

    if imbalanced_sampler is not None and world_size > 1:
        raise RuntimeError(
            f"Dataset {name!r}: imbalanced_sampler is not supported under DDP (world_size={world_size})."
        )

    n_workers: int = resolve_num_workers(num_workers, world_size=world_size)

    hdf5_dataset = Hdf5IterableDataset(
        name=name,
        files=files,
        modalities=iterator_modalities,
        step_size=step_size,
        num_workers=n_workers if n_workers > 0 else 1,
        stage_split_piles=stage_split_piles,
        stage=stage,
        processors=processors,
        pad_values=collate_config.pad_values if isinstance(collate_config.pad_values, dict) else None,
        shuffle_files=shuffle_files,
        shuffle_batch=shuffle_batch,
        batch_size=batch_size,
        drop_last=drop_last,
        imbalanced_sampler=imbalanced_sampler,
        base_seed=base_seed,
    )

    collate_fn = collate_config.resolved_collate_fn()

    if dataloader_kwargs is None:
        dataloader_kwargs = {}

    dataloader_kwargs.pop("batch_size", None)
    if "num_workers" not in dataloader_kwargs:
        dataloader_kwargs["num_workers"] = n_workers

    if n_workers == 0:
        dataloader_kwargs.pop("prefetch_factor", None)
        dataloader_kwargs.pop("multiprocessing_context", None)
        dataloader_kwargs.pop("persistent_workers", None)
    else:
        dataloader_kwargs.setdefault("worker_init_fn", dataloader_worker_init_fn)

    logging.info(f"Using {n_workers} workers for loading data.")

    hdf5_dataloader = DataLoader(
        hdf5_dataset,
        batch_size=None,
        collate_fn=collate_fn,  # type: ignore[arg-type]
        **dataloader_kwargs,
    )

    return hdf5_dataloader, hdf5_dataset.shape[0]
