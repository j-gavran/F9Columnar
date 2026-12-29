import logging
import os
import re
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from typing import IO, Any, ClassVar

import awkward as ak
import h5py
import hdf5plugin  # noqa: F401  # register hdf5plugin filters (e.g., lz4)
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import uproot
from fsspec.implementations.local import LocalFileSystem
from uproot.exceptions import KeyInFileError
from uproot.source.coalesce import CoalesceConfig
from uproot.source.fsspec import FSSpecSource

BranchFilterType = Callable[[str], bool]
FetchType = Callable[[str, int, int, list[str] | None], np.ndarray]


def to_native(array: np.ndarray) -> np.ndarray:
    """Give the array in the byte sequence of the machine, because `ak.Array` refuses big-endian data."""
    if array.dtype.byteorder == ">":
        return array.astype(array.dtype.newbyteorder("="))

    return array


def to_jagged(data: np.ndarray, mask: np.ndarray) -> ak.Array:
    """Make a jagged array from a padded `(N, M)` block. The array keeps only the `True` slots of `mask`."""
    counts = mask.sum(axis=1)
    return ak.unflatten(to_native(data)[mask], counts)


class MaskRule:
    """The rule that tells which slots of a padded block contain data.

    Parameters
    ----------
    kind : str
        How the rule finds the data. `field` reads a boolean column. `nonzero` keeps the slots of a
        column that are not zero. `pad_value` keeps the slots of a column that are not equal to
        `pad_value`. `min_value` keeps the slots of a column that are at least `min_value`.
    column : str
        The name of the input column that the rule reads, in the names of its spec.
    pad_value : float
        The value of a padded slot. The rule uses it only if `kind` is `pad_value`.
    min_value : float
        The lowest value of a slot with data. The rule uses it only if `kind` is `min_value`.
    """

    KINDS: ClassVar[tuple[str, ...]] = ("field", "nonzero", "pad_value", "min_value")

    def __init__(self, kind: str, column: str, pad_value: float = 0.0, min_value: float = 0.0) -> None:
        self.kind = str(kind)
        self.column = str(column)
        self.pad_value = float(pad_value)
        self.min_value = float(min_value)

        if self.kind not in self.KINDS:
            raise ValueError(f"mask kind {self.kind!r} is not one of {self.KINDS}.")

        if not self.column:
            raise ValueError("mask needs a `column` to read.")

    def apply(self, column: np.ndarray) -> np.ndarray:
        if self.kind == "field":
            return column.astype(bool)

        if self.kind == "nonzero":
            return column != 0

        if self.kind == "min_value":
            return column >= self.min_value  # false for a NaN too

        return column != self.pad_value


class FlatSpec:
    """One input dataset that gives flat fields.

    Give exactly one of `field`, `prefix` or `columns`. Each one reads a different shape of dataset.

    Parameters
    ----------
    dataset : str
        The name of the input dataset to read.
    field : str | None
        The name of the output field of a plain 1-D dataset. The dataset gives one field.
    prefix : str | None
        The start of the name of each output field of a structured 1-D dataset. The dataset gives one
        field for each struct field, with the name `prefix` and then the name of the struct field.
    fields : list[str] | None
        The struct fields to read. If this is `None`, the reader reads all of them. Give this
        parameter only together with `prefix`.
    columns : list[str] | None
        The names of the output fields of a 2-D `(N, F)` dataset, one name for each position.
    """

    def __init__(
        self,
        dataset: str,
        field: str | None = None,
        prefix: str | None = None,
        fields: list[str] | None = None,
        columns: list[str] | None = None,
    ) -> None:
        self.dataset = str(dataset)
        self.field = None if field is None else str(field)
        self.prefix = None if prefix is None else str(prefix)
        self.fields = None if fields is None else [str(name) for name in fields]
        self.columns = None if columns is None else [str(name) for name in columns]

        shapes = [self.field is not None, self.prefix is not None, self.columns is not None]
        if sum(shapes) != 1:
            raise ValueError(f"flat dataset {self.dataset!r}: give exactly one of `field`, `prefix` or `columns`.")

        if self.fields is not None and self.prefix is None:
            raise ValueError(f"flat dataset {self.dataset!r}: `fields` only goes with `prefix`.")


class JaggedSpec:
    """One modality that gives jagged fields. The same `mask` cuts all of them.

    Give exactly one of `datasets`, `dataset` with `prefix`, `dataset` with `columns`, or `regex`.
    Each one reads a different shape of input.

    Parameters
    ----------
    modality : str
        The name of the modality. The writer uses it for the name of the output dataset.
    mask : MaskRule
        The rule that tells which slots of the padded input contain data.
    datasets : dict[str, str] | None
        The output field name of each padded `(N, M)` input dataset, as `dataset -> field`.
    dataset : str | None
        The name of one input dataset. Give it together with `prefix` or with `columns`.
    prefix : str | None
        The start of the name of each output field. With `dataset`, the input is a structured
        `(N, M)` dataset, and it gives one field for each struct field. With `regex`, this text goes
        before the name that the expression found.
    fields : list[str] | None
        The struct fields to read. If this is `None`, the reader reads all of them. Give this
        parameter only together with `dataset` and `prefix`.
    columns : list[str] | None
        The names of the output fields of an `(N, M, F)` input dataset, one name for each position.
        Give this parameter only together with `dataset`.
    regex : str | None
        The expression that collects the columns of a wide table. Group 1 gives the name of the
        field, and group 2 gives the slot.
    """

    def __init__(
        self,
        modality: str,
        mask: MaskRule,
        datasets: dict[str, str] | None = None,
        dataset: str | None = None,
        prefix: str | None = None,
        fields: list[str] | None = None,
        columns: list[str] | None = None,
        regex: str | None = None,
    ) -> None:
        self.modality = str(modality)
        self.mask = mask
        self.datasets = None if datasets is None else {str(k): str(v) for k, v in datasets.items()}
        self.dataset = None if dataset is None else str(dataset)
        self.prefix = "" if prefix is None else str(prefix)
        self.fields = None if fields is None else [str(name) for name in fields]
        self.columns = None if columns is None else [str(name) for name in columns]
        self.regex = None if regex is None else re.compile(str(regex))

        kinds = []
        if self.datasets is not None:
            kinds.append("datasets")
        if self.dataset is not None and self.columns is not None:
            kinds.append("columns")
        if self.dataset is not None and self.columns is None and prefix is not None:
            kinds.append("struct")
        if self.regex is not None:
            kinds.append("regex")

        if len(kinds) != 1:
            raise ValueError(
                f"jagged modality {self.modality!r}: give exactly one of `datasets`, `dataset` with `prefix`, "
                "`dataset` with `columns`, or `regex`."
            )

        self.kind = kinds[0]

        if self.columns is not None and self.mask.column not in self.columns:
            raise ValueError(
                f"jagged modality {self.modality!r}: mask column {self.mask.column!r} is not in `columns`."
            )

        # for `datasets` the mask names the output field or the dataset, read the dataset behind it
        self.mask_dataset = self.mask.column
        if self.datasets is not None and self.mask.column not in self.datasets:
            matches = [dataset for dataset, name in self.datasets.items() if name == self.mask.column]
            if not matches:
                raise ValueError(
                    f"jagged modality {self.modality!r}: mask column {self.mask.column!r} is neither a dataset "
                    f"nor a field of `datasets` {self.datasets}."
                )
            self.mask_dataset = matches[0]

    def input_datasets(self) -> list[str]:
        if self.kind == "datasets" and self.datasets is not None:
            return list(self.datasets)

        if self.dataset is not None:
            return [self.dataset]

        return []


class ReaderLayout:
    """Which datasets of a file give which fields of the output record.

    Parameters
    ----------
    raw : dict[str, Any]
        The `layout:` block of a source. It has two keys, and you must give a minimum of one of
        them. Under `flat`, the key is the input dataset and the value is a `FlatSpec`. A value that
        is a text is the name of the output field, and a value that is empty keeps the name of the
        dataset. Under `jagged`, the key is the modality and the value is a `JaggedSpec`. Each
        `jagged` entry must also have a `mask`. For the permitted shapes, see `FlatSpec` and
        `JaggedSpec`.
    """

    def __init__(self, raw: dict[str, Any]) -> None:
        self.flat: list[FlatSpec] = []

        for dataset, spec in dict(raw.get("flat", {}) or {}).items():
            if isinstance(spec, str):
                self.flat.append(FlatSpec(dataset, field=spec))
            elif spec is None:
                self.flat.append(FlatSpec(dataset, field=dataset))
            else:
                self.flat.append(FlatSpec(dataset, **dict(spec)))

        self.jagged: list[JaggedSpec] = []
        for modality, spec in dict(raw.get("jagged", {}) or {}).items():
            spec = dict(spec)
            mask = spec.pop("mask", None)
            if mask is None:
                raise ValueError(f"jagged modality {modality!r}: a `mask` is required.")

            self.jagged.append(JaggedSpec(modality, MaskRule(**dict(mask)), **spec))

        if not self.flat and not self.jagged:
            raise ValueError("layout: give at least one entry under `flat` or `jagged`.")

    def declared_fields(self) -> set[str]:
        """The names of the output fields that the layout gives before the reader opens a file.

        An entry with `prefix` or `regex` and no `fields` gets the names of its fields only when a
        file is open. Thus this function gives no name for that modality, and the reader never
        reports these fields as unknown fields.
        """
        names: set[str] = set()

        for flat in self.flat:
            if flat.field is not None:
                names.add(flat.field)
            elif flat.columns is not None:
                names.update(flat.columns)
            elif flat.fields is not None:
                names.update(f"{flat.prefix or ''}{field}" for field in flat.fields)

        for jagged in self.jagged:
            if jagged.datasets is not None:
                names.update(jagged.datasets.values())
            elif jagged.columns is not None:
                names.update(jagged.columns)
            elif jagged.fields is not None:
                names.update(f"{jagged.prefix}{field}" for field in jagged.fields)

        return names

    def open_ended(self) -> bool:
        """`True` if an entry gets the names of its fields only when a file is open."""
        for flat in self.flat:
            if flat.prefix is not None and flat.fields is None:
                return True

        for jagged in self.jagged:
            if jagged.kind in ("struct", "regex") and jagged.fields is None:
                return True

        return False

    def datasets(self) -> list[str]:
        """All the input datasets that the layout reads, in the sequence of the declaration."""
        names: list[str] = []
        for flat in self.flat:
            names.append(flat.dataset)

        for jagged in self.jagged:
            names.extend(jagged.input_datasets())

        return names


def _struct_fields(
    fetch: FetchType,
    dataset: str,
    fields: list[str] | None,
    prefix: str,
    keep: Callable[[str], bool],
    exclude: str | None = None,
) -> list[str]:
    """The wanted struct fields of `dataset`: the declared fields, or the fields that are not in `exclude`."""
    if fields is None:
        fields = []
        for name in fetch(dataset, 0, 0, None).dtype.names or ():
            if name != exclude:
                fields.append(name)

    names = []
    for name in fields:
        if keep(f"{prefix}{name}"):
            names.append(name)

    return names


def read_layout(
    layout: ReaderLayout,
    fetch: FetchType,
    wanted_set: set[str] | None,
    start: int,
    stop: int,
) -> dict[str, np.ndarray | ak.Array]:
    """Make the output columns of the rows `[start, stop)` with `fetch`. Read only the wanted fields."""

    def keep(name: str) -> bool:
        return wanted_set is None or name in wanted_set

    columns: dict[str, np.ndarray | ak.Array] = {}

    for flat in layout.flat:
        if flat.field is not None:
            if keep(flat.field):
                columns[flat.field] = to_native(fetch(flat.dataset, start, stop, None))

        elif flat.columns is not None:
            block = to_native(fetch(flat.dataset, start, stop, None))
            for index, name in enumerate(flat.columns):
                if keep(name):
                    columns[name] = block[:, index]

        else:
            prefix = flat.prefix or ""
            names = _struct_fields(fetch, flat.dataset, flat.fields, prefix, keep)

            if names:
                block = fetch(flat.dataset, start, stop, names)
                for name in names:
                    columns[f"{prefix}{name}"] = to_native(block[name])

    for jagged in layout.jagged:
        if jagged.kind == "datasets" and jagged.datasets is not None:
            mask_block = fetch(jagged.mask_dataset, start, stop, None)
            mask = jagged.mask.apply(mask_block)

            for dataset, name in jagged.datasets.items():
                if not keep(name):
                    continue

                block = mask_block if dataset == jagged.mask_dataset else fetch(dataset, start, stop, None)
                columns[name] = to_jagged(block, mask)

        elif jagged.kind == "columns" and jagged.dataset is not None and jagged.columns is not None:
            block = fetch(jagged.dataset, start, stop, None)
            mask = jagged.mask.apply(block[:, :, jagged.columns.index(jagged.mask.column)])
            for index, name in enumerate(jagged.columns):
                if keep(name):
                    columns[name] = to_jagged(block[:, :, index], mask)

        elif jagged.kind == "struct" and jagged.dataset is not None:
            # a `field` mask is bookkeeping, any other mask sits on a data column
            exclude = jagged.mask.column if jagged.mask.kind == "field" else None
            names = _struct_fields(fetch, jagged.dataset, jagged.fields, jagged.prefix, keep, exclude=exclude)
            read_names = list(names)

            if jagged.mask.column not in read_names:
                read_names.append(jagged.mask.column)

            block = fetch(jagged.dataset, start, stop, read_names)
            mask = jagged.mask.apply(block[jagged.mask.column])
            for name in names:
                columns[f"{jagged.prefix}{name}"] = to_jagged(block[name], mask)

    return columns


def _record(columns: dict[str, np.ndarray | ak.Array], reader: str, locator: str, wanted: list[str] | None) -> ak.Array:
    """The chunk as one record. If the reader found no field, this function gives a clear error."""
    if columns:
        return ak.Array(columns)

    raise RuntimeError(
        f"{reader}: {locator!r} holds none of the requested fields {wanted if wanted is not None else '(all)'}. "
        "Check the field names of the source, and the `layout` block for the readers that take one."
    )


class ChunkReader(ABC):
    """Read one file format row by row.

    A subclass makes the flat record that the processors need from the rows `[start, stop)` of one
    file: flat fields `N * dtype` and jagged fields `N * var * dtype`, all at the top level. The
    loader opens a file one time, and then it reads the chunks of that file with `iter_chunks`.

    Parameters
    ----------
    fields : list[str] | None
        The output fields to read. If this is `None`, the reader reads all the fields of the file or
        of the layout.

    Attributes
    ----------
    name : str
        The name of the format, as the `data.reader` key of a source gives it.
    whole_file : bool
        `True` if the reader must decode a full file to give one row. The planner then gives full
        files to one worker.
    ddp_needs_partitions : bool
        `True` if the rows of a file can be in the sequence of the classes. Such a format needs
        partitions to give all the classes to each DDP rank.
    """

    name: ClassVar[str] = ""
    whole_file: ClassVar[bool] = False
    # a format whose rows are class ordered needs partitions to give every DDP rank every class
    ddp_needs_partitions: ClassVar[bool] = True

    def __init__(self, fields: list[str] | None = None) -> None:
        self.fields = None if fields is None else [str(name) for name in fields]
        self.wanted_set = None if self.fields is None else set(self.fields)
        self._path: str | None = None

    def file_path(self, locator: str) -> str:
        """The file path that a `file` entry of the plan points to."""
        return locator

    def _log_fields_outside_layout(self, layout: ReaderLayout) -> None:
        """Tell which of the wanted fields the layout cannot give. Usually they are a spelling error."""
        if self.fields is None or layout.open_ended():
            return None

        unknown = sorted(set(self.fields) - layout.declared_fields())
        if unknown:
            logging.warning(
                f"{type(self).__name__}: the layout produces no {unknown} field(s), they will be missing from "
                f"the arrays. Declared by the layout: {sorted(layout.declared_fields())}."
            )

        return None

    def report_extras(self, locator: str) -> dict[str, Any]:
        """The fields of this format to add to the report of each chunk of this file."""
        return {}

    @abstractmethod
    def num_entries(self, path: str) -> int | None:
        """The number of rows of `path`, from its metadata. It is `None` if the reader cannot read the file."""
        pass

    @abstractmethod
    def open(self, locator: str) -> None:
        """Open one file for `read` and `iter_chunks`."""
        pass

    @abstractmethod
    def read(self, start: int, stop: int) -> ak.Array:
        """Rows `[start, stop)` of the open file."""
        pass

    def iter_chunks(self, start: int, stop: int, step_size: int) -> Iterator[tuple[ak.Array, int, int]]:
        """Give `(arrays, chunk_start, chunk_stop)` for `[start, stop)`, in windows of `step_size` rows."""
        chunk_start = start
        while chunk_start < stop:
            chunk_stop = min(chunk_start + step_size, stop)
            yield self.read(chunk_start, chunk_stop), chunk_start, chunk_stop
            chunk_start = chunk_stop

    def close(self) -> None:
        """Close the open file. If no file is open, this function does nothing."""
        return None

    def __getstate__(self) -> dict[str, Any]:
        # handles never travel to the DataLoader workers, every worker opens its own files
        state = self.__dict__.copy()
        for name in list(state):
            if name.startswith("_"):
                state[name] = None

        return state


class RandomReadFileSystem(LocalFileSystem):
    """Local files that read little more than what they are asked for.

    uproot opens the file again for every group of baskets. The default buffer is a block of the file system, 8 MB on
    CephFS, and the kernel reads ahead as well. That is much more than the baskets of a few branches.
    """

    def _open(self, path: str, mode: str = "rb", block_size: int | None = None, **kwargs: Any) -> IO[Any]:
        file = open(path, mode, buffering=8192)
        # macOS does not have it
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_RANDOM)

        return file


class LocalRootSource(FSSpecSource):
    """The source of uproot for a local file, which makes many small reads at the same time."""

    def __init__(self, file_path: str, **options: Any) -> None:
        # uproot sends its requests in parallel, but reads the ranges of one request after another
        super().__init__(file_path, CoalesceConfig(max_request_ranges=1), **options)

    def _open(self) -> None:
        super()._open()
        self._fs = RandomReadFileSystem()


class RootChunkReader(ChunkReader):
    """A TTree that uproot reads. The plan can give the key in the form `path:key`."""

    name = "root"

    def __init__(
        self,
        key: str | None = None,
        filter_name: BranchFilterType | None = None,
        cache_factor: float = 1.0,
        fields: list[str] | None = None,
    ) -> None:
        super().__init__(fields)
        self.key = None if key is None else str(key)
        self.filter_name = filter_name
        self.cache_factor = float(cache_factor)
        self._tree: uproot.TTree | None = None

        if filter_name is not None and self.fields is not None:
            raise ValueError("Reader 'root' selects its branches with `fields` or with `filter_name`, not with both.")

        if self.filter_name is None and self.fields is not None:
            self.filter_name = self._is_wanted_branch

    def _is_wanted_branch(self, branch: str) -> bool:
        return self.wanted_set is not None and branch in self.wanted_set

    def _locator(self, path: str) -> str:
        if ".root:" in path:
            return path

        if self.key is None:
            raise ValueError(f"{path!r} carries no key and the reader has none, pass `key`.")

        return f"{path}:{self.key}"

    def _open_tree(self, path: str, object_cache: int | None = None, array_cache: str | None = None) -> uproot.TTree:
        handler = None if "://" in path else LocalRootSource
        return uproot.open(self._locator(path), object_cache=object_cache, array_cache=array_cache, handler=handler)

    @property
    def tree(self) -> uproot.TTree | None:
        """The open `TTree`. It is `None` between two files."""
        return self._tree

    def file_path(self, locator: str) -> str:
        if ".root:" in locator:
            return locator.split(".root:", 1)[0] + ".root"

        return locator

    def num_entries(self, path: str) -> int | None:
        try:
            with self._open_tree(path) as tree:
                return int(tree.num_entries)
        except KeyInFileError:
            logging.warning(f"Key {self.key} not found in file {path}. Skipping...")
            return None

    def open(self, locator: str) -> None:
        self.close()
        self._path = locator

        if self.cache_factor <= 0:
            object_cache: int | None = None
            array_cache: str | None = None
        else:
            object_cache = int(100 * self.cache_factor)
            array_cache = f"{int(100 * self.cache_factor)} MB"

        self._tree = self._open_tree(locator, object_cache, array_cache)

    def read(self, start: int, stop: int) -> ak.Array:
        if self._tree is None:
            raise RuntimeError("Open a file before reading.")

        return self._tree.arrays(entry_start=start, entry_stop=stop, filter_name=self.filter_name, library="ak")

    def iter_chunks(self, start: int, stop: int, step_size: int) -> Iterator[tuple[ak.Array, int, int]]:
        if self._tree is None:
            raise RuntimeError("Open a file before reading.")

        iterator = self._tree.iterate(
            library="ak",
            report=True,
            step_size=step_size,
            filter_name=self.filter_name,
            entry_start=start,
            entry_stop=stop,
        )
        for arrays, report in iterator:
            chunk_start, chunk_stop = int(report.tree_entry_start), int(report.tree_entry_stop)

            # a chunk never holds more rows than the window it reports (uproot 5.7.6 fixed it)
            if len(arrays) > chunk_stop - chunk_start:
                arrays = arrays[: chunk_stop - chunk_start]

            yield arrays, chunk_start, chunk_stop

    def close(self) -> None:
        if self._tree is not None:
            self._tree.close()
            self._tree = None


class ParquetChunkReader(ChunkReader):
    """A parquet file. Its columns are the fields, and its list columns give jagged fields."""

    name = "parquet"
    whole_file = True

    def __init__(self, fields: list[str] | None = None) -> None:
        super().__init__(fields)
        self._file: pq.ParquetFile | None = None
        self._columns: list[str] | None = None

    def num_entries(self, path: str) -> int | None:
        return int(pq.read_metadata(path).num_rows)

    def open(self, locator: str) -> None:
        self.close()
        self._path = locator
        self._file = pq.ParquetFile(locator)

        # like the other readers, wanted fields the file does not have are left to the processors
        if self.fields is None:
            self._columns = None
        else:
            stored = set(self._file.schema_arrow.names)
            self._columns = [name for name in self.fields if name in stored]
            missing = sorted(set(self.fields) - stored)
            if missing:
                logging.info(f"{locator!r} has no columns {missing}, reading the rest.")

    def read(self, start: int, stop: int) -> ak.Array:
        if self._file is None:
            raise RuntimeError("Open a file before reading.")

        table = self._file.read(columns=self._columns)
        return self._to_arrays(table.slice(start, stop - start))

    def iter_chunks(self, start: int, stop: int, step_size: int) -> Iterator[tuple[ak.Array, int, int]]:
        if self._file is None:
            raise RuntimeError("Open a file before reading.")

        # batches come in file order, keep the part of each that falls inside [start, stop)
        offset = 0
        for batch in self._file.iter_batches(batch_size=step_size, columns=self._columns, use_threads=False):
            batch_start, batch_stop = offset, offset + batch.num_rows
            offset = batch_stop

            if batch_stop <= start:
                continue

            if batch_start >= stop:
                break

            chunk_start, chunk_stop = max(start, batch_start), min(stop, batch_stop)
            chunk = batch.slice(chunk_start - batch_start, chunk_stop - chunk_start)
            yield self._to_arrays(chunk), chunk_start, chunk_stop

    def _to_arrays(self, table: pa.Table | pa.RecordBatch) -> ak.Array:
        # built column by column, `ak.from_arrow` would wrap everything in option types
        columns: dict[str, np.ndarray | ak.Array] = {}
        for name, column in zip(table.column_names, table.columns):
            if isinstance(column, pa.ChunkedArray):
                column = column.combine_chunks()

            # `ak.to_parquet` writes large_list, pyarrow itself writes list, both are jagged columns
            if pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
                counts = np.diff(column.offsets.to_numpy())
                values = column.flatten().to_numpy(zero_copy_only=False)
                columns[name] = ak.unflatten(values, counts)
            elif pa.types.is_nested(column.type):
                raise ValueError(f"Column {name!r} has type {column.type}, only lists are supported.")
            else:
                columns[name] = column.to_numpy(zero_copy_only=False)

        return _record(columns, "ParquetChunkReader", self._path or "", self.fields)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


class Hdf5ChunkReader(ChunkReader):
    """Plain HDF5 datasets. A `ReaderLayout` gives their fields, and `key` is an optional group path."""

    name = "hdf5"

    def __init__(self, layout: dict[str, Any], fields: list[str] | None = None, key: str | None = None) -> None:
        super().__init__(fields)
        self.layout = ReaderLayout(layout)
        self._log_fields_outside_layout(self.layout)
        self.key = None if key is None else str(key)
        self._file: h5py.File | None = None
        self._group: h5py.Group | None = None

        for jagged in self.layout.jagged:
            if jagged.regex is not None:
                raise ValueError(f"jagged modality {jagged.modality!r}: `regex` only applies to the hdfstore reader.")

    def _open_group(self, path: str) -> tuple[h5py.File, h5py.Group]:
        handle = h5py.File(path, "r")
        group = handle if self.key is None else handle[self.key]
        return handle, group

    def num_entries(self, path: str) -> int | None:
        handle, group = self._open_group(path)
        with handle:
            lengths: dict[str, int] = {}
            for dataset in self.layout.datasets():
                lengths[dataset] = int(group[dataset].shape[0])

        distinct = sorted(set(lengths.values()))
        if len(distinct) != 1:
            raise ValueError(
                f"Hdf5ChunkReader: the datasets of {path} differ in length, {lengths}. "
                "Map only datasets with one row per event in one layout."
            )

        return distinct[0]

    def open(self, locator: str) -> None:
        self.close()
        self._path = locator
        self._file, self._group = self._open_group(locator)

    def _fetch(self, dataset: str, start: int, stop: int, names: list[str] | None) -> np.ndarray:
        if self._group is None:
            raise RuntimeError("Hdf5ChunkReader: open a file before reading.")

        source = self._group[dataset]
        if names is None:
            return source[start:stop]

        return source.fields(names)[start:stop]

    def read(self, start: int, stop: int) -> ak.Array:
        columns = read_layout(self.layout, self._fetch, self.wanted_set, start, stop)
        return _record(columns, "Hdf5ChunkReader", self._path or "", self.fields)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            self._group = None


class HdfStoreChunkReader(ChunkReader):
    """A pandas `HDFStore` table. Wide columns such as `E_0` to `E_199` give jagged fields."""

    name = "hdfstore"

    def __init__(self, key: str, layout: dict[str, Any], fields: list[str] | None = None) -> None:
        super().__init__(fields)
        self.key = str(key)
        self.layout = ReaderLayout(layout)
        self._log_fields_outside_layout(self.layout)
        self._store: pd.HDFStore | None = None
        self._columns: list[str] = []
        # regex modality -> field -> the wide columns of that field in slot order
        self._wide: dict[str, dict[str, list[str]]] = {}

        for flat in self.layout.flat:
            if flat.field is None:
                raise ValueError(f"Flat column {flat.dataset!r}: the hdfstore reader only maps columns to fields.")

        for jagged in self.layout.jagged:
            if jagged.regex is None:
                raise ValueError(f"Jagged modality {jagged.modality!r}: the hdfstore reader only supports `regex`.")

    def _storer(self, store: pd.HDFStore) -> Any:
        storer = store.get_storer(self.key)
        if not storer.is_table:
            raise ValueError(f"{self.key!r} is a fixed-format store, rewrite it with format='table' to read chunks.")

        return storer

    def num_entries(self, path: str) -> int | None:
        with pd.HDFStore(path, "r") as store:
            return int(self._storer(store).nrows)

    def open(self, locator: str) -> None:
        self.close()
        self._path = locator
        self._store = pd.HDFStore(locator, "r")
        self._storer(self._store)
        stored = self._store.select(self.key, start=0, stop=1).columns.tolist()

        self._columns = []
        for flat in self.layout.flat:
            if flat.field is not None and (self.wanted_set is None or flat.field in self.wanted_set):
                self._columns.append(flat.dataset)

        self._wide = {}
        for jagged in self.layout.jagged:
            slots: dict[str, list[tuple[int, str]]] = {}
            for column in stored:
                match = jagged.regex.match(column) if jagged.regex is not None else None
                if match is None:
                    continue

                slots.setdefault(match.group(1), []).append((int(match.group(2)), column))

            if not slots:
                raise ValueError(f"No column of {self.key!r} matches the regex of modality {jagged.modality!r}.")

            wide: dict[str, list[str]] = {}
            for field, pairs in slots.items():
                wanted_field = self.wanted_set is None or f"{jagged.prefix}{field}" in self.wanted_set
                if wanted_field or field == jagged.mask.column:
                    wide[field] = [column for _, column in sorted(pairs)]
                    self._columns.extend(wide[field])

            self._wide[jagged.modality] = wide

    def read(self, start: int, stop: int) -> ak.Array:
        if self._store is None:
            raise RuntimeError("HdfStoreChunkReader: open a file before reading.")

        frame = self._store.select(self.key, start=start, stop=stop, columns=self._columns)

        columns: dict[str, np.ndarray | ak.Array] = {}
        for flat in self.layout.flat:
            if flat.dataset in frame.columns and flat.field is not None:
                columns[flat.field] = frame[flat.dataset].to_numpy()

        for jagged in self.layout.jagged:
            wide = self._wide[jagged.modality]
            mask = jagged.mask.apply(frame[wide[jagged.mask.column]].to_numpy())
            for field, wide_columns in wide.items():
                name = f"{jagged.prefix}{field}"
                if self.wanted_set is None or name in self.wanted_set:
                    columns[name] = to_jagged(frame[wide_columns].to_numpy(), mask)

        return _record(columns, "HdfStoreChunkReader", self._path or "", self.fields)

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None


class NpzChunkReader(ChunkReader):
    """A numpy `npz` archive. A `ReaderLayout` gives its fields, and each worker loads the full archive."""

    name = "npz"
    whole_file = True

    def __init__(self, layout: dict[str, Any], fields: list[str] | None = None) -> None:
        super().__init__(fields)
        self.layout = ReaderLayout(layout)
        self._log_fields_outside_layout(self.layout)
        self._arrays: dict[str, np.ndarray] | None = None

        for jagged in self.layout.jagged:
            if jagged.regex is not None:
                raise ValueError(f"jagged modality {jagged.modality!r}: `regex` only applies to the hdfstore reader.")

    def num_entries(self, path: str) -> int | None:
        # the header of the first mapped array gives the row count without decompressing the data
        dataset = self.layout.datasets()[0]
        with zipfile.ZipFile(path) as archive, archive.open(f"{dataset}.npy") as member:
            version = np.lib.format.read_magic(member)
            if version == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(member)
            else:
                shape, _, _ = np.lib.format.read_array_header_2_0(member)

        return int(shape[0])

    def open(self, locator: str) -> None:
        self.close()
        self._path = locator

        with np.load(locator) as archive:
            self._arrays = {dataset: archive[dataset] for dataset in self.layout.datasets()}

    def _fetch(self, dataset: str, start: int, stop: int, names: list[str] | None) -> np.ndarray:
        if self._arrays is None:
            raise RuntimeError("NpzChunkReader: open a file before reading.")

        block = self._arrays[dataset][start:stop]
        if names is None:
            return block

        return block[names]

    def read(self, start: int, stop: int) -> ak.Array:
        columns = read_layout(self.layout, self._fetch, self.wanted_set, start, stop)
        return _record(columns, "NpzChunkReader", self._path or "", self.fields)

    def close(self) -> None:
        self._arrays = None


class PileChunkReader(ChunkReader):
    """An HDF5 pile that `PileWriterProcessor` wrote. The reader reads one modality after the other.

    Parameters
    ----------
    modalities : dict[str, list[str]]
        `{modality: [field, ...]}`, the fields to read. A modality is a dataset of the pile. A modality
        with no dataset of its own, an event token for example, reads its fields from `events`.
    varlen : bool
        `True` if the piles are packed, `False` if they are padded.
    pad_values : dict[str, float] or float or None
        The padding value of each modality, or one value for all of them. The reader uses it only for
        a padded pile that has no `valid` column.
    """

    name = "piles"
    whole_file = False
    # a pile holds a random mix of the events of every source, so any DDP shard is representative
    ddp_needs_partitions = False

    def __init__(
        self,
        modalities: dict[str, list[str]],
        varlen: bool,
        pad_values: dict[str, float] | float | None = None,
    ) -> None:
        super().__init__(None)

        self.modalities: dict[str, list[str]] = {}
        for dataset, fields in modalities.items():
            self.modalities[str(dataset)] = []
            for field in fields:
                self.modalities[str(dataset)].append(str(field))

        self.varlen = bool(varlen)
        self.pad_values = pad_values

        self._file: h5py.File | None = None
        self._datasets: dict[str, list[str]] = {}
        self._available_fields: dict[str, set[str]] = {}
        self._is_flat: dict[str, bool] = {}

    def report_extras(self, locator: str) -> dict[str, Any]:
        return {"pile_name": os.path.basename(locator).split(".")[0]}

    def _length_dataset(self, handle: h5py.File) -> str:
        """The dataset whose first dimension gives the number of events."""
        if "events" in handle:
            return "events"

        if self.varlen:
            raise RuntimeError(f"Packed pile {handle.filename!r} has no 'events' dataset to count.")

        for dataset in self.modalities:
            if dataset in handle:
                return dataset

        raise RuntimeError(f"None of the modalities {sorted(self.modalities)} is in pile {handle.filename!r}.")

    def num_entries(self, path: str) -> int | None:
        with h5py.File(path, "r") as handle:
            return int(handle[self._length_dataset(handle)].shape[0])

    def open(self, locator: str) -> None:
        self.close()
        self._path = locator
        self._file = h5py.File(locator, "r")

        # the fields to read from each dataset of this pile
        self._datasets = {}
        for modality, fields in self.modalities.items():
            dataset = modality
            if modality not in self._file and "events" in self._file:
                dataset = "events"

            if dataset not in self._datasets:
                self._datasets[dataset] = []

            for field in fields:
                if field not in self._datasets[dataset]:
                    self._datasets[dataset].append(field)

        self._available_fields, self._is_flat = {}, {}
        for dataset in self._datasets:
            if dataset in self._file and self._file[dataset].dtype.names is not None:
                self._available_fields[dataset] = set(self._file[dataset].dtype.names)
                # a flat modality is one row per event, a jagged one is packed or padded
                self._is_flat[dataset] = self._file[dataset].ndim == 1 and f"{dataset}_culens" not in self._file
            else:
                self._available_fields[dataset] = set()
                self._is_flat[dataset] = False

    def _pad_value_for(self, modality: str) -> float | None:
        if self.pad_values is None:
            return None

        if isinstance(self.pad_values, (int, float)):
            return float(self.pad_values)

        return self.pad_values.get(modality)

    def _fields(self, dataset: str) -> list[str]:
        """The wanted fields that the pile contains."""
        available = self._available_fields.get(dataset, set())
        return [field for field in self._datasets.get(dataset, []) if field in available]

    def _read_flat(self, dataset: str, rows: slice) -> dict[str, np.ndarray]:
        fields = self._fields(dataset)
        if not fields:
            return {}

        block = self._file[dataset][rows]  # type: ignore[index]
        return {field: to_native(np.array(block[field], copy=True)) for field in fields}

    def _read_packed(self, dataset: str, rows: slice) -> dict[str, ak.Array]:
        fields = self._fields(dataset)
        if not fields:
            return {}

        cu_seqlens = self._file[f"{dataset}_culens"][rows.start : rows.stop + 1]  # type: ignore[index]
        packed = slice(int(cu_seqlens[0]), int(cu_seqlens[-1]))

        block = self._file[dataset][packed]  # type: ignore[index]

        # `cu_seqlens` is already the offsets of the window, so every field wraps its packed
        # buffer with the one shared index instead of rebuilding it from counts
        offsets = ak.index.Index64((cu_seqlens - cu_seqlens[0]).astype(np.int64))

        out: dict[str, ak.Array] = {}
        for field in fields:
            content = ak.contents.NumpyArray(to_native(np.array(block[field], copy=True)))
            out[field] = ak.Array(ak.contents.ListOffsetArray(offsets, content))

        return out

    def _read_padded(self, dataset: str, rows: slice) -> dict[str, ak.Array]:
        fields = self._fields(dataset)
        if not fields:
            return {}

        has_valid = "valid" in self._available_fields.get(dataset, set())

        block = self._file[dataset][rows]  # type: ignore[index]

        if has_valid:
            valid = np.array(block["valid"], copy=True)
        else:
            pad_value = self._pad_value_for(dataset)
            if pad_value is None:
                raise RuntimeError(f"Padded modality {dataset!r} has no 'valid' column and no pad_value configured.")

            reference = next(field for field in fields if field != "valid")
            valid = np.array(block[reference], copy=True) != pad_value

        out: dict[str, ak.Array] = {}
        for field in fields:
            out[field] = to_jagged(np.array(block[field], copy=True), valid)

        return out

    def read(self, start: int, stop: int) -> ak.Array:
        if self._file is None:
            raise RuntimeError("PileChunkReader: open a file before reading.")

        rows = slice(start, stop)

        columns: dict[str, np.ndarray | ak.Array] = {}
        for dataset in self._datasets:
            if dataset not in self._file:
                continue

            if self._is_flat[dataset]:
                fields: dict[str, Any] = self._read_flat(dataset, rows)
            elif self.varlen:
                fields = self._read_packed(dataset, rows)
            else:
                fields = self._read_padded(dataset, rows)

            for name, values in fields.items():
                if name in columns:
                    raise RuntimeError(f"Field name collision for {name}. HDF5 fields must be globally unique!")

                columns[name] = values

        return _record(columns, "PileChunkReader", self._path or "", self.fields)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


CHUNK_READERS: dict[str, type[ChunkReader]] = {
    RootChunkReader.name: RootChunkReader,
    ParquetChunkReader.name: ParquetChunkReader,
    Hdf5ChunkReader.name: Hdf5ChunkReader,
    HdfStoreChunkReader.name: HdfStoreChunkReader,
    NpzChunkReader.name: NpzChunkReader,
    PileChunkReader.name: PileChunkReader,
}


def get_chunk_reader(
    name: str,
    fields: list[str] | None = None,
    key: str | None = None,
    layout: dict[str, Any] | None = None,
    filter_name: BranchFilterType | None = None,
    cache_factor: float = 1.0,
    modalities: dict[str, list[str]] | None = None,
    varlen: bool | None = None,
    pad_values: dict[str, float] | float | None = None,
) -> ChunkReader:
    """Make the reader with the name `name`, and make sure that it gets the arguments that it needs.

    Parameters
    ----------
    name : str
        The name of the format, one of the keys of `CHUNK_READERS`.
    fields : list[str] | None
        The output fields to read. The `piles` reader takes no `fields`, because `modalities` gives
        them.
    key : str | None
        The name of the TTree of the `root` reader, or the key of the `hdfstore` reader. The
        `hdf5` reader can use it for a group path.
    layout : dict[str, Any] | None
        The `layout:` block of the `hdf5`, `hdfstore` and `npz` readers, see `ReaderLayout`.
    filter_name : BranchFilterType | None
        The filter for the branches of the `root` reader. Give it or `fields`, not both.
    cache_factor : float
        The size of the uproot cache of the `root` reader. Give `0.0` to read each entry one time.
    modalities : dict[str, list[str]] | None
        The datasets and the fields of the `piles` reader, which needs them. No other reader takes
        this argument, see `PileChunkReader`.
    varlen : bool | None
        `True` if the piles are packed, `False` if they are padded. The `piles` reader needs it.
    pad_values : dict[str, float] | float | None
        The padding value of each modality of the `piles` reader, for a padded pile with no `valid`
        column.
    """
    if name not in CHUNK_READERS:
        raise ValueError(f"Unknown reader {name!r}, expected one of {sorted(CHUNK_READERS)}.")

    if name in ("root", "hdfstore") and key is None:
        raise ValueError(f"reader {name!r} needs `key` (the TTree name or the HDFStore key).")

    if name in ("parquet", "npz", "piles") and key is not None:
        raise ValueError(f"reader {name!r} does not use `key`, remove it.")

    if name in ("hdf5", "hdfstore", "npz") and layout is None:
        raise ValueError(f"reader {name!r} needs a `layout` block that maps its datasets onto fields.")

    if name in ("root", "parquet") and layout is not None:
        raise ValueError(f"reader {name!r} reads its columns as they are and takes no `layout`.")

    if name == "piles":
        if fields is not None or layout is not None:
            raise ValueError("reader 'piles' takes no `fields` or `layout`, `modalities` gives its fields.")

        if modalities is None or varlen is None:
            raise ValueError("reader 'piles' needs `modalities` and `varlen` of the piles.")

        return PileChunkReader(modalities, varlen, pad_values)

    pile_only = []
    for argument, value in (("modalities", modalities), ("varlen", varlen), ("pad_values", pad_values)):
        if value is not None:
            pile_only.append(argument)

    if pile_only:
        raise ValueError(f"reader {name!r} takes no {pile_only} argument(s), they are for the piles.")

    if name == "root":
        return RootChunkReader(key=key, filter_name=filter_name, cache_factor=cache_factor, fields=fields)

    if name == "parquet":
        return ParquetChunkReader(fields=fields)

    if name == "hdf5":
        return Hdf5ChunkReader(layout or {}, fields=fields, key=key)

    if name == "hdfstore":
        return HdfStoreChunkReader(key or "", layout or {}, fields=fields)

    return NpzChunkReader(layout or {}, fields=fields)
