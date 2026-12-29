import json
import logging
import multiprocessing
import os
from collections import deque
from typing import Any

import awkward as ak
import h5py
import hdf5plugin
import numpy as np

from f9columnar.pipeline.processors import Processor
from f9columnar.utils.ak_helpers import ak_pack
from f9columnar.utils.helpers import sanitize_invalid

HDF5_SUPPORTED_COMPRESSIONS = {"gzip", "lzf", "szip", "lz4"}
HDF5_CHUNK_TARGET_BYTES = 1024 * 1024  # aim for 1 MiB per chunk
HDF5_CHUNK_MIN_ROWS = 8
HDF5_CHUNK_MAX_ROWS = 65536


def _resolve_compression(compression: str) -> str | hdf5plugin.LZ4:
    if compression == "lz4":
        return hdf5plugin.LZ4(nbytes=0)
    return compression


class ArraysPileWriter:
    def __init__(self, file_path: str) -> None:
        """HDF5 data writer utility class for writting awkward arrays to HDF5 file.

        Parameters
        ----------
        file_path : str
            Path to the created HDF5 file.

        References
        ----------
        .. [1] https://docs.h5py.org/en/stable/high/group.html#h5py.Group.create_dataset
        .. [2] https://docs.h5py.org/en/stable/high/dataset.html
        .. [3] https://pythonforthelab.com/blog/how-to-use-hdf5-files-in-python/

        """
        super().__init__()
        self.file_path = file_path

        self._write_handle: h5py.File | None = None
        self._write_mode: str = "a"

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_write_handle"] = None
        return state

    def _get_write_handle(self, mode: str = "a") -> h5py.File:
        if self._write_handle is not None and self._write_mode != mode:
            self._write_handle.close()
            self._write_handle = None

        if self._write_handle is None:
            self._write_handle = h5py.File(self.file_path, mode)
            self._write_mode = mode

        return self._write_handle

    def _flush_write_handle(self) -> None:
        if self._write_handle is not None:
            self._write_handle.flush()

    def _close_write_handle(self) -> None:
        if self._write_handle is not None:
            self._write_handle.close()
            self._write_handle = None

    def create_datasets(
        self,
        dataset_names: str | list[str],
        mode: str = "w",
        shape: tuple | None = None,
        chunks: bool | tuple | None = None,
        maxshape: tuple | None = None,
        dtype: str | np.dtype = "float32",
        compression: str = "lz4",
        shuffle_filter: bool = True,
        compression_opts: int | None = None,
    ) -> None:
        if maxshape is not None and shape is None:
            raise RuntimeError("Shape must be provided if maxshape is provided!")

        if compression not in HDF5_SUPPORTED_COMPRESSIONS:
            raise ValueError(f"Supported compressions are: {HDF5_SUPPORTED_COMPRESSIONS}.")

        if type(dataset_names) is str:
            dataset_names = [dataset_names]

        if chunks in {None, False} and (maxshape is not None or compression is not None):
            chunks = True

        f = self._get_write_handle(mode)
        for dataset_name in dataset_names:
            dataset_name_split = dataset_name.split("/")

            f_obj = f
            for i, group in enumerate(dataset_name_split):
                if i == len(dataset_name_split) - 1:
                    f_obj.create_dataset(
                        group,
                        shape=shape,
                        chunks=chunks,
                        maxshape=maxshape,
                        dtype=dtype,
                        shuffle=shuffle_filter,
                        compression=_resolve_compression(compression),
                        compression_opts=compression_opts,
                    )
                elif i == 0:
                    if group not in f_obj:
                        g = f.create_group(group)
                        f_obj = g
                    else:
                        f_obj = f_obj[group]
                else:
                    g = g.create_group(group)
                    f_obj = g

    def add_data(
        self,
        data_dct: dict[str, np.ndarray],
        dataset_name: str,
        idx: tuple[int, int],
        resize: tuple | None = None,
    ) -> None:
        f = self._get_write_handle("a")
        dataset = f[dataset_name]

        if resize:
            dataset.resize(resize)

        start, end = idx
        rows = np.zeros((end - start, *dataset.shape[1:]), dtype=dataset.dtype)
        for column_name, column_data in data_dct.items():
            rows[column_name] = column_data

        # all columns in one write: a write of its own for every column compresses and stores the chunks every time
        dataset[start:end] = rows

    def add_array(
        self,
        data: np.ndarray,
        dataset_name: str,
        idx: tuple[int, int],
        resize: tuple | None = None,
    ) -> None:
        f = self._get_write_handle("a")
        dataset = f[dataset_name]

        if resize:
            dataset.resize(resize)

        start, end = idx
        dataset[start:end] = data

    def add_metadata(self, metadata_dct: dict[str, Any], group_name: str | None = None) -> None:
        f = self._get_write_handle("a")
        if group_name is not None:
            group = f[group_name]
        else:
            group = f

        # an appending run rewrites the metadata of a pile it already wrote
        if "metadata" in group:
            del group["metadata"]

        group.create_dataset("metadata", data=json.dumps(metadata_dct))


class PileWriterProcessor(Processor):
    _skip_auto_count = True

    def __init__(
        self,
        output_files_path: str,
        name: str = "pileWriterProcessor",
        flat_column_names: list[str] | None = None,
        jagged_column_names: dict[str, list[str]] | None = None,
        default_chunk_shape: int = 1024,
        custom_chunk_shape_dct: dict[str, int] | None = None,
        hdf5_chunk_shape: int | None = None,
        max_lengths: dict[str, int] | int | None = 10,
        pad_values: dict[str, float] | float | None = 0.0,
        sort_by_variable: dict[str, str | None] | None = None,
        n_piles: int | None = None,
        pile_assignment: str = "random",
        enforce_dtypes: dict[str, str] | None = None,
        full_metadata: bool = True,
        max_workers: int | None = None,
        append: bool = False,
        varlen: bool = False,
        enforce_varlen_max_length: bool = False,
        valid: bool | dict[str, tuple[str, list[int]]] | None = None,
        extra_metadata: dict[str, Any] | None = None,
        kfolds_modulo: int | None = None,
        kfolds_field: str | None = None,
        **pile_kwargs: Any,
    ) -> None:
        """HDF5 writer for physics objects. It supports both flat and jagged arrays.

        Parameters
        ----------
        output_files_path : str
            Path to the output HDF5 files.
        postprocessor_name : str, optional
            Name of the postprocessor to use in the graph. Default is "pileWriterProcessor".
        flat_column_names : list[str] | None, optional
            List of flat column names to be saved in the HDF5 file. If None, jagged_column_names must be provided.
        jagged_column_names : dict[str, list[str]] | None, optional
            Dictionary of jagged column names to be saved in the HDF5 file. The keys are the names of the physics
            objects (e.g. electrons, jets, etc.), and the values are lists of column names for each physics object.
            If None, flat_column_names must be provided.
        default_chunk_shape : int, optional
            Number of events of one pile-assignment window. Each incoming batch is split into windows of this
            many events and every window goes to its own pile, so a small value mixes the classes finely across
            the piles. It does not set the on-disk HDF5 chunking, see `hdf5_chunk_shape`.
        custom_chunk_shape_dct : dict[str, int] | None, optional
            Dictionary of custom pile-assignment window sizes for each physics process. The keys are the names of
            the physics processes, and the values are the window sizes. If None, default_chunk_shape will be used
            for all processes.
        hdf5_chunk_shape : int | None, optional
            Number of rows of one on-disk HDF5 chunk, for every dataset. If None (default), each dataset gets the
            row count that makes its chunks about `HDF5_CHUNK_TARGET_BYTES` big, from the byte size of its rows.
            A chunk is the unit of one compression filter pass, so chunks of a few rows make every read decode
            thousands of them.
        max_lengths : dict[str, int] | int | None, optional
            Maximum length of the jagged arrays. If an int is provided, it will be used for all jagged arrays.
            If a dictionary is provided, the keys must match the keys in jagged_column_names and the values are the
            maximum lengths for each jagged array.
        pad_values : dict[str, float] | float | None, optional
            Values to pad the jagged arrays with. If a float is provided, it will be used for all jagged arrays.
            If a dictionary is provided, the keys must match the keys in jagged_column_names and the values are the
            pad values for each jagged array. If None, no padding will be applied and the resulting arrays will be
            numpy masked arrays.
        sort_by_variable : dict[str, str | None] | None, optional
            Per-object sort field used to order each jagged list in descending order before truncation/packing.
            Keys must match keys in jagged_column_names, values are field names on the ak.Array to sort by (e.g.
            "el_pt"). A value of None for a given object (or a missing key) leaves that object in its input order.
            If sort_by_variable itself is None (default), no sorting is applied for any object.
        n_piles : int | None, optional
            Number of piles to split the data into. If None, the data will be saved in a single dataset.
        pile_assignment : str, optional
            Method of assigning data to piles. Can be 'deque' or 'random'. If 'deque', the data will be assigned to
            piles in a double-ended queue fashion. If 'random', the data will be assigned to piles randomly.
        enforce_dtypes : dict[str, str] | None, optional
            Dictionary of dtypes to enforce for each column. The keys are the column names and the values are the dtypes.
            If None, the dtypes will be inferred from the arrays.
        full_metadata : bool, optional
            If True, full metadata will be saved in the HDF5 file. If False, reduced metadata will be saved.
        max_workers : int, optional
            Number of workers to use for writing the data. Default is 1.
        append : bool, optional
            If True, data will be appended to existing datasets if the file already exists. If False (default),
            existing datasets will be overwritten.
        varlen : bool, optional
            If True, jagged arrays will be saved as packed arrays with an additional dataset for the sequence lengths.
            If False (default), jagged arrays will be saved as padded arrays with a fixed maximum length.
        enforce_varlen_max_length : bool, optional
            If True, enforces that the maximum length of varlen arrays does not exceed the specified max_lengths.
            If False (default), varlen arrays can have any length.
        valid : bool | dict[str, tuple[str, list[int]]] | None, optional
            Controls writing an extra boolean "valid" column inside each jagged object struct:
            - `None` (default): nothing is written.
            - `True`: "valid" is `True` where a slot holds real data and `False` where it is padding.
            - `dict[str, tuple[str, list[int]]]`: same as the bool case, additionally ANDed with
              `arrays[type_field] in keep_values` for each jagged object matched by prefix. E.g.
              `{"el": ("el_type", [2])}` requires `el_type` to be 2 for every electrons slot.
        extra_metadata : dict[str, Any] | None, optional
            Additional metadata entries to merge into the HDF5 metadata. Useful for persisting auxiliary information
            so it can be recovered by downstream consumers.
        kfolds_modulo : int | None, optional
            Number of folds. An event goes to the fold `arrays[kfolds_field] % kfolds_modulo`, into a
            `fold_{k}` subdirectory of `output_files_path`. Must be 2 or more. Give it with `kfolds_field`.
        kfolds_field : str | None, optional
            Flat field that gives the fold of an event, for example the event number. Give it with `kfolds_modulo`.
        **pile_kwargs : Any
            Additional keyword arguments to be passed to the h5py.File.create_dataset method.
        """
        super().__init__(name=name)
        if flat_column_names is not None and len(flat_column_names) == 0:
            logging.warning("flat_column_names is an empty list, no flat arrays will be saved.")
            flat_column_names = None

        if jagged_column_names is not None and len(jagged_column_names) == 0:
            logging.warning("jagged_column_names is an empty dictionary, no jagged arrays will be saved.")
            jagged_column_names = None

        if flat_column_names is None and jagged_column_names is None:
            raise ValueError("At least one of flat_column_names or jagged_column_names must be provided.")

        if ".hdf5" in output_files_path.lower():
            raise ValueError("output_files_path should be a directory, not a file path!")

        os.makedirs(output_files_path, exist_ok=True)
        self.output_files_path = output_files_path

        self.chunk_shape = default_chunk_shape
        self.custom_chunk_shape_dct = custom_chunk_shape_dct
        self.hdf5_chunk_shape = hdf5_chunk_shape

        if max_workers == 0 or max_workers is None:
            self.max_workers = 1
        elif max_workers == -1:
            self.max_workers = multiprocessing.cpu_count()
        else:
            self.max_workers = max_workers

        if n_piles is None:
            self.n_piles = self.max_workers
        else:
            self.n_piles = n_piles

        if self.n_piles < self.max_workers:
            raise ValueError("Raise n_piles or lower the number of workers.")

        self.pile_assignment = pile_assignment
        self.enforce_dtypes = enforce_dtypes
        self.full_metadata = full_metadata
        self.append = append
        self.varlen = varlen
        self.enforce_varlen_max_length = enforce_varlen_max_length
        self.extra_metadata = extra_metadata

        if (kfolds_modulo is None) != (kfolds_field is None):
            raise ValueError("kfolds_modulo and kfolds_field must be provided together.")

        if kfolds_modulo is not None and kfolds_modulo < 2:
            raise ValueError("kfolds_modulo must be 2 or more.")

        self.kfolds_modulo = 0 if kfolds_modulo is None else kfolds_modulo
        self.kfolds_field = kfolds_field

        self.valid = valid
        self._valid_ref_column: dict[str, str] = {}

        if valid and jagged_column_names is not None:
            # copied, the caller may build several writers from the same dict
            jagged_column_names = {obj_name: list(cols) for obj_name, cols in jagged_column_names.items()}

            for obj_name, cols in jagged_column_names.items():
                if "valid" in cols:
                    raise ValueError("'valid' is a reserved column name!")

                self._valid_ref_column[obj_name] = cols[0]
                cols.append("valid")

            if self.enforce_dtypes is None:
                self.enforce_dtypes = {}

            self.enforce_dtypes["valid"] = "bool"

        self.pile_kwargs = pile_kwargs

        self.object_info_dct: dict[str, dict[str, int]] = {}
        # kfold index -> dataset name -> pile index -> write offsets of that pile
        self.k_object_piles_info_dct: dict[int, dict[str, dict[int, dict[str, int]]]] = {}

        self.object_column_names_dct: dict[str, list[str]] = {}

        self.pad_values: dict[str, float] | None = None
        self.max_lengths: dict[str, int] = {}
        self.sort_by_variable: dict[str, str | None] = {}

        self.k_writers: dict[int, list[ArraysPileWriter]] = {}

        if flat_column_names is not None:
            self.write_flat = True
            self.object_column_names_dct["events"] = flat_column_names
        else:
            self.write_flat = False

        if jagged_column_names is not None:
            self.write_jagged = True

            self._set_max_lengths(jagged_column_names, max_lengths)
            self._set_pad_values(jagged_column_names, pad_values)
            self._set_sort_by_variable(jagged_column_names, sort_by_variable)

            for physics_object_name, physics_object_column_names in jagged_column_names.items():
                self.object_column_names_dct[physics_object_name] = physics_object_column_names
        else:
            self.write_jagged = False

        self.flat_column_names, self.jagged_column_names = flat_column_names, jagged_column_names

        # kfold index -> the pile rotation of that fold
        self._pile_deques: dict[int, deque[int]] = {}

        self._has_piles_lst = False
        self._current_pile_idx = 0

        self._use_kfolds = kfolds_modulo is not None
        self._k_created_datasets: dict[int, bool] = {}
        if self._use_kfolds:
            logging.info(f"Using k-folds with modulo {kfolds_modulo} and field {kfolds_field}.")
            for k in range(self.kfolds_modulo):
                self._k_created_datasets[k] = False
                self.k_object_piles_info_dct[k] = {}
                self.k_writers[k] = []
                os.makedirs(os.path.join(self.output_files_path, f"fold_{k}"), exist_ok=True)
        else:
            self._k_created_datasets[0] = False
            self.k_object_piles_info_dct[0] = {}
            self.k_writers[0] = []

        self._current_kfold_idx: int = 0

        self._worker_id: int
        self._current_dataset_name: str
        self._piles_lst: list[int]

    def _setup_piles_lst(self, worker_id: int) -> None:
        if self._has_piles_lst:
            return None

        piles_lst_split = np.array_split([i for i in range(self.n_piles)], self.max_workers)
        self._piles_lst = [int(i) for i in piles_lst_split[worker_id]]

        if self.pile_assignment == "deque":
            for kfold_idx in self.k_writers:
                self._pile_deques[kfold_idx] = deque(range(len(self._piles_lst)))

        self._worker_id = worker_id
        self._has_piles_lst = True

    def _set_max_lengths(
        self, jagged_column_names: dict[str, list[str]], max_lengths: dict[str, int] | int | None
    ) -> None:
        if max_lengths is None:
            self.max_lengths = {}
        elif type(max_lengths) is int:
            self.max_lengths = {column_name: max_lengths for column_name in jagged_column_names.keys()}
        elif type(max_lengths) is dict:
            self.max_lengths = max_lengths
        else:
            raise TypeError("max_lengths must be an int, None or a dictionary with column names as keys.")

        zero_lengths = [name for name, length in (self.max_lengths or {}).items() if int(length) <= 0]
        if zero_lengths:
            raise ValueError("Disable jagged writing instead of asking for zero objects per event!")

        # padded output pads every jagged object to its max_length, varlen packs at natural length
        if not self.varlen:
            no_length = [name for name in jagged_column_names if name not in self.max_lengths]
            if no_length:
                raise ValueError(f"Padded output (varlen=False) needs a max_length for object(s) {no_length}!")

    def _set_pad_values(
        self, jagged_column_names: dict[str, list[str]], pad_values: dict[str, float] | float | None
    ) -> None:
        if pad_values is None:
            self.pad_values = None
        elif type(pad_values) is float:
            self.pad_values = {column_name: pad_values for column_name in jagged_column_names.keys()}
        elif type(pad_values) is dict:
            self.pad_values = pad_values

            if not self.varlen:
                no_pad = [name for name in jagged_column_names if name not in pad_values]
                if no_pad:
                    raise ValueError(f"Padded output (varlen=False) needs a pad_value for object(s) {no_pad}!")
        else:
            raise TypeError("pad_values must be a float, None or a dictionary with column names as keys.")

    def _set_sort_by_variable(
        self,
        jagged_column_names: dict[str, list[str]],
        sort_by_variable: dict[str, str | None] | None,
    ) -> None:
        if sort_by_variable is None:
            self.sort_by_variable = {}
            return None

        if type(sort_by_variable) is not dict:
            raise TypeError("sort_by_variable must be a dictionary with physics object names as keys, or None.")

        unknown_keys = set(sort_by_variable) - set(jagged_column_names)
        if unknown_keys:
            raise ValueError(
                f"sort_by_variable keys {sorted(unknown_keys)} do not match any jagged object in "
                f"jagged_column_names ({list(jagged_column_names)})."
            )

        self.sort_by_variable = sort_by_variable

    def _make_metadata(self, events_metadata: dict[str, Any], jagged_metadata: dict[str, Any]) -> dict[str, Any]:
        metadata = events_metadata | jagged_metadata

        if not self.full_metadata:
            metadata = {}

        metadata["pad_values"] = self.pad_values
        metadata["max_lengths"] = self.max_lengths if self.max_lengths else None
        metadata["sort_by_variable"] = self.sort_by_variable if self.sort_by_variable else None
        metadata["varlen"] = self.varlen
        metadata["enforce_varlen_max_length"] = self.enforce_varlen_max_length

        if self.extra_metadata is not None:
            metadata.update(self.extra_metadata)

        return metadata

    @staticmethod
    def _get_primitive_from_type(type_obj: Any) -> Any:
        """Traverse the awkward type hierarchy to find the innermost primitive dtype.

        Handles both flat (N * dtype) and jagged (N * var * dtype) layouts.
        """
        content = type_obj.content
        while not hasattr(content, "primitive"):
            content = content.content
        return content.primitive

    def _get_flat_dtypes(self, arrays: ak.Array) -> np.dtype:
        dtypes_dct: dict[str, Any] = {"names": [], "formats": []}

        if self.flat_column_names is None:
            raise RuntimeError("Flat column names must be provided for flat arrays!")

        for column_name in self.flat_column_names:
            if column_name not in arrays.fields:
                raise RuntimeError(f"Column {column_name} not found in arrays!")

            dtypes_dct["names"].append(column_name)

            if self.enforce_dtypes is not None and column_name in self.enforce_dtypes:
                dtypes_dct["formats"].append(self.enforce_dtypes[column_name])
            else:
                dtypes_dct["formats"].append(self._get_primitive_from_type(ak.type(arrays[column_name])))

        return np.dtype(dtypes_dct)  # type: ignore

    def _get_jagged_dtypes(self, arrays: ak.Array) -> dict[str, np.dtype]:
        dtypes_dct: dict[str, np.dtype] = {}

        if self.jagged_column_names is None:
            raise RuntimeError("Jagged column names must be provided for jagged arrays!")

        for physics_object_name, physics_object_column_names in self.jagged_column_names.items():
            dct: dict[str, list[str]] = {"names": [], "formats": []}

            for column_name in physics_object_column_names:
                field_name = self._column_field_name(physics_object_name, column_name)

                if field_name not in arrays.fields:
                    raise RuntimeError(f"Column {field_name} not found in arrays!")

                dct["names"].append(column_name)

                if self.enforce_dtypes is not None and column_name in self.enforce_dtypes:
                    dct["formats"].append(self.enforce_dtypes[column_name])
                else:
                    dct["formats"].append(self._get_primitive_from_type(ak.type(arrays[field_name])))

            dtypes_dct[physics_object_name] = np.dtype(dct)  # type: ignore

        return dtypes_dct

    def _storage_chunk_rows(self, row_nbytes: int) -> int:
        """Rows of one on-disk HDF5 chunk of a dataset whose rows hold `row_nbytes` bytes each."""
        if self.hdf5_chunk_shape is not None:
            return int(self.hdf5_chunk_shape)

        rows = HDF5_CHUNK_TARGET_BYTES // max(int(row_nbytes), 1)
        return max(HDF5_CHUNK_MIN_ROWS, min(HDF5_CHUNK_MAX_ROWS, rows))

    def _create_events_datasets(self, dtype: np.dtype, kfold_idx: int) -> dict[str, Any]:
        if self.flat_column_names is None:
            raise RuntimeError("Flat column names must be provided for event datasets!")

        writers: list[ArraysPileWriter] = []
        metadata: dict[str, Any] = {}

        for i in self._piles_lst:
            if self._use_kfolds:
                file_name = os.path.join(self.output_files_path, f"fold_{kfold_idx}", f"p{i}.hdf5")
            else:
                file_name = os.path.join(self.output_files_path, f"p{i}.hdf5")

            writers.append(ArraysPileWriter(file_name))

        piles_info = self.k_object_piles_info_dct[kfold_idx]
        piles_info["events"] = {}

        for p, w in zip(self._piles_lst, writers):
            existing_size = None
            if self.append and os.path.isfile(w.file_path):
                with h5py.File(w.file_path, "r") as f:
                    # an earlier run may have written jagged objects only
                    existing_size = f["events"].shape[0] if "events" in f else None

            if existing_size is not None:
                piles_info["events"][p] = {
                    "current_idx": existing_size,
                    "current_shape": existing_size,
                }
            else:
                w.create_datasets(
                    dataset_names=["events"],
                    # a pile an appending run already wrote its jagged objects into must survive
                    mode="a" if self.append and os.path.isfile(w.file_path) else "w",
                    shape=(0,),
                    chunks=(self._storage_chunk_rows(dtype.itemsize),),
                    maxshape=(None,),
                    dtype=dtype,
                    **self.pile_kwargs,
                )
                piles_info["events"][p] = {
                    "current_idx": 0,
                    "current_shape": 0,
                }
                self._writers_with_new_datasets.add(w.file_path)

        metadata["events_columns"] = self.flat_column_names

        self.object_column_names_dct["events"] = self.flat_column_names

        self.k_writers[kfold_idx] = writers

        return metadata

    def _create_jagged_datasets(self, dtype: dict[str, np.dtype], kfold_idx: int) -> dict[str, Any]:
        if self.jagged_column_names is None:
            raise RuntimeError("Jagged column names must be provided for jagged datasets!")

        metadata: dict[str, Any] = {}
        piles_info = self.k_object_piles_info_dct[kfold_idx]

        if len(self.k_writers[kfold_idx]) == 0:
            has_writers = False
            writers: list[ArraysPileWriter] = []
        else:
            has_writers = True
            writers = self.k_writers[kfold_idx]

        for i, (physics_object_name, physics_object_column_names) in enumerate(self.jagged_column_names.items()):
            if i == 0 and not has_writers:
                for p in self._piles_lst:
                    if self._use_kfolds:
                        file_name = os.path.join(self.output_files_path, f"fold_{kfold_idx}", f"p{p}.hdf5")
                    else:
                        file_name = os.path.join(self.output_files_path, f"p{p}.hdf5")

                    writers.append(ArraysPileWriter(file_name))

            physics_object_dtype = dtype[physics_object_name]

            piles_info[physics_object_name] = {}

            culens_name = f"{physics_object_name}_culens"

            for p, w in zip(self._piles_lst, writers):
                file_exists = self.append and os.path.isfile(w.file_path)
                if file_exists:
                    with h5py.File(w.file_path, "r") as f:
                        dataset_exists = physics_object_name in f
                else:
                    dataset_exists = False

                if dataset_exists:
                    with h5py.File(w.file_path, "r") as f:
                        existing_size = f[physics_object_name].shape[0]

                    pile_info: dict[str, int] = {
                        "current_idx": existing_size,
                        "current_shape": existing_size,
                    }

                    if self.varlen:
                        with h5py.File(w.file_path, "r") as f:
                            existing_culens_size = f[culens_name].shape[0]

                        pile_info["packed_current_idx"] = existing_size
                        pile_info["packed_current_shape"] = existing_size
                        pile_info["culens_current_idx"] = existing_culens_size
                        pile_info["culens_current_shape"] = existing_culens_size

                    piles_info[physics_object_name][p] = pile_info
                else:
                    # never "w" over a pile this run is appending to, that would drop what is in it
                    keep = has_writers or i != 0 or (self.append and os.path.isfile(w.file_path))
                    mode = "a" if keep else "w"

                    if self.varlen:
                        w.create_datasets(
                            dataset_names=[physics_object_name],
                            mode=mode,
                            shape=(0,),
                            # a packed row is one object, not one event, so the rows size themselves
                            chunks=(self._storage_chunk_rows(physics_object_dtype.itemsize),),
                            maxshape=(None,),
                            dtype=physics_object_dtype,
                            **self.pile_kwargs,
                        )
                        w.create_datasets(
                            dataset_names=[culens_name],
                            mode="a",
                            shape=(1,),
                            chunks=(self._storage_chunk_rows(np.dtype("int64").itemsize),),
                            maxshape=(None,),
                            dtype="int64",
                            **self.pile_kwargs,
                        )
                        # Write the leading zero of the cumulative index
                        w.add_array(np.zeros(1, dtype=np.int64), culens_name, idx=(0, 1))
                        piles_info[physics_object_name][p] = {
                            "current_idx": 0,
                            "current_shape": 0,
                            "packed_current_idx": 0,
                            "packed_current_shape": 0,
                            "culens_current_idx": 1,
                            "culens_current_shape": 1,
                        }
                    else:
                        max_length = self.max_lengths[physics_object_name]
                        w.create_datasets(
                            dataset_names=[physics_object_name],
                            mode=mode,
                            shape=(0, max_length),
                            chunks=(self._storage_chunk_rows(physics_object_dtype.itemsize * max_length), max_length),
                            maxshape=(None, max_length),
                            dtype=physics_object_dtype,
                            **self.pile_kwargs,
                        )
                        piles_info[physics_object_name][p] = {
                            "current_idx": 0,
                            "current_shape": 0,
                        }

                    self._writers_with_new_datasets.add(w.file_path)

            metadata[f"{physics_object_name}_columns"] = physics_object_column_names

            self.object_column_names_dct[physics_object_name] = physics_object_column_names

        if not has_writers:
            self.k_writers[kfold_idx] = writers

        return metadata

    def _get_flat_arrays(self, arrays: ak.Array, column_names: list[str]) -> list[np.ndarray]:
        save_arrays = []

        for column_name in column_names:
            if column_name not in arrays.fields:
                raise RuntimeError(f"Column {column_name} not found in arrays!")

            column = ak.to_numpy(arrays[column_name])

            target_dtype = None
            if self.enforce_dtypes is not None and column_name in self.enforce_dtypes:
                target_dtype = np.dtype(self.enforce_dtypes[column_name])

            column = sanitize_invalid(column, target_dtype)

            save_arrays.append(column)

        return save_arrays

    def _get_jagged_arrays(self, arrays: ak.Array, column_names: list[str]) -> list[np.ndarray]:
        save_arrays = []

        sort_field = self.sort_by_variable.get(self._current_dataset_name, None)
        sort_indices = None
        if sort_field is not None:
            if sort_field not in arrays.fields:
                raise RuntimeError(f"Sort field {sort_field} not found in arrays!")
            sort_indices = ak.argsort(arrays[sort_field], axis=-1, ascending=False, stable=True)

        for column_name in column_names:
            field_name = self._column_field_name(self._current_dataset_name, column_name)
            if field_name not in arrays.fields:
                raise RuntimeError(f"Column {field_name} not found in arrays!")

            column_matrix = arrays[field_name]

            if sort_indices is not None:
                column_matrix = column_matrix[sort_indices]

            elements_type = str(ak.type(column_matrix)).split("*")[-1].strip()
            column_matrix = ak.pad_none(column_matrix, self.max_lengths[self._current_dataset_name], clip=True)

            # a boolean column has no room for a sentinel, every pad value but zero would read as True
            if column_name == "valid" or elements_type == "bool":
                column_matrix = ak.fill_none(column_matrix, False)
            elif self.pad_values is not None:
                pad_value = self.pad_values[self._current_dataset_name]
                column_matrix = ak.fill_none(column_matrix, getattr(np, elements_type)(pad_value))

            column_matrix = ak.to_numpy(column_matrix)

            target_dtype = None
            if self.enforce_dtypes is not None and column_name in self.enforce_dtypes:
                target_dtype = np.dtype(self.enforce_dtypes[column_name])

            column_matrix = sanitize_invalid(column_matrix, target_dtype)

            save_arrays.append(column_matrix)

        return save_arrays

    def _get_jagged_arrays_varlen(
        self, arrays: ak.Array, column_names: list[str]
    ) -> tuple[list[np.ndarray], np.ndarray]:
        packed_arrays = []
        cu_seqlens: np.ndarray | None = None

        max_length = self.max_lengths.get(self._current_dataset_name, None)

        sort_field = self.sort_by_variable.get(self._current_dataset_name, None)
        sort_indices = None
        if sort_field is not None:
            if sort_field not in arrays.fields:
                raise RuntimeError(f"Sort field {sort_field} not found in arrays!")
            sort_indices = ak.argsort(arrays[sort_field], axis=-1, ascending=False, stable=True)

        for column_name in column_names:
            field_name = self._column_field_name(self._current_dataset_name, column_name)
            if field_name not in arrays.fields:
                raise RuntimeError(f"Column {field_name} not found in arrays!")

            column = arrays[field_name]

            if sort_indices is not None:
                column = column[sort_indices]

            if max_length is not None and self.enforce_varlen_max_length:
                column = column[:, :max_length]

            if cu_seqlens is None:
                offsets, packed = ak_pack(column)
                cu_seqlens = offsets.astype(np.int64)
            else:
                packed = ak.flatten(column).to_numpy()

            target_dtype = None
            if self.enforce_dtypes is not None and column_name in self.enforce_dtypes:
                target_dtype = np.dtype(self.enforce_dtypes[column_name])

            packed = sanitize_invalid(packed, target_dtype)

            packed_arrays.append(packed)

        if cu_seqlens is None:
            raise RuntimeError("No columns found for varlen packing!")

        return packed_arrays, cu_seqlens

    def _get_deque_pile_idx(self, kfold_idx: int) -> int:
        if self.pile_assignment != "deque":
            raise RuntimeError(f"Pile assignment method {self.pile_assignment} not recognized!")

        pile_deque = self._pile_deques.get(kfold_idx, None)
        if pile_deque is None:
            raise RuntimeError(f"Pile deque of fold {kfold_idx} is not initialized!")

        idx = pile_deque[0]
        pile_deque.rotate(-1)
        return idx

    @property
    def current_pile_info(self) -> dict[str, int]:
        """Write offsets of the pile, the dataset and the fold that `_write_object_arrays` is writing."""
        piles_info = self.k_object_piles_info_dct[self._current_kfold_idx]
        return piles_info[self._current_dataset_name][self.current_pile_idx]

    def set_current_idx(self, value: int) -> None:
        self.current_pile_info["current_idx"] = value
        return None

    def set_current_shape(self, value: int) -> None:
        self.current_pile_info["current_shape"] = value
        return None

    def set_current_pile_idx(self, value: int) -> None:
        self._current_pile_idx = self._piles_lst[value]
        return None

    @property
    def current_idx(self) -> int:
        return self.current_pile_info["current_idx"]

    @property
    def current_shape(self) -> int:
        return self.current_pile_info["current_shape"]

    @property
    def current_pile_idx(self) -> int:
        return self._current_pile_idx

    def _write_object_arrays(
        self,
        arrays: ak.Array,
        dataset_name: str,
        column_names: list[str],
        pile_idx_lst: list[int],
        custom_chunk_shape: int | None = None,
        is_flat: bool = True,
        kfold_idx: int = 0,
    ) -> None:
        self._current_dataset_name = dataset_name
        self._current_kfold_idx = kfold_idx

        if not self._k_created_datasets[kfold_idx]:
            self._writers_with_new_datasets: set[str] = set()

            if self.write_flat:
                flat_dtypes = self._get_flat_dtypes(arrays)
                events_metadata = self._create_events_datasets(flat_dtypes, kfold_idx)
            else:
                events_metadata = {}

            if self.write_jagged:
                jagged_dtypes = self._get_jagged_dtypes(arrays)
                jagged_metadata = self._create_jagged_datasets(jagged_dtypes, kfold_idx)
            else:
                jagged_metadata = {}

            for w in self.k_writers[kfold_idx]:
                if w.file_path in self._writers_with_new_datasets:
                    metadata = self._make_metadata(events_metadata, jagged_metadata)
                    w.add_metadata(metadata)

            self._k_created_datasets[kfold_idx] = True

        is_varlen = not is_flat and self.varlen

        if is_flat:
            save_arrays = self._get_flat_arrays(arrays, column_names)
        elif is_varlen:
            save_arrays, cu_seqlens = self._get_jagged_arrays_varlen(arrays, column_names)
        else:
            save_arrays = self._get_jagged_arrays(arrays, column_names)

        save_arrays_idx = np.arange(len(arrays))

        _chunk_shape = custom_chunk_shape if custom_chunk_shape is not None else self.chunk_shape
        array_chunks = (len(arrays) + _chunk_shape - 1) // _chunk_shape

        chunk_save_arrays_idx = np.array_split(save_arrays_idx, array_chunks)

        for i, chunk_array_idx in enumerate(chunk_save_arrays_idx):
            if len(chunk_array_idx) == 0:
                continue

            real_idx = pile_idx_lst[i]
            self.set_current_pile_idx(real_idx)

            writer = self.k_writers[kfold_idx][real_idx]
            pile_info = self.current_pile_info

            if is_varlen:
                packed_start = int(cu_seqlens[chunk_array_idx[0]])
                packed_end = int(cu_seqlens[chunk_array_idx[-1] + 1])
                n_packed = packed_end - packed_start

                # write culens (cumulative offsets rebased to pile packed position, skip leading entry)
                culens_name = f"{self._current_dataset_name}_culens"

                chunk_culens = cu_seqlens[chunk_array_idx[0] + 1 : chunk_array_idx[-1] + 2].astype(np.int64)
                pile_packed_offset = pile_info["packed_current_idx"] - packed_start
                chunk_culens = chunk_culens + pile_packed_offset

                cl_start = pile_info["culens_current_idx"]
                cl_stop = cl_start + len(chunk_culens)
                cl_resize = None
                if cl_stop > pile_info["culens_current_shape"]:
                    cl_resize = (cl_stop,)
                    pile_info["culens_current_shape"] = cl_stop

                pile_info["culens_current_idx"] = cl_stop
                writer.add_array(chunk_culens, culens_name, idx=(cl_start, cl_stop), resize=cl_resize)

                # write packed data
                pk_start = pile_info["packed_current_idx"]
                pk_stop = pk_start + n_packed
                pk_resize = None
                if pk_stop > pile_info["packed_current_shape"]:
                    pk_resize = (pk_stop,)
                    pile_info["packed_current_shape"] = pk_stop

                pile_info["packed_current_idx"] = pk_stop

                chunk_arrays_dct: dict[str, np.ndarray] = {}
                for column_name, save_array in zip(column_names, save_arrays):
                    chunk_arrays_dct[column_name] = save_array[packed_start:packed_end]

                writer.add_data(chunk_arrays_dct, self._current_dataset_name, idx=(pk_start, pk_stop), resize=pk_resize)
            else:
                n_chunk = len(chunk_array_idx)

                start_idx = self.current_idx
                stop_idx = start_idx + n_chunk

                self.set_current_idx(stop_idx)

                resize: tuple[int, ...] | None = None

                if self.current_idx > self.current_shape:
                    if is_flat:
                        resize = (stop_idx,)
                    else:
                        resize = (stop_idx, self.max_lengths[self._current_dataset_name])

                    self.set_current_shape(stop_idx)

                chunk_arrays_dct = {}
                for column_name, save_array in zip(column_names, save_arrays):
                    chunk_arrays_dct[column_name] = save_array[chunk_array_idx]

                writer.add_data(chunk_arrays_dct, self._current_dataset_name, idx=(start_idx, stop_idx), resize=resize)

    def _column_field_name(self, obj_name: str, column_name: str) -> str:
        """Map a struct column name to its ak field name on `arrays`.

        The "valid" column is stored per-object under a hidden field (`_valid_{obj_name}`) to avoid
        collisions when multiple jagged objects each need their own "valid" mask.
        """
        if column_name == "valid":
            return f"_valid_{obj_name}"
        return column_name

    def _set_valid_field(self, arrays: ak.Array, obj_name: str) -> ak.Array:
        """Compute and set the per-object `valid` jagged field on `arrays`.

        All slots that exist before padding are `True`. If `self.valid` is a dict, additionally AND
        with `arrays[type_field] in keep_values` for the first key that is a prefix of `obj_name`.
        """
        ref_col = self._valid_ref_column[obj_name]
        valid_jagged = ak.values_astype(ak.ones_like(arrays[ref_col]), np.bool_)

        if isinstance(self.valid, dict):
            spec: tuple[str, list[int]] | None = None
            for key, value in self.valid.items():
                if obj_name == key or obj_name.startswith(key):
                    spec = value
                    break

            if spec is not None:
                type_field, keep_values = spec
                if type_field not in arrays.fields:
                    raise RuntimeError(f"valid type field '{type_field}' not found in arrays for '{obj_name}'.")
                if not keep_values:
                    raise ValueError(f"valid keep_values for '{obj_name}' must be a non-empty list of ints.")

                type_values = arrays[type_field]
                type_mask = type_values == keep_values[0]
                for v in keep_values[1:]:
                    type_mask = type_mask | (type_values == v)

                valid_jagged = valid_jagged & type_mask

        arrays[f"_valid_{obj_name}"] = valid_jagged
        return arrays

    def _get_kfolds_values(self, arrays: ak.Array) -> np.ndarray:
        """The fold field of every event, checked to give each event exactly one fold."""
        if self.kfolds_field not in arrays.fields:
            raise RuntimeError(f"kfolds_field '{self.kfolds_field}' not found in arrays.")

        kfolds_field_array = arrays[self.kfolds_field]

        if kfolds_field_array.ndim != 1:
            raise RuntimeError(f"kfolds_field '{self.kfolds_field}' must be flat, one value for each event.")

        kfolds_values = ak.to_numpy(kfolds_field_array)

        if np.ma.isMaskedArray(kfolds_values):
            raise RuntimeError(f"kfolds_field '{self.kfolds_field}' holds missing values, no fold takes them.")

        if not np.issubdtype(kfolds_values.dtype, np.integer):
            raise RuntimeError(
                f"kfolds_field '{self.kfolds_field}' has dtype {kfolds_values.dtype}, it must be an integer."
            )

        return kfolds_values

    def run(self, arrays: ak.Array | None) -> dict[str, ak.Array | None]:
        if arrays is None or len(arrays) == 0:
            return {"arrays": arrays}

        worker_id = self.reports["worker_id"]  # type: ignore[index]
        self._setup_piles_lst(worker_id)

        custom_chunk_shape: int | None = None

        if self.custom_chunk_shape_dct is not None:
            for c in self.custom_chunk_shape_dct.keys():
                if c in self.reports["file"]:  # type: ignore[index]
                    custom_chunk_shape = self.custom_chunk_shape_dct[c]
                    break

        _chunk_shape = custom_chunk_shape if custom_chunk_shape is not None else self.chunk_shape

        if self.valid:
            for physics_object_name in self._valid_ref_column:
                arrays = self._set_valid_field(arrays, physics_object_name)

        kfold_arrays_lst: list[tuple[int, ak.Array]] = []

        if self._use_kfolds:
            kfolds_values = self._get_kfolds_values(arrays)

            for kfold_idx in range(self.kfolds_modulo):
                kfold_mask = kfolds_values % self.kfolds_modulo == kfold_idx
                kfold_arrays_lst.append((kfold_idx, arrays[kfold_mask]))
        else:
            kfold_arrays_lst.append((0, arrays))

        for kfold_idx, kfold_arrays in kfold_arrays_lst:
            if len(kfold_arrays) == 0:
                continue

            # one assignment per fold, of the length that fold needs, shared by all of its objects
            n_add_iters = (len(kfold_arrays) + _chunk_shape - 1) // _chunk_shape

            if self.pile_assignment == "random":
                pile_idx_lst = np.random.randint(0, len(self._piles_lst), size=n_add_iters).tolist()
            else:
                pile_idx_lst = [self._get_deque_pile_idx(kfold_idx) for _ in range(n_add_iters)]

            for physics_object_name, physics_object_column_names in self.object_column_names_dct.items():
                self._write_object_arrays(
                    kfold_arrays,
                    dataset_name=physics_object_name,
                    column_names=physics_object_column_names,
                    pile_idx_lst=pile_idx_lst,
                    custom_chunk_shape=custom_chunk_shape,
                    is_flat=(physics_object_name == "events"),
                    kfold_idx=kfold_idx,
                )

        for writers in self.k_writers.values():
            for writer in writers:
                writer._flush_write_handle()

        return {"arrays": arrays}

    def close(self) -> None:
        for writers in self.k_writers.values():
            for writer in writers:
                writer._close_write_handle()
