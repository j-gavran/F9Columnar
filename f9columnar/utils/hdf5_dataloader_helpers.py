from __future__ import annotations

import glob
import json
import logging
import os
from typing import Any

import h5py
import numpy as np
import torch

from f9columnar.utils.data_containers import ColumnSelection, DatasetColumn


def _find_first_hdf5(pattern: str) -> str | None:
    matches = glob.glob(pattern)

    if len(matches) == 0:
        return None
    else:
        return matches[0]


def resolve_hdf5_path(hdf5_files: str | list[str], environ_resolve_variable: str = "ANALYSIS_ML_DATA_DIR") -> str:
    """Resolves path to an HDF5 file, supporting wildcards and fallback search in the ANALYSIS_ML_DATA_DIR."""

    if type(hdf5_files) is list:
        hdf5_file = hdf5_files[0]
    else:
        hdf5_file = hdf5_files  # type: ignore

    data_dir = os.environ.get(environ_resolve_variable, None)

    # handle wildcard path
    if hdf5_file.endswith("*"):
        wildcard_hdf5_file = _find_first_hdf5(f"{hdf5_file}.hdf5")

        if wildcard_hdf5_file:
            return wildcard_hdf5_file
        else:
            if data_dir is None:
                raise RuntimeError(f"No {environ_resolve_variable} set and no HDF5 file found matching {hdf5_file}!")

            fallback_hdf5_file = _find_first_hdf5(os.path.join(data_dir, "*.hdf5"))

            if fallback_hdf5_file:
                logging.warning(f"Using fallback HDF5 file: {fallback_hdf5_file}")
                return fallback_hdf5_file
            else:
                raise RuntimeError(f"No HDF5 files found matching {hdf5_file} or {data_dir}/*.hdf5!")

    # handle absolute path
    if not os.path.exists(hdf5_file):
        if data_dir is None:
            raise RuntimeError(f"HDF5 file not found at '{hdf5_file}' and no {environ_resolve_variable} set!")

        fallback_hdf5_file = os.path.join(data_dir, os.path.basename(hdf5_file))

        if not os.path.exists(fallback_hdf5_file):
            raise RuntimeError(f"HDF5 file not found at '{hdf5_file}' or '{fallback_hdf5_file}'!")

        logging.warning(f"Using fallback HDF5 file: {fallback_hdf5_file}")
        return fallback_hdf5_file

    return hdf5_file


def get_hdf5_metadata(hdf5_file_path: str | list[str], resolve_path: bool = False) -> dict[str, Any]:
    if resolve_path:
        hdf5_file_path = resolve_hdf5_path(hdf5_file_path)

    with h5py.File(hdf5_file_path, "r") as f:
        try:
            metadata = json.loads(f["metadata"][()])
        except KeyError:
            return {}

    return metadata


def get_hdf5_columns(hdf5_file: str, resolve_path: bool = False) -> dict[str, list[str]]:
    if resolve_path:
        hdf5_file = resolve_hdf5_path(hdf5_file)

    columns_dct = {}

    with h5py.File(hdf5_file, "r") as f:
        for dataset_name in f.keys():
            if dataset_name == "metadata":
                continue

            dataset = f[dataset_name]
            if dataset.dtype.names is None:
                continue

            columns_dct[dataset_name] = list(dataset.dtype.names)

    return columns_dct


def get_hdf5_dtypes(hdf5_file: str, resolve_path: bool = False) -> dict[str, dict[str, str]]:
    if resolve_path:
        hdf5_file = resolve_hdf5_path(hdf5_file)

    dtypes_dct = {}

    with h5py.File(hdf5_file, "r") as f:
        for dataset_name in f.keys():
            if dataset_name == "metadata":
                continue

            dataset = f[dataset_name]
            if dataset.dtype.names is None:
                continue

            dtypes_dct[dataset_name] = {col: str(dataset[col].dtype) for col in dataset.dtype.names}

    return dtypes_dct


def get_hdf5_shapes(hdf5_file: str, resolve_path: bool = False) -> dict[str, tuple[int, ...]]:
    if resolve_path:
        hdf5_file = resolve_hdf5_path(hdf5_file)

    shapes_dct = {}

    with h5py.File(hdf5_file, "r") as f:
        for dataset_name in f.keys():
            if dataset_name == "metadata":
                continue

            dataset = f[dataset_name]
            if dataset.dtype.names is None:
                continue

            dataset_shape = dataset.shape
            feature_shape = len(dataset.dtype.names)

            shapes_dct[dataset_name] = (*dataset_shape, feature_shape)

    return shapes_dct


def column_selection_from_dict(columns_dct: dict) -> ColumnSelection:
    selection = ColumnSelection(
        labels=columns_dct.get("labels", None),
        used_labels=columns_dct.get("used_labels", None),
        class_weights=columns_dct.get("class_weights", None),
        mc_class_weights=columns_dct.get("mc_class_weights", None),
    )

    skip_keys = {"labels", "used_labels", "class_weights", "mc_class_weights"}

    for key in columns_dct.keys():
        if key in skip_keys:
            continue

        dataset_columns = columns_dct[key]

        selection[key] = DatasetColumn(
            key,
            dataset_columns["all_columns"],
            dataset_columns["used_columns"],
            dataset_columns["extra_columns"],
            dataset_columns["numer_columns"],
            dataset_columns["categ_columns"],
            np.array(dataset_columns["numer_columns_idx"]),
            np.array(dataset_columns["categ_columns_idx"]),
            tuple(dataset_columns["shape"]),
            dataset_columns.get("pad_value", None),
            dataset_columns.get("max_length", None),
            dataset_columns.get("is_varlen", False),
        )

    return selection


def get_column_selection(hdf5_files: str | list[str], column_names: list[str]) -> ColumnSelection:
    """Get column (feature) selection from HDF5 files.

    Parameters
    ----------
    hdf5_files : str | list[str]
        Provided HDF5 file(s) to select columns from. Can be a single file or a list of files.
        If a list is provided, the first file will be used. If a wildcard is used, the first matching file will be used.
        If no file is found, the function will try to resolve the path using the ANALYSIS_ML_DATA_DIR environment variable.
        If no file is found, an error will be raised.
    column_names : list[str]
        List of column names to select from the HDF5 file(s).
    scale_columns_dct : dict[str, float] | None, optional
        Dictionary of column names and their scaling factors. If None, all columns will be scaled by 1.0.
        Defaults to None. Example: {'column1': 0.5, 'column2': 2.0}.

    Returns
    -------
    ColumnSelection
        A ColumnSelection object containing the selected columns for each dataset in the HDF5 file(s).
    """
    resolved_hdf5_file_path = resolve_hdf5_path(hdf5_files)

    all_columns_dct = get_hdf5_columns(resolved_hdf5_file_path)

    used_columns_dct: dict[str, list[str]] = {}

    column_names = sorted(list(set(column_names)))

    for dataset_name, columns in all_columns_dct.items():
        for used_column in column_names:
            if used_column in columns:
                if dataset_name not in used_columns_dct:
                    used_columns_dct[dataset_name] = []

                used_columns_dct[dataset_name].append(used_column)

    dtypes_dct = get_hdf5_dtypes(resolved_hdf5_file_path)

    numer_column_names: dict[str, list[str]] = {}
    categ_column_names: dict[str, list[str]] = {}

    numer_columns_idx_dct: dict[str, np.ndarray] = {}
    categ_columns_idx_dct: dict[str, np.ndarray] = {}

    extra_columns: dict[str, list[str]] = {}

    for dataset_name, type_columns_dct in dtypes_dct.items():
        if dataset_name not in used_columns_dct:
            continue

        num_column_lst: list[str] = []
        categ_column_lst: list[str] = []
        extra_lst: list[str] = []

        num_columns_idx, categ_columns_idx, c = [], [], 0
        for i, column_name in enumerate(used_columns_dct[dataset_name]):
            if column_name.endswith("_type"):
                extra_lst.append(column_name)
                continue

            if column_name == "weights":
                extra_lst.append(column_name)
                continue

            if column_name == "valid":
                extra_lst.append(column_name)
                continue

            if column_name not in type_columns_dct:
                raise ValueError(f"Column {column_name} not found in dataset {dataset_name}!")

            column_type = type_columns_dct[column_name]

            if "float" in column_type:
                num_column_lst.append(column_name)
                num_columns_idx.append(i)
            elif "int" in column_type:
                categ_column_lst.append(column_name)
                categ_columns_idx.append(i)
                c += 1
            else:
                raise ValueError(f"Unsupported column type {column_type} for column {column_name}!")

        numer_column_names[dataset_name] = num_column_lst
        categ_column_names[dataset_name] = categ_column_lst
        extra_columns[dataset_name] = extra_lst

        numer_columns_idx_dct[dataset_name] = np.array(num_columns_idx)
        categ_columns_idx_dct[dataset_name] = np.array(categ_columns_idx)

    shapes_dct = get_hdf5_shapes(resolved_hdf5_file_path)

    metadata = get_hdf5_metadata(resolved_hdf5_file_path)

    pad_values = metadata.get("pad_values", None)
    max_lengths = metadata.get("max_lengths", None)
    labels = metadata.get("labels", None)
    is_varlen = metadata.get("varlen", False)

    selection = ColumnSelection(labels=labels)

    for dataset_name in used_columns_dct.keys():
        if pad_values is not None and dataset_name in pad_values:
            pad_value = float(pad_values[dataset_name])
        else:
            pad_value = None

        if max_lengths is not None and dataset_name in max_lengths:
            max_length = int(max_lengths[dataset_name])
        else:
            max_length = None

        selection[dataset_name] = DatasetColumn(
            dataset_name,
            all_columns_dct[dataset_name],
            used_columns_dct[dataset_name],
            extra_columns[dataset_name],
            numer_column_names[dataset_name],
            categ_column_names[dataset_name],
            numer_columns_idx_dct[dataset_name],
            categ_columns_idx_dct[dataset_name],
            shapes_dct[dataset_name],
            pad_value,
            max_length,
            is_varlen,
        )

    return selection


def get_hdf5_writer_branches(
    config_dct: dict[str, Any],
) -> tuple[dict[str, list[str]], dict[str, dict[str, list[str]]], dict[str, int], dict[str, float]]:
    """Get the branches for HDF5 writer from the contents configuration.

    Parameters
    ----------
    config_dct : dict[str, Any]
        Configuration dictionary containing "flat" and "jagged" keys with their respective configurations.

    Note
    ----
    - "flat" key should contain a dictionary with "output", and optionally "extra_input", and "extra_output" keys.
    - "jagged" key should contain a dictionary where each key is a physics object name and the value is a dictionary
    with "output", and optionally "extra_input", and "extra_output" keys, along with "max_length" and "pad_value".

    Returns
    -------
    tuple[dict[str, list[str]], dict[str, dict[str, list[str]]], dict[str, int], dict[str, float]]
        A tuple containing:
        - flat_branches: A dictionary with flat branches.
        - jagged_branches: A dictionary with jagged branches.
        - max_lengths: A dictionary with maximum lengths for jagged branches.
        - pad_values: A dictionary with padding values for jagged branches.
    """
    flat_config = config_dct.get("flat", None)
    jagged_config = config_dct.get("jagged", None)

    flat_branches: dict[str, list[str]] = {}
    jagged_branches: dict[str, dict[str, list[str]]] = {}

    if flat_config is not None:
        flat_branches["output"] = list(flat_config["output"])
        flat_branches["extra_input"] = list(flat_config.get("extra_input", []))
        flat_branches["extra_output"] = list(flat_config.get("extra_output", []))

    max_lengths: dict[str, int] = {}
    pad_values: dict[str, float] = {}

    if jagged_config is not None:
        jagged_keys = jagged_config.keys()

        for key in jagged_keys:
            jagged_branches[key] = {}
            jagged_branches[key]["output"] = list(jagged_config[key]["output"])
            jagged_branches[key]["extra_input"] = list(jagged_config[key].get("extra_input", []))
            jagged_branches[key]["extra_output"] = list(jagged_config[key].get("extra_output", []))

            max_lengths[key] = jagged_config[key]["max_length"]
            pad_values[key] = jagged_config[key]["pad_value"]

    return flat_branches, jagged_branches, max_lengths, pad_values


def remap_labels_lookup(y: np.ndarray, max_label: int, remap_labels: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Remap HDF5 class labels to consecutive classifier indices and drop events from unused classes.

    When training on a subset of physics processes, the HDF5 dataset may contain more classes than the classifier needs.
    This function converts the original label integers to new consecutive indices (e.g. `{3: 0, 7: 1}`) and removes
    events whose class is not part of the training subset.

    Parameters
    ----------
    y : np.ndarray
        Per-event class labels as stored in the HDF5 file.
    max_label : int
        Largest label value that can appear in `y` (sets the lookup table size).
    remap_labels : dict[int, int]
        `{original_label: new_label}` produced by `get_classifier_labels`.
        Only classes present in this dict are kept.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        - Remapped labels with events from unused classes removed.
        - Boolean mask over the original `y` (True = kept, False = dropped).
          Used downstream to filter the corresponding features and weights.
    """
    lookup = np.full(max_label + 1, -1)

    for old_label, new_label in remap_labels.items():
        lookup[old_label] = new_label

    y = lookup[y]

    mask_unmapped = y != -1

    return y[mask_unmapped], mask_unmapped


def compute_varlen_reorder_perm(culens: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Precompute the permutation that reorders varlen rows from object-grouped to batch-grouped order.

    Reorders from: [all_obj0_rows | all_obj1_rows | ...]  (grouped by object)
    to:            [batch0_obj0 batch0_obj1 ... | batch1_obj0 batch1_obj1 ... | ...]  (grouped by batch element)

    Parameters
    ----------
    culens : list[np.ndarray]
        List of cumulative length arrays, one per tensor object. Each has shape (B+1,).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        - Permutation indices of shape (total_tokens,) mapping source to destination positions.
        - Combined cumulative lengths of shape (B+1,).

    """
    B = culens[0].shape[0] - 1

    sizes = np.array([c[-1] for c in culens])
    total = sizes.sum()
    src_offsets = np.cumsum(sizes) - sizes

    lengths = np.stack([c[1:] - c[:-1] for c in culens])  # (T, B)
    prefix = np.cumsum(lengths, axis=0) - lengths  # (T, B)
    culen_starts = np.stack([c[:-1] for c in culens])  # (T, B)

    new_culens = sum(culens)

    perm = np.empty(total, dtype=np.int64)
    for t in range(len(culens)):
        n = sizes[t]
        row_idx = np.arange(n)
        bid = np.repeat(np.arange(B), lengths[t])

        src = src_offsets[t] + row_idx
        dst = new_culens[bid] + prefix[t][bid] + row_idx - culen_starts[t][bid]  # type: ignore[index]

        perm[dst] = src

    return perm, new_culens.astype(np.int32)  # type: ignore[union-attr]


def torch_compute_varlen_reorder_perm(culens: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch version of :func:`compute_varlen_reorder_perm`.

    Parameters
    ----------
    culens : list[torch.Tensor]
        List of cumulative length tensors, one per tensor object. Each has shape (B+1,).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        - Permutation indices of shape (total_tokens,).
        - Combined cumulative lengths of shape (B+1,), dtype int32.

    """
    B = culens[0].shape[0] - 1

    sizes = torch.tensor([c[-1] for c in culens])
    total = int(sizes.sum().item())
    src_offsets = torch.cumsum(sizes, dim=0) - sizes

    lengths = torch.stack([c[1:] - c[:-1] for c in culens])  # (T, B)
    prefix = torch.cumsum(lengths, dim=0) - lengths  # (T, B)
    culen_starts = torch.stack([c[:-1] for c in culens])  # (T, B)

    new_culens = sum(culens)

    perm = torch.empty(total, dtype=torch.int64)
    for t in range(len(culens)):
        n = sizes[t].item()
        row_idx = torch.arange(n)
        bid = torch.repeat_interleave(torch.arange(B), lengths[t])

        src = src_offsets[t] + row_idx
        dst = new_culens[bid] + prefix[t][bid] + row_idx - culen_starts[t][bid]  # type: ignore[index]

        perm[dst] = src

    return perm, new_culens.to(torch.int32)  # type: ignore[union-attr]
