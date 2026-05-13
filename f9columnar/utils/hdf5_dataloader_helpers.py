import glob
import json
import logging
import os
from typing import Any

import h5py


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
        hdf5_file = hdf5_files  # type: ignore[assignment]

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
