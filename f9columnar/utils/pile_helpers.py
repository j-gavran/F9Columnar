import glob
import json
import logging
import os
from typing import Any

import h5py


def _find_first_pile(pattern: str) -> str | None:
    matches = glob.glob(pattern)

    if len(matches) == 0:
        return None
    else:
        return matches[0]


def resolve_pile_path(pile_files: str | list[str], environ_resolve_variable: str = "ANALYSIS_ML_DATA_DIR") -> str:
    """Resolves path to a pile, supporting wildcards and fallback search in the ANALYSIS_ML_DATA_DIR."""

    if type(pile_files) is list:
        pile_file = pile_files[0]
    else:
        pile_file = pile_files  # type: ignore[assignment]

    data_dir = os.environ.get(environ_resolve_variable, None)

    # handle wildcard path
    if pile_file.endswith("*"):
        wildcard_pile_file = _find_first_pile(f"{pile_file}.hdf5")

        if wildcard_pile_file:
            return wildcard_pile_file
        else:
            if data_dir is None:
                raise RuntimeError(f"No {environ_resolve_variable} set and no pile found matching {pile_file}!")

            fallback_pile_file = _find_first_pile(os.path.join(data_dir, "*.hdf5"))

            if fallback_pile_file:
                logging.warning(f"Using fallback pile: {fallback_pile_file}")
                return fallback_pile_file
            else:
                raise RuntimeError(f"No piles found matching {pile_file} or {data_dir}/*.hdf5!")

    # handle absolute path
    if not os.path.exists(pile_file):
        if data_dir is None:
            raise RuntimeError(f"Pile not found at '{pile_file}' and no {environ_resolve_variable} set!")

        fallback_pile_file = os.path.join(data_dir, os.path.basename(pile_file))

        if not os.path.exists(fallback_pile_file):
            raise RuntimeError(f"Pile not found at '{pile_file}' or '{fallback_pile_file}'!")

        logging.warning(f"Using fallback pile: {fallback_pile_file}")
        return fallback_pile_file

    return pile_file


def get_pile_metadata(pile_file_path: str | list[str], resolve_path: bool = False) -> dict[str, Any]:
    if resolve_path:
        pile_file_path = resolve_pile_path(pile_file_path)

    with h5py.File(pile_file_path, "r") as f:
        try:
            metadata = json.loads(f["metadata"][()])
        except KeyError:
            return {}

    return metadata


def get_pile_columns(pile_file: str, resolve_path: bool = False) -> dict[str, list[str]]:
    if resolve_path:
        pile_file = resolve_pile_path(pile_file)

    columns_dct = {}

    with h5py.File(pile_file, "r") as f:
        for dataset_name in f.keys():
            if dataset_name == "metadata":
                continue

            dataset = f[dataset_name]
            if dataset.dtype.names is None:
                continue

            columns_dct[dataset_name] = list(dataset.dtype.names)

    return columns_dct


def get_pile_dtypes(pile_file: str, resolve_path: bool = False) -> dict[str, dict[str, str]]:
    if resolve_path:
        pile_file = resolve_pile_path(pile_file)

    dtypes_dct = {}

    with h5py.File(pile_file, "r") as f:
        for dataset_name in f.keys():
            if dataset_name == "metadata":
                continue

            dataset = f[dataset_name]
            if dataset.dtype.names is None:
                continue

            dtypes_dct[dataset_name] = {col: str(dataset[col].dtype) for col in dataset.dtype.names}

    return dtypes_dct


def get_pile_shapes(pile_file: str, resolve_path: bool = False) -> dict[str, tuple[int, ...]]:
    if resolve_path:
        pile_file = resolve_pile_path(pile_file)

    shapes_dct = {}

    with h5py.File(pile_file, "r") as f:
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


def get_pile_writer_branches(
    config_dct: dict[str, Any],
) -> tuple[dict[str, list[str]], dict[str, dict[str, list[str]]], dict[str, int], dict[str, float]]:
    """Get the branches for the pile writer from the contents configuration.

    Parameters
    ----------
    config_dct : dict[str, Any]
        Configuration dictionary containing "flat" and "jagged" keys with their respective configurations.

    Note
    ----
    - "flat" key should contain a dictionary with "output", and optionally "extra_input", and "extra_output" keys.
    - "jagged" key should contain a dictionary where each key is a physics object name and the value is a dictionary
    with "output", and optionally "extra_input", and "extra_output" keys, along with "max_length" and "pad_value"
    (required for padded output, optional for varlen).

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

            max_length = jagged_config[key].get("max_length", None)
            if max_length is not None:
                max_lengths[key] = int(max_length)

            pad_value = jagged_config[key].get("pad_value", None)
            if pad_value is not None:
                pad_values[key] = float(pad_value)

    return flat_branches, jagged_branches, max_lengths, pad_values
