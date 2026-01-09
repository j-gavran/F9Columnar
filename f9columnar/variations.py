from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable

import awkward as ak

from f9columnar.arrays import GroupArrays
from f9columnar.processors import Processor
from f9columnar.utils.helpers import load_json
from f9columnar.utils.variations_json import get_variations_json

VALID_VARIATIONS = {"EG", "MUON", "TAUS", "JET", "MET", "FT_EFF", "EL_EFF", "theory"}


@dataclass
class Nominal:
    nominal: str
    systs: set[str]
    is_theory: bool = False


@dataclass
class Variation:
    variation_name: str
    effects: set[str]
    is_theory: bool = False

    def __add__(self, other: Variation) -> Variation:
        if self.variation_name != other.variation_name:
            raise ValueError("Cannot add variations with different names!")

        combined_effects = self.effects | other.effects
        self.effects = combined_effects

        return self


class VariationMap:
    def __init__(
        self, sys_map_path: str = "", filter_out: list[str] | None = None, loaded_json_map: dict[str, Any] | None = None
    ) -> None:
        """Variation map for systematic variations.

        JSON file should have the following structure:
        "variations": {
            "physics_object_1": {
                "nominal_branch_1": ["syst_1", "syst_2", ...],
                "nominal_branch_2": ["syst_1", "syst_2", ...],
                ...
            },
            "physics_object_2": {
                "nominal_branch_1": ["syst_1", "syst_2", ...],
                ...
            },
            ...
        }

        Parameters
        ----------
        sys_map_path : str
            Path to systematic variation map JSON file.
        filter_out : list[str] | None
            List of substrings to filter out systematic variations. If any of these substrings are found in a variation
            name, that variation will be excluded from the map.
        loaded_json_map : dict[str, Any] | None
            Pre-loaded JSON map dictionary. If provided, sys_map_path will be ignored.

        """
        if filter_out is None:
            self.filtered = []
        else:
            for f in filter_out:
                if f not in VALID_VARIATIONS:
                    raise ValueError(f"Invalid filter_out variation type '{f}', must be one of {VALID_VARIATIONS}!")

            self.filtered = filter_out

        if loaded_json_map is not None:
            json_dct = loaded_json_map
        else:
            json_dct = load_json(sys_map_path)

        sys_map: dict[str, dict[str, list[str]]] = json_dct["variations"]
        sys_theory_lst: list[str] = json_dct["no_variations"].get("weight", [])

        sys_map["weight"].pop("weight_mc", None)

        for theory_sys in copy.deepcopy(sys_theory_lst):
            if not theory_sys.startswith("weight_mc_"):
                sys_theory_lst.remove(theory_sys)

        self._build_nominal_map(sys_map, sys_theory_lst)

        self._build_variation_map(sys_map, sys_theory_lst)

    def _filter_systs(self, systs: list[str]) -> list[str]:
        filtered_systs = []
        for syst in systs:
            valid = True
            for f in self.filtered:
                if f in syst:
                    valid = False
                    break
            if valid:
                filtered_systs.append(syst)

        return filtered_systs

    def _build_nominal_map(self, sys_map: dict[str, dict[str, list[str]]], sys_theory_lst: list[str]) -> None:
        self.nominals: dict[str, Nominal] = {}

        if "theory" not in self.filtered:
            self.nominals["weight_mc"] = Nominal("weight_mc", systs=set(sys_theory_lst), is_theory=True)
        else:
            self.nominals["weight_mc"] = Nominal("weight_mc", systs=set(), is_theory=True)

        for var_dct in sys_map.values():
            for nominal, systs in var_dct.items():
                systs = self._filter_systs(systs)
                nom = Nominal(nominal, systs=set(systs))
                self.nominals[nominal] = nom

    def _build_variation_map(self, sys_map: dict[str, dict[str, list[str]]], sys_theory_lst: list[str]) -> None:
        inverted_sys_map = self._invert_sys_map(sys_map)

        self.variations: dict[str, Variation] = {}

        if "theory" not in self.filtered:
            for theory_sys in sys_theory_lst:
                self.variations[theory_sys] = Variation(theory_sys, effects={"weight_mc"}, is_theory=True)

        for var_dct in inverted_sys_map.values():
            for variation, nominals in var_dct.items():
                sys_var = Variation(variation, set(nominals))
                if variation not in self.variations:
                    self.variations[variation] = sys_var
                else:
                    self.variations[variation] += sys_var

    def _invert_sys_map(self, sys_map: dict[str, dict[str, list[str]]]) -> dict[str, dict[str, list[str]]]:
        inverted_map: dict[str, dict[str, list[str]]] = {}

        for key, var_dct in sys_map.items():
            inverted_map[key] = {}
            for nominal, systs in var_dct.items():
                systs = self._filter_systs(systs)
                for syst in systs:
                    if syst not in inverted_map[key]:
                        inverted_map[key][syst] = []

                    if nominal not in inverted_map[key][syst]:
                        inverted_map[key][syst].append(nominal)

        return inverted_map

    def from_nominal(self, nominal: str) -> Nominal:
        if nominal.endswith("_NOSYS"):
            nominal = nominal.split("_NOSYS")[0]

        if nominal not in self.nominals:
            raise KeyError(f"Nominal branch {nominal} not found in variation map!")

        return self.nominals[nominal]

    def from_variation(self, variation: str) -> Variation:
        if variation not in self.variations:
            raise KeyError(f"Variation {variation} not found in VariationMap!")

        return self.variations[variation]

    def __str__(self) -> str:
        return f"VariationMap(N_nominal={len(self.nominals)}, N_variation={len(self.variations)})"

    def __repr__(self) -> str:
        return self.__str__()


class VariedArrays:
    def __init__(self) -> None:
        self.arrays: dict[str, dict[str, GroupArrays]] = {}
        self.variations_set: set[str] = set()

    def add_arrays(self, variation: str, arrays: GroupArrays, variation_type: str = "nominal") -> None:
        if variation_type not in ["nominal", "1up", "1down"]:
            raise ValueError(f"Invalid variation_type '{variation_type}.")

        if variation_type not in self.arrays:
            self.arrays[variation_type] = {}

        self.arrays[variation_type][variation] = arrays

        self.variations_set.add(variation)

    def get_variation(self, variation: str, variation_type: str = "nominal") -> GroupArrays:
        if variation not in self.arrays:
            raise KeyError(f"Variation '{variation}' not found in VariedArrays.")

        if variation_type not in ["nominal", "1up", "1down"]:
            raise ValueError(f"Invalid variation_type '{variation_type}.")

        return self.arrays[variation_type][variation]

    def __contains__(self, variation: str) -> bool:
        return variation in self.variations_set

    def __len__(self) -> int:
        key_1 = list(self.arrays.keys())[0]
        key_2 = list(self.arrays[key_1].keys())[0]

        group = self.arrays[key_1][key_2].groups[0]

        return len(self.arrays[key_1][key_2][group])


def _find_variation_in_branch(branch: str) -> str | None:
    match = re.search(r"([A-Z0-9_]+)__", branch)

    if match:
        result = match.group(1)[1:]

        variation_type = result.split("_")[0]
        if variation_type not in VALID_VARIATIONS:
            result = None
    else:
        result = None

    return result


def _build_varied_arrays(arrays: GroupArrays, nominal_only: bool = False) -> VariedArrays:
    """Helper function to build VariedArrays from GroupArrays.

    Parameters
    ----------
    arrays : GroupArrays
        Input GroupArrays containing all branches.
    nominal_only : bool, optional
        If True, only the nominal variation is included. Default is False.

    Returns
    -------
    VariedArrays
        A VariedArrays object containing the nominal and varied arrays.

    """

    varied_arrays = VariedArrays()

    varied_arrays.add_arrays("nominal", arrays.deepcopy(), variation_type="nominal")

    if nominal_only:
        return varied_arrays

    all_variations: set[str] = set()

    for branch in arrays.fields:
        variation = _find_variation_in_branch(branch)
        if variation is not None:
            all_variations.add(variation)

    for variation in all_variations:
        for variation_type in ["1up", "1down"]:
            varied_arrays.add_arrays(variation, arrays.deepcopy(), variation_type=variation_type)

    return varied_arrays


def vary(return_key: str = "arrays") -> Callable:
    """Decorator that unwraps VariedArrays, applies the function to each variation, and repackages the results.

    This decorator enables systematic variation processing by automatically handling the iteration over
    different systematic variations and their corresponding branches. It takes either VariedArrays or
    GroupArrays as input, processes each variation through the decorated function, and returns the
    results packaged back into a VariedArrays object.

    Parameters
    ----------
    return_key : str, optional
        The dictionary key for the return value in the decorated function's output dictionary. Default is "arrays".

    Returns
    -------
    Callable
        A decorator function that wraps the target processor method.

    Notes
    -----
    - If the input is GroupArrays, it first builds a VariedArrays structure using the processor's
      variation map and nominal_only setting.
    - If the input is already VariedArrays, it processes it directly.
    - For each non-nominal variation, the decorator:
        * Sets the processor's current variation context
        * Applies branch variations according to the variation map
        * Executes the decorated function
        * Stores the result in the output VariedArrays
    - The nominal variation is preserved without modification.

    Raises
    ------
    TypeError
        If the input arrays are neither GroupArrays nor VariedArrays.
    RuntimeError
        If the processor's variation_map is not initialized.

    Examples
    --------
    >>> @vary("arrays")
    ... def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
    ...     # Process arrays
    ...     return {"arrays": processed_arrays}

    See Also
    --------
    VariedArrays : Container for storing arrays across multiple variations
    GroupArrays : Container for storing arrays grouped by particle type
    VariationMap : Maps nominal branches to their systematic variations

    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(obj: Processor, arrays: VariedArrays | GroupArrays) -> dict[str, VariedArrays]:
            variation_map = obj.variation_map

            if variation_map is None or obj.disable_variations:
                return func(obj, arrays)
            elif isinstance(arrays, GroupArrays):
                varied_arrays = _build_varied_arrays(arrays, nominal_only=obj.nominal_only)
            elif isinstance(arrays, VariedArrays):
                varied_arrays = arrays
            else:
                raise TypeError("Wrong type passed to vary decorator!")

            # loop over all variations
            for variation_type, varied_group_arrays in varied_arrays.arrays.items():
                for variation, group_arrays in varied_group_arrays.items():
                    if variation_type == "nominal":
                        obj.current_variation = "nominal"

                        result = func(obj, group_arrays)
                        varied_arrays.add_arrays(variation, result[return_key], variation_type="nominal")

                        continue

                    current_variation = f"{variation}__{variation_type}"
                    obj.current_variation = current_variation

                    for branch in obj.varied_branches:
                        branch_variations = variation_map.from_nominal(branch).systs

                        if variation in branch_variations:
                            obj.vary_branch(branch, current_variation)

                    # apply the original function to each GroupArrays
                    result = func(obj, group_arrays)

                    varied_arrays.add_arrays(variation, result[return_key], variation_type=variation_type)

            return {return_key: varied_arrays}

        return wrapper

    return decorator


class VariationsProcessor(Processor):
    def __init__(self, nominal_only: bool = True, filter_out: list[str] | None = None, key="physics") -> None:
        """Processor for initializing and managing systematic variations in the analysis workflow.

        This processor sets up the variation map that defines how nominal branches map to their
        systematic variations. It extracts variation information from the input file's metadata
        and creates a VariationMap object that can be used by downstream processors to handle
        systematic uncertainties.

        Parameters
        ----------
        nominal_only : bool, optional
            If True, only process nominal (central value) data without variations. If False, load and process
            all systematic variations. Default is True.
        filter_out : list[str] or None, optional
            List of variation types to exclude from processing. Useful for filtering out
            specific systematic uncertainty categories. Default is None (no filtering).
        key : str, optional
            The key used to access variation metadata in the input file. Default is "physics".

        Attributes
        ----------
        _variation_map : VariationMap or None
            The variation map object containing nominal-to-systematic branch mappings.
            Initialized on first run if nominal_only is False, otherwise remains None.

        Notes
        -----
        - The processor does not modify the input arrays; it only initializes the variation map.
        - The variation map is loaded lazily on the first call to run(), using the file path
          from the processor reports.
        - If nominal_only is True, no variation map is created, and downstream processors
          will only process nominal data.
        - The variation map can be accessed by other processors that need to apply systematic
          variations to branches.

        Returns
        -------
        dict[str, ak.Array]
            Dictionary with a single key "arrays" containing the unmodified input arrays.

        """
        super().__init__(name="variations", disable_variations=True)
        self._nominal_only = nominal_only
        self.filter_out = filter_out
        self.key = key

        self._variation_map: VariationMap | None = None

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if self._variation_map is None and not self._nominal_only:
            current_file_path = self.reports["file_path"]  # type: ignore[index]
            json_map = get_variations_json(current_file_path, key=self.key)
            self._variation_map = VariationMap(filter_out=self.filter_out, loaded_json_map=json_map)

        return {"arrays": arrays}
