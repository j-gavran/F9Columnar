import re
from abc import abstractmethod
from typing import Any

import awkward as ak
import numpy as np

from f9columnar.analysis.trigger_hiarchy import construct_trigger_hierarchies
from f9columnar.arrays import GroupArrays
from f9columnar.processors import Processor
from f9columnar.variations import vary

TRIGGER_PT: dict[str, float] = {
    "ptBaseline": 30.0,
    "ptBaselineLow": 10.0,
    "pt10": 11.0,
    "pt12": 13.0,
    "pt14": 15.0,
    "pt15": 16.0,
    "pt17": 18.0,
    "pt18": 19.0,
    "pt20": 21.0,
    "pt22": 23.0,
    "pt24": 25.0,
    "pt26": 27.0,
    "pt28": 29.0,
    "pt60": 65.0,
    "pt70": 75.0,
    "pt80": 85.0,
    "pt100": 105.0,
    "pt120": 126.0,
    "pt140": 147.0,
    "pt160": 168.0,
    "ptUnprescaledEl": 315.0,
    "ptMax": np.inf,
}

MC_RUN_NUMBERS: dict[str, int] = {
    "MC16a": 284500,
    "MC16d": 300000,
    "MC16e": 310000,
    "MC20a": 410000,
    "MC20d": 450000,
}

DATA_RUN_NUMBERS: dict[int, tuple[int, int]] = {
    15: (0, 290000),
    16: (290000, 324000),
    1516: (0, 324000),
    17: (324000, 348000),
    171: (324000, 326834),
    170: (326834, 328394),
    172: (328394, 348000),
    18: (348000, 410000),
    22: (410000, 448000),
    23: (448000, 470000),
    24: (470000, 999999),
}


def classify_trigger(trigger_name: str) -> dict[str, Any]:
    # determine lepton type(s)
    leptons = []
    if re.search(r"\b2e\b|e\d+", trigger_name):
        leptons.append("el")
    if re.search(r"\b2mu\b|mu\d+", trigger_name):
        leptons.append("mu")
    if re.search(r"tau\d+", trigger_name):
        leptons.append("tau")

    if len(leptons) == 3:
        raise ValueError("Trigger cannot have all three lepton types!")

    if len(leptons) == 0:
        raise ValueError("Trigger must have at least one lepton type!")

    # check if dilepton
    dilepton = (
        len(leptons) > 1
        or bool(re.search(r"2(e|mu)", trigger_name))
        or len(re.findall(r"(e|mu|tau)\d+", trigger_name)) == 2
        or ("tau" in leptons and ("el" in leptons or "mu" in leptons))
    )

    # check if symmetric
    symmetric = False
    if dilepton:
        sym_el_mu = re.search(r"2(e|mu|tau)\d+", trigger_name)
        if sym_el_mu is not None:
            symmetric = True
        if len(leptons) == 1:
            leptons = [leptons[0], leptons[0]]

    # determine mixed-flavor
    mixed_flavor = None
    if dilepton and not symmetric:
        if "el" in leptons and "mu" in leptons:
            mixed_flavor = "emu"
        elif "el" in leptons and "tau" in leptons:
            mixed_flavor = "etau"
        elif "mu" in leptons and "tau" in leptons:
            mixed_flavor = "mutau"

    return {
        "leptons": leptons,
        "dilepton": dilepton,
        "symmetric": symmetric,
        "mixed_flavor": mixed_flavor,
    }


class Trigger:
    def __init__(
        self,
        name: str,
        leg1_eff: str | None = None,
        leg2_eff: str | None = None,
        leg1_use_eff_sf: bool = False,
        leg2_use_eff_sf: bool = False,
        el_id: str | None = None,
        el_iso: str | None = None,
        mu_reco: str | None = None,
        tau_id: str | None = None,
        year: int | None = None,
        run_range: tuple[int, int] | None = None,
        pt_low: float | str = 0.0,
        pt_high: float | str = np.inf,
        prescale: bool = False,
    ) -> None:
        self.name = name

        if leg1_eff is None and leg2_eff is not None:
            raise ValueError("If leg2_eff is specified, leg1_eff must also be specified!")

        self.leg1_eff = leg1_eff
        self.leg2_eff = leg2_eff
        self.leg1_use_eff_sf = leg1_use_eff_sf
        self.leg2_use_eff_sf = leg2_use_eff_sf

        self.el_id = el_id
        self.el_iso = el_iso
        self.mu_reco = mu_reco
        self.tau_id = tau_id

        self.prescale = prescale

        self.trigger_info_dct = classify_trigger(self.name)

        if self.trigger_info_dct["symmetric"] and self.leg1_eff is not None and self.leg2_eff is None:
            self.leg2_eff = self.leg1_eff

        self._set_pt_thresholds(pt_low, pt_high)
        self._set_run_range(year, run_range)
        self._set_leg_names()

        self._trigger_branches = (
            f"trigPassed_{self.name}",
            f"trigMatched_{self.name}.first",
            f"trigMatched_{self.name}.second",
        )
        self._prescale_branch = f"trigPrescale_{self.name}"

    def _set_pt_thresholds(self, pt_low: float | str, pt_high: float | str) -> None:
        if type(pt_low) is float:
            low = pt_low
        elif type(pt_low) is str:
            low = TRIGGER_PT[pt_low]
        else:
            raise TypeError("pt_low must be either float or str")

        if type(pt_high) is float:
            high = pt_high
        elif type(pt_high) is str:
            high = TRIGGER_PT[pt_high]
        else:
            raise TypeError("pt_high must be either float or str")

        if low != 0.0 and high != np.inf:
            self._has_pt_requirement = True
        else:
            self._has_pt_requirement = False

        self._pt_low, self._pt_high = low * 1e3, high * 1e3

    @property
    def pt_low(self) -> float:
        return self._pt_low

    @property
    def pt_high(self) -> float:
        return self._pt_high

    @property
    def has_pt_requirement(self) -> bool:
        return self._has_pt_requirement

    def _set_run_range(self, year: int | None, run_range: tuple[int, int] | None) -> None:
        if run_range is None and year is None:
            raise ValueError("Either run_range or year must be specified!")

        if run_range is not None and year is not None:
            raise ValueError("Only one of run_range or year should be specified!")

        _year: int | None = None

        if run_range is not None:
            for y, (low, up) in DATA_RUN_NUMBERS.items():
                if run_range[0] >= low and run_range[1] <= up:
                    _year = y
                    break

            if _year is None:
                raise ValueError(f"Run range {run_range} does not correspond to a year!")
            else:
                self._year = _year

            self._run_range = run_range

        if year is not None:
            if year not in DATA_RUN_NUMBERS:
                raise ValueError(f"Year {year} is not recognized!")

            self._run_range = DATA_RUN_NUMBERS[year]
            self._year = year

        if self._year in {170, 171, 172}:
            self._year = 17

    def _set_leg_names(self) -> None:
        split_name = self.name.split("_")[1:]
        if self.trigger_info_dct["dilepton"] and self.trigger_info_dct["symmetric"]:
            leg_name = "_".join(split_name)[1:]
            self.leg2_name, self.leg1_name = leg_name, leg_name
        elif self.trigger_info_dct["dilepton"] and not self.trigger_info_dct["symmetric"]:
            leg1_name, leg2_name = "", ""

            part_idx = 0
            for part in split_name:
                if part.startswith("e") or part.startswith("mu") or part.startswith("tau"):
                    part_idx += 1

                if part_idx == 1:
                    leg1_name += part + "_"
                else:
                    leg2_name += part + "_"

            self.leg1_name, self.leg2_name = leg1_name.rstrip("_"), leg2_name.rstrip("_")
        elif not self.trigger_info_dct["dilepton"]:
            self.leg1_name = "_".join(split_name)
            self.leg2_name = ""
        else:
            raise ValueError("Invalid trigger configuration!")

    @property
    def year(self) -> int:
        return self._year

    def get_run_range(self, is_data: bool) -> tuple[int, int]:
        if not is_data:
            if self.year in {15, 16}:
                return DATA_RUN_NUMBERS[1516]

        return self._run_range

    @property
    def trigger_branches(self) -> tuple[str, str, str]:
        return self._trigger_branches

    @property
    def prescale_branch(self) -> str | None:
        if self.trigger_info_dct["dilepton"]:
            raise ValueError("Prescale branches are not supported for dilepton triggers!")

        if self.prescale:
            branch = self._prescale_branch
        else:
            branch = None

        return branch

    def _get_eff_type(self, trig_obj: str, eff_type: str, n_leg: int) -> str:
        if eff_type == "data" and (self.leg1_use_eff_sf and n_leg == 1) or (self.leg2_use_eff_sf and n_leg == 2):
            eff_str = f"{trig_obj}_effSF_Trig"
        elif eff_type == "data":
            eff_str = f"{trig_obj}_effData_Trig"
        elif eff_type == "mc":
            eff_str = f"{trig_obj}_effMC_Trig"
        else:
            raise ValueError("eff_type must be either 'data' or 'mc'!")

        return eff_str

    def _get_el_eff(self, eff_type: str, n_leg: int = 1) -> str:
        if self.el_id is None or self.el_iso is None:
            raise ValueError("el_id and el_iso must be specified for electron triggers!")

        if self.leg1_eff is None:
            raise ValueError("leg1_eff must be specified for electron triggers!")

        eff_str = self._get_eff_type("el", eff_type, n_leg)
        eff_str += f"_{self.el_id}_{self.el_iso}_"

        if n_leg == 1:
            eff_str += self.leg1_eff
        elif n_leg == 2:
            if self.leg2_eff is None:
                raise ValueError("leg2_eff must be specified for the second electron leg!")

            eff_str += f"{self.leg2_eff}"
        else:
            raise ValueError("n_leg must be either 1 or 2!")

        return eff_str

    def _get_mu_eff(self, eff_type: str, n_leg: int = 1) -> str:
        if self.mu_reco is None:
            raise ValueError("mu_reco must be specified for muon triggers!")

        if self.leg1_eff is None or self.leg2_eff is None:
            raise ValueError(f"leg1_eff and leg2_eff must be specified for muon trigger: {self.name}!")

        eff_str = self._get_eff_type("mu", eff_type, n_leg)
        eff_str += f"_{self.mu_reco}_"

        if n_leg == 1:
            eff_str += self.leg1_eff
        elif n_leg == 2:
            if self.leg2_eff is None:
                raise ValueError("leg2_eff must be specified for the second muon leg!")

            eff_str += self.leg2_eff
        else:
            raise ValueError("n_leg must be either 1 or 2!")

        return eff_str

    def _get_tau_eff(self, eff_type: str, n_leg: int = 1) -> str:
        if self.tau_id is None:
            raise ValueError("tau_id must be specified for tau triggers!")

        if self.leg1_eff is None:
            raise ValueError("leg1_eff must be specified for tau triggers!")

        eff_str = self._get_eff_type("tau", eff_type, n_leg)
        eff_str += f"_{self.tau_id}_"

        if n_leg == 1:
            eff_str += self.leg1_eff
        elif n_leg == 2:
            if self.leg2_eff is None:
                raise ValueError("leg2_eff must be specified for the second tau leg!")

            eff_str += f"_{self.leg2_eff}"
        else:
            raise ValueError("n_leg must be either 1 or 2!")

        return eff_str

    def get_single_trigger_eff(self, eff_type: str) -> str:
        is_dilepton = self.trigger_info_dct["dilepton"]
        leptons = self.trigger_info_dct["leptons"]

        if not is_dilepton and leptons[0] == "el":
            return self._get_el_eff(eff_type, n_leg=1)

        if not is_dilepton and leptons[0] == "mu":
            return self._get_mu_eff(eff_type, n_leg=1)

        if not is_dilepton and leptons[0] == "tau":
            return self._get_tau_eff(eff_type, n_leg=1)

        raise ValueError("Unsupported trigger configuration!")

    def get_di_trigger_eff(self, eff_type: str) -> tuple[str, str]:
        is_dilepton = self.trigger_info_dct["dilepton"]
        is_symmetric = self.trigger_info_dct["symmetric"]
        leptons = self.trigger_info_dct["leptons"]

        if is_symmetric and leptons[0] == "el":
            leg_eff = self._get_el_eff(eff_type, n_leg=1)
            return leg_eff, leg_eff

        if is_symmetric and leptons[0] == "mu":
            leg_eff = self._get_mu_eff(eff_type, n_leg=1)
            return leg_eff, leg_eff

        if is_dilepton and leptons == ["el", "mu"]:
            return self._get_el_eff(eff_type, n_leg=1), self._get_mu_eff(eff_type, n_leg=2)

        if is_dilepton and leptons == ["el", "el"]:
            return self._get_el_eff(eff_type, n_leg=1), self._get_el_eff(eff_type, n_leg=2)

        if is_dilepton and leptons == ["mu", "mu"]:
            return self._get_mu_eff(eff_type, n_leg=1), self._get_mu_eff(eff_type, n_leg=2)

        if is_dilepton and leptons == ["tau", "tau"]:
            return self._get_tau_eff(eff_type, n_leg=1), self._get_tau_eff(eff_type, n_leg=2)

        if is_dilepton and leptons == ["el", "tau"]:
            return self._get_el_eff(eff_type, n_leg=1), self._get_tau_eff(eff_type, n_leg=2)

        if is_dilepton and leptons == ["mu", "tau"]:
            return self._get_mu_eff(eff_type, n_leg=1), self._get_tau_eff(eff_type, n_leg=2)

        raise ValueError("Unsupported trigger configuration!")

    def get_leg_names(self) -> tuple[str, str | None]:
        if self.trigger_info_dct["dilepton"]:
            return self.leg1_name, self.leg2_name if self.leg2_name else None
        else:
            return self.leg1_name, None

    def __str__(self) -> str:
        return f"Trigger({self.name}, year={self.year}, range={self._run_range}, pt={self.has_pt_requirement})"

    def __repr__(self) -> str:
        return self.__str__()


class TriggerProcessor(Processor):
    triggers: list[Trigger]

    def __init__(
        self,
        name,
        use_sf: bool = True,
        trigger_match: bool = True,
        prescale: bool = False,
        disable_variations: bool = False,
    ) -> None:
        super().__init__(name, disable_variations=disable_variations)
        if not hasattr(self, "triggers"):
            raise ValueError("TriggerProcessor subclasses must define 'triggers' attribute!")

        self.use_sf = use_sf
        self.trigger_match = trigger_match
        self.prescale = prescale

        self._check_pt_requirements()

        self.triggers_by_year = self._group_triggers_by_year()

        self.trigger_hierarchy = construct_trigger_hierarchies()

    def _check_pt_requirements(self) -> None:
        """Validate pt requirements configuration. This should only be used with single lepton preselection.

        Allowed:
          - none or all triggers should have pt requirements
          - allow only single-lepton triggers to have pt requirement (checked in _get_valid_trigger_mask)

        """
        pt_reqs = []

        for t in self.triggers:
            pt_reqs.append(t.has_pt_requirement)

        if not all(pt_reqs) and any(pt_reqs):
            raise RuntimeError("Either none or all single-lepton triggers must have pt requirements!")

    def _group_triggers_by_year(self, or_triggers: bool = False) -> dict[int, list[Trigger]]:
        triggers_by_year: dict[int, list[Trigger]] = {}
        for trigger in self.triggers:
            year = trigger.year

            if year not in triggers_by_year:
                triggers_by_year[year] = []

            triggers_by_year[year].append(trigger)

        if or_triggers:
            for year in triggers_by_year:
                merged = []
                for t in triggers_by_year[year]:
                    merged.append(t)

                triggers_by_year[year] = merged

        return triggers_by_year

    def set_working_points(
        self,
        el_id: str | None = None,
        el_iso: str | None = None,
        mu_reco: str | None = None,
        tau_id: str | None = None,
    ) -> None:
        if el_id is None and el_iso is not None:
            raise ValueError("If el_iso is specified, el_id must also be specified!")

        if el_id is not None and el_iso is None:
            raise ValueError("If el_id is specified, el_iso must also be specified!")

        if el_id is not None and el_iso is not None:
            for t in self.triggers:
                t.el_id = el_id
                t.el_iso = el_iso

        if mu_reco is not None:
            for t in self.triggers:
                t.mu_reco = mu_reco

        if tau_id is not None:
            for t in self.triggers:
                t.tau_id = tau_id

    def _get_branches_from_trigger(self, trigger: Trigger) -> set[str]:
        branches = set()

        passed, first_match, second_match = trigger.trigger_branches
        branches.add(passed)

        if self.trigger_match:
            first_match_split, second_match_split = first_match.split("."), second_match.split(".")
            branches.add(f"{first_match_split[0]}/{first_match_split[0]}.{first_match_split[1]}")
            branches.add(f"{second_match_split[0]}/{second_match_split[0]}.{second_match_split[1]}")

        if self.prescale:
            prescale_branch = trigger.prescale_branch
            if prescale_branch is not None:
                branches.add(prescale_branch)
            else:
                raise ValueError("Requested prescale branches, but trigger does not support prescales!")

        if self.use_sf:
            is_dilepton = trigger.trigger_info_dct["dilepton"]

            eff_types = ["mc", "data"]

            for eff_type in eff_types:
                if is_dilepton:
                    leg1_eff, leg2_eff = trigger.get_di_trigger_eff(eff_type=eff_type)
                    branches.add(leg1_eff)
                    branches.add(leg2_eff)
                else:
                    eff = trigger.get_single_trigger_eff(eff_type=eff_type)
                    branches.add(eff)

        return branches

    def set_trigger_branches(self) -> None:
        branches = set()
        for t in self.triggers:
            trig_branches = self._get_branches_from_trigger(t)
            branches.update(trig_branches)

        for branch in branches:
            if "trigMatched" in branch or "trigPrescale" in branch or "trigPassed" in branch:
                is_varied = False
            else:
                is_varied = True

            self.attach_branch(branch, is_varied=is_varied)

        present_leptons = {"el": False, "mu": False, "tau": False}
        for t in self.triggers:
            for lep in t.trigger_info_dct["leptons"]:
                present_leptons[lep] = True

        for lep in present_leptons:
            if present_leptons[lep]:
                self.attach_branch((f"{lep}_pt_NOSYS", f"{lep}_pt"), is_varied=True, overwrite=True)

    def _select_pt_branch(self, lep: str) -> str:
        if lep == "el" and hasattr(self, "el_pt"):
            return self.el_pt
        elif lep == "mu" and hasattr(self, "mu_pt"):
            return self.mu_pt
        elif lep == "tau" and hasattr(self, "tau_pt"):
            return self.tau_pt
        else:
            raise RuntimeError("Invalid configuration for selecting pt branch!")

    def _check_lepton_above_threshold(
        self, arrays: GroupArrays, lepton_type: str, lepton_idx: ak.Array, pt_threshold: float
    ) -> ak.Array:
        pt_branch = self._select_pt_branch(lepton_type)
        pt_array = arrays[lepton_type, pt_branch]

        lepton_idx_np = ak.to_numpy(lepton_idx)

        valid_idx = lepton_idx_np >= 0
        counts = ak.to_numpy(ak.num(pt_array, axis=-1))
        idx_in_bounds = lepton_idx_np < counts
        valid_mask = valid_idx & idx_in_bounds

        offsets = np.zeros(len(counts) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)

        pt_flat = ak.to_numpy(ak.flatten(pt_array))

        global_idx = offsets[:-1] + lepton_idx_np

        result = np.zeros(len(lepton_idx_np), dtype=bool)
        result[valid_mask] = pt_flat[global_idx[valid_mask]] >= pt_threshold

        return ak.Array(result)

    def _validate_single_lepton_trigger(
        self,
        arrays: GroupArrays,
        trigger: Trigger,
        matched_idx: ak.Array,
    ) -> ak.Array:
        lepton_type = trigger.trigger_info_dct["leptons"][0]
        leg_name, _ = trigger.get_leg_names()

        if leg_name in self.trigger_hierarchy.thresholds:
            threshold = self.trigger_hierarchy.thresholds[leg_name]
            return self._check_lepton_above_threshold(arrays, lepton_type, matched_idx, threshold)
        else:
            # no threshold defined, just check index is valid
            return matched_idx >= 0

    def _validate_symmetric_dilepton_trigger(
        self,
        arrays: GroupArrays,
        trigger: Trigger,
        first_idx: ak.Array,
        second_idx: ak.Array,
    ) -> ak.Array:
        lepton_type = trigger.trigger_info_dct["leptons"][0]
        leg_name, _ = trigger.get_leg_names()

        if leg_name in self.trigger_hierarchy.thresholds:
            threshold = self.trigger_hierarchy.thresholds[leg_name]
            first_passes = self._check_lepton_above_threshold(arrays, lepton_type, first_idx, threshold)
            second_passes = self._check_lepton_above_threshold(arrays, lepton_type, second_idx, threshold)
        else:
            first_passes = first_idx >= 0
            second_passes = second_idx >= 0

        # must be different leptons
        different_leptons = first_idx != second_idx

        return first_passes & second_passes & different_leptons

    def _validate_asymmetric_dilepton_trigger(
        self,
        arrays: GroupArrays,
        trigger: Trigger,
        first_idx: ak.Array,
        second_idx: ak.Array,
    ) -> ak.Array:
        leptons = trigger.trigger_info_dct["leptons"]
        leg1_name, leg2_name = trigger.get_leg_names()

        if len(leptons) == 1:
            raise RuntimeError("Asymmetric dilepton triggers must have two lepton types!")

        first_type = leptons[0]
        second_type = leptons[1]

        if leg1_name in self.trigger_hierarchy.thresholds:
            threshold1 = self.trigger_hierarchy.thresholds[leg1_name]
            first_passes = self._check_lepton_above_threshold(arrays, first_type, first_idx, threshold1)
        else:
            first_passes = first_idx >= 0

        if leg2_name in self.trigger_hierarchy.thresholds:
            threshold2 = self.trigger_hierarchy.thresholds[leg2_name]
            second_passes = self._check_lepton_above_threshold(arrays, second_type, second_idx, threshold2)
        else:
            second_passes = second_idx >= 0

        return first_passes & second_passes

    def _validate_trigger_matching(
        self, arrays: GroupArrays, trigger: Trigger, first_idx: ak.Array, second_idx: ak.Array
    ) -> ak.Array:
        is_dilepton = trigger.trigger_info_dct["dilepton"]
        is_symmetric = trigger.trigger_info_dct["symmetric"]

        if not is_dilepton:
            return self._validate_single_lepton_trigger(arrays, trigger, first_idx)
        elif is_symmetric:
            return self._validate_symmetric_dilepton_trigger(arrays, trigger, first_idx, second_idx)
        else:
            return self._validate_asymmetric_dilepton_trigger(arrays, trigger, first_idx, second_idx)

    def _get_trigger_decision_mask(self, arrays: GroupArrays, trigger: Trigger) -> ak.Array:
        return arrays["other", trigger.trigger_branches[0]]

    def _get_valid_trigger_mask(self, arrays: GroupArrays, trigger: Trigger) -> dict[str, ak.Array]:
        run_number: ak.Array = arrays["other", "runNumber"]
        run_range = trigger.get_run_range(is_data=self.is_data)

        # event-level masks
        run_mask = (run_number >= run_range[0]) & (run_number < run_range[1])
        decision_mask = self._get_trigger_decision_mask(arrays, trigger)
        event_mask = run_mask & decision_mask

        group_valid_masks: dict[str, ak.Array] = {}

        # apply trigger matching if enabled
        if self.trigger_match:
            _, first_match_branch, second_match_branch = trigger.trigger_branches

            first_match: ak.Array = arrays["other", first_match_branch]
            second_match: ak.Array = arrays["other", second_match_branch]

            # check if matching succeeded (list is not empty)
            first_matched = ak.num(first_match, axis=-1) > 0

            # extract matched lepton indices (-1 if no match)
            first_idx = ak.fill_none(ak.firsts(first_match, axis=-1), -1)

            if trigger.trigger_info_dct["dilepton"]:
                # for dilepton: both legs must be matched
                second_matched = ak.num(second_match, axis=-1) > 0
                second_idx = ak.fill_none(ak.firsts(second_match, axis=-1), -1)

                match_mask = first_matched & second_matched
            else:
                # single lepton: only first leg, set second to -1
                second_idx = ak.full_like(first_idx, -1)
                match_mask = first_matched

            # validate that matched leptons meet trigger requirements
            validation_mask = self._validate_trigger_matching(arrays, trigger, first_idx, second_idx)

            event_mask = event_mask & match_mask & validation_mask

        leptons = trigger.trigger_info_dct["leptons"]

        for lep in leptons:
            if trigger.has_pt_requirement:
                if len(leptons) > 1:
                    raise RuntimeError("Same flavor dilepton required for pt cut!")

                pt_branch = self._select_pt_branch(lep)
                pt_ak_array: ak.Array = arrays[lep, pt_branch]

                # check if all events are single lepton
                if not ak.all(ak.num(pt_ak_array, axis=-1) <= 1):
                    raise RuntimeError("pt cut only supports single-lepton events!")

                # per-lepton pT mask
                pt_mask = (pt_ak_array >= trigger.pt_low) & (pt_ak_array < trigger.pt_high)

                # assumption: one lepton per event for pt mask!
                # check if ANY lepton in pT range
                # reduce to event-level: at least one lepton in pT range
                # ak.any() reduces (events, leptons) -> (events,)
                any_lep_in_pt_range = ak.any(pt_mask, axis=-1)

                # combine: event passes AND at least one lepton in range
                mask = event_mask & any_lep_in_pt_range
            else:
                # no pT requirement, just event-level mask
                mask = event_mask

            group_valid_masks[lep] = mask

        return group_valid_masks

    def _get_matching_triggers(self) -> list[Trigger]:
        processor_year = self.sample_info.get("year", None) if self.sample_info is not None else None

        if processor_year is None:
            raise RuntimeError("Sample year information is not available in trigger processor!")

        # find matching triggers for this year
        matching_triggers = []
        for year, triggers in self.triggers_by_year.items():
            if processor_year == year or (processor_year == 1516 and year in {15, 16}):
                matching_triggers.extend(triggers)
                break

        return matching_triggers

    def run_triggers(self, arrays: GroupArrays) -> GroupArrays:
        """Apply trigger selection by OR-ing all valid triggers for the current year.

        This method:
          1. Identifies triggers matching the sample year
          2. Collects all valid trigger masks (considering pt, run ranges and trigger matching if enabled)
          3. OR-combines masks per lepton group
          4. OR-combines across lepton groups
          5. Applies final mask to arrays

        Returns:
            Filtered GroupArrays containing only events passing trigger selection.

        """
        matching_triggers = self._get_matching_triggers()

        if not matching_triggers:
            # no triggers found for this year, return arrays unchanged
            return arrays

        # collect all individual trigger masks organized by lepton type
        lepton_masks: dict[str, list[ak.Array]] = {}

        for single_trigger in matching_triggers:
            group_valid_masks = self._get_valid_trigger_mask(arrays, single_trigger)

            # append each lepton group's mask to the collection
            for lep, mask in group_valid_masks.items():
                if lep not in lepton_masks:
                    lepton_masks[lep] = []
                lepton_masks[lep].append(mask)

        # OR-combine all masks for each lepton group
        combined_lepton_masks: dict[str, ak.Array] = {}
        for lep, mask_list in lepton_masks.items():
            if len(mask_list) == 1:
                combined_lepton_masks[lep] = mask_list[0]
            else:
                # OR multiple masks
                combined_mask = mask_list[0]
                for mask in mask_list[1:]:
                    combined_mask = combined_mask | mask
                combined_lepton_masks[lep] = combined_mask

        # OR-combine across all lepton groups to get final event-level mask
        if not combined_lepton_masks:
            # no valid masks found, return arrays unchanged
            return arrays

        lepton_mask_list = list(combined_lepton_masks.values())
        if len(lepton_mask_list) == 1:
            final_mask = lepton_mask_list[0]
        else:
            # OR multiple masks
            final_mask = lepton_mask_list[0]
            for mask in lepton_mask_list[1:]:
                final_mask = final_mask | mask

        # apply the final mask
        arrays = arrays[None, final_mask]  # type: ignore[index, assignment]

        return arrays

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        pass


class ORTrigger(TriggerProcessor):
    triggers: list[Trigger] = []

    def __init__(
        self,
        name,
        *trigger_processors: TriggerProcessor,
        use_sf: bool = True,
        trigger_match: bool = True,
        prescale: bool = False,
        disable_variations: bool = False,
    ) -> None:
        super().__init__(name, use_sf, trigger_match, prescale, disable_variations)

        for trigger_proc in trigger_processors:
            if not isinstance(trigger_proc, TriggerProcessor):
                raise ValueError("ORTrigger only accepts TriggerProcessor instances!")

            self.triggers.extend(trigger_proc.triggers)

            for branch in trigger_proc.branches:
                self.attach_branch(branch, is_varied=False, overwrite=True)

            for branch in trigger_proc.varied_branches:
                branch = branch.replace("_NOSYS", "")
                self.attach_branch(branch, is_varied=True, overwrite=True)

        self.triggers_by_year = self._group_triggers_by_year()

    @vary("arrays")
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        arrays = self.run_triggers(arrays)
        return {"arrays": arrays}
