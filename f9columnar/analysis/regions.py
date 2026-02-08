import awkward as ak

from f9columnar.arrays import GroupArrays
from f9columnar.processors import Processor
from f9columnar.variations import vary


class ElectronType(Processor):
    lh_wp: str
    iso_wp: str

    def __init__(self, lh_wp: str, iso_wp: str, prefix: str = "") -> None:
        """Classify electrons into loose and tight types.

        Parameters
        ----------
        lh_wp : str
            Likelihood working point. Options are "Medium" and "Tight".
        iso_wp : str
            Isolation working point. Options are "Loose_VarRad" and "Tight_VarRad".
        prefix : str, optional
            Prefix for the processor name, by default "".

        Note
        ----
        Labels:
          - 0 : tight
          - 1 : loose
          - 2 : strictly loose (fails at least one of lh and iso WPs)

        """
        super().__init__(name=f"{prefix}electronType")
        lh_wps = {
            "Medium": "el_likelihood_Medium",
            "Tight": "el_likelihood_Tight",
        }
        iso_wps = {
            "Loose_VarRad": "el_isIsolated_Loose_VarRad_NOSYS",
            "Tight_VarRad": "el_isIsolated_Tight_VarRad_NOSYS",
        }

        lh_wp, iso_wp = lh_wps[lh_wp], iso_wps[iso_wp]

        self.attach_branch((lh_wp, "lh_wp"), is_varied=False)
        self.attach_branch((iso_wp, "iso_wp"), is_varied=True)

        self.attach_branch(("el_type_NOSYS", "el_type"), is_varied=True, is_created=True)

    @vary("arrays")
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        lh_wp_mask = ak.values_astype(arrays[self.lh_wp], bool)
        iso_wp_mask = ak.values_astype(arrays[self.iso_wp], bool)

        type_mask = lh_wp_mask & iso_wp_mask

        el_type = ak.zeros_like(type_mask)  # 0 for tight
        el_type = ak.where(~type_mask, 2, el_type)  # 2 for strictly loose

        arrays.add_varied_array(
            el_type,
            "el_type",
            variation="nominal" if self.current_variation is None else self.current_variation,
            variation_map=self.variation_map,
        )

        return {"arrays": arrays}


class MuonType(Processor):
    quality_wp: str
    iso_wp: str

    def __init__(self, quality_wp: str, iso_wp: str, prefix: str = "") -> None:
        """Classify muons into loose and tight types.

        Parameters
        ----------
        quality_wp : str
            Quality working point. Options are "Medium" and "HighPt".
        iso_wp : str
            Isolation working point. Options are "Loose_VarRad", "Tight_VarRad",
            "PflowLoose_VarRad", and "PflowTight_VarRad".
        prefix : str, optional
            Prefix for the processor name, by default "".

        Note
        ----
        Labels:
          - 0 : tight
          - 1 : loose (unused in current implementation)
          - 2 : strictly loose (fails at least one of quality and iso WPs)

        """
        super().__init__(name=f"{prefix}muonType")
        quality_wps = {
            "Medium": "mu_isBadMuon_Medium_NOSYS",
            "HighPt": "mu_isBadMuon_HighPt_NOSYS",
        }
        iso_wps = {
            "Loose_VarRad": "mu_isIsolated_Loose_VarRad_NOSYS",
            "Tight_VarRad": "mu_isIsolated_Tight_VarRad_NOSYS",
            "PflowLoose_VarRad": "mu_isIsolated_PflowLoose_VarRad_NOSYS",
            "PflowTight_VarRad": "mu_isIsolated_PflowTight_VarRad_NOSYS",
        }

        quality_wp = quality_wps[quality_wp]
        iso_wp = iso_wps[iso_wp]

        self.attach_branch((quality_wp, "quality_wp"), is_varied=True)
        self.attach_branch((iso_wp, "iso_wp"), is_varied=True)

        self.attach_branch(("mu_type_NOSYS", "mu_type"), is_varied=True, is_created=True)

    @vary("arrays")
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        iso_wp_mask = ak.values_astype(arrays[self.iso_wp], bool)
        quality_wp_mask = ~ak.values_astype(arrays[self.quality_wp], bool)

        type_mask = quality_wp_mask & iso_wp_mask

        mu_type = ak.zeros_like(type_mask)  # 0 for tight
        mu_type = ak.where(~type_mask, 2, mu_type)  # 2 for strictly loose

        arrays.add_varied_array(
            mu_type,
            "mu_type",
            variation="nominal" if self.current_variation is None else self.current_variation,
            variation_map=self.variation_map,
        )

        return {"arrays": arrays}


class SelectRegion(Processor):
    type_branch: str

    def __init__(self, group_name: str, select_region: str, prefix: str = "") -> None:
        super().__init__(name=f"{prefix}selectRegion")
        self.group_name = group_name

        if select_region == "tight":
            self.region_idx = 0
        elif select_region == "loose" or select_region == "strictly_loose":
            self.region_idx = 2
        else:
            raise ValueError(f"Unknown region: {select_region}")

        self.attach_branch((f"{group_name}_type_NOSYS", "type_branch"), is_varied=True)

    @vary("arrays")
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        mask = arrays[self.type_branch] == self.region_idx
        arrays = arrays[self.group_name, mask]
        return {"arrays": arrays}
