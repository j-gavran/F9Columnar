import awkward as ak

from f9columnar.arrays import GroupArrays
from f9columnar.processors import Processor


class ElectronType(Processor):
    def __init__(self, lh_wp: str, iso_wp: str, prefix: str = "") -> None:
        """Classify electrons into loose and tight types.

        Parameters
        ----------
        lh_wp : str
            Likelihood working point. Options are "medium" and "tight".
        iso_wp : str
            Isolation working point. Options are "Loose_VarRad" and "Tight_VarRad".
        prefix : str, optional
            Prefix for the processor name, by default "".

        Note
        ----
        Labels:
          - 0 : tight
          - 1 : loose
          - 2 : strictly loose (fails both lh and iso WPs)

        """
        super().__init__(name=f"{prefix}electronType")
        lh_wps = {
            "medium": "el_likelihood_Medium",
            "tight": "el_likelihood_Tight",
        }
        iso_wps = {
            "Loose_VarRad": "el_isIsolated_Loose_VarRad_NOSYS",
            "Tight_VarRad": "el_isIsolated_Tight_VarRad_NOSYS",
        }

        self.lh_wp, self.iso_wp = lh_wps[lh_wp], iso_wps[iso_wp]

        self.attach_branch(self.lh_wp, is_varied=False)
        self.attach_branch(self.iso_wp, is_varied=True)

    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        lh_wp_mask = ak.values_astype(arrays[self.lh_wp], bool)
        iso_wp_mask = ak.values_astype(arrays[self.iso_wp], bool)

        type_mask = lh_wp_mask & iso_wp_mask

        el_type = ak.zeros_like(type_mask)  # 0 for tight
        el_type = ak.where(~type_mask, 2, el_type)  # 2 for strictly loose

        arrays["el", "el_type"] = el_type

        return {"arrays": arrays}


class MuonType(Processor):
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
          - 2 : strictly loose (fails both quality and iso WPs)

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

        self.quality_wp = quality_wps[quality_wp]
        self.iso_wp = iso_wps[iso_wp]

        self.attach_branch(self.quality_wp, is_varied=True)
        self.attach_branch(self.iso_wp, is_varied=True)

    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        iso_wp_mask = ak.values_astype(arrays[self.iso_wp], bool)
        quality_wp_mask = ~ak.values_astype(arrays[self.quality_wp], bool)

        type_mask = quality_wp_mask & iso_wp_mask

        mu_type = ak.zeros_like(type_mask)  # 0 for tight
        mu_type = ak.where(~type_mask, 2, mu_type)  # 2 for strictly loose

        arrays["mu", "mu_type"] = mu_type

        return {"arrays": arrays}
