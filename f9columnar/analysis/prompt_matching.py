import awkward as ak

from f9columnar.arrays import GroupArrays
from f9columnar.processors import Processor, count_events


class ElectronPromptMatching(Processor):
    def __init__(self, mctc: bool = True, prefix: str = "") -> None:
        """Select prompt electrons using truth information.

        References
        ----------
        [1] - https://gitlab.cern.ch/atlas/athena/-/blob/21.2/PhysicsAnalysis/MCTruthClassifier/MCTruthClassifier/MCTruthClassifierDefs.h
        [2] - https://gitlab.cern.ch/atlas/athena/-/tree/21.2/PhysicsAnalysis/AnalysisCommon/TruthClassification#truthclassification

        """
        super().__init__(name=f"{prefix}electronPromptMatching", disable_variations=True)
        self.mctc = mctc

        if self.mctc:
            self.prompt_branch = "el_truth_isPrompt"
        else:
            self.prompt_branch = "el_truth_classification"

        self.attach_branch(self.prompt_branch, is_varied=False, overwrite=True)

    @count_events
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        if self.is_data:
            return {"arrays": arrays}

        is_prompt_mask: ak.Array

        if self.mctc:
            is_prompt_mask = arrays[self.prompt_branch] == 1
        else:
            iso_electron, cf_iso_electron = arrays[self.prompt_branch] == 2, arrays[self.prompt_branch] == 3
            is_prompt_mask = iso_electron | cf_iso_electron

        arrays["el"] = arrays["el"][is_prompt_mask]

        return {"arrays": arrays}


class MuonPromptMatching(Processor):
    def __init__(self, mctc: bool = True, prefix: str = "") -> None:
        super().__init__(name=f"{prefix}muonPromptMatching", disable_variations=True)
        self.mctc = mctc

        if self.mctc:
            self.prompt_branch = "mu_truth_isPrompt"
        else:
            self.prompt_branch = "mu_truth_classification"

        self.attach_branch(self.prompt_branch, is_varied=False, overwrite=True)

    @count_events
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        if self.is_data:
            return {"arrays": arrays}

        is_prompt_mask: ak.Array

        if self.mctc:
            is_prompt_mask = arrays[self.prompt_branch] == 1
        else:
            is_prompt_mask = arrays[self.prompt_branch] == 4

        arrays["mu"] = arrays["mu"][is_prompt_mask]

        return {"arrays": arrays}
