from typing import Any

import awkward as ak

from f9columnar.arrays import GroupArrays
from f9columnar.processors import Processor
from f9columnar.processors_collection import decorate_branches
from f9columnar.variations import vary

SELECTED_BRANCHES = [
    ("el_selected_NOSYS", "el_selected"),
    ("mu_selected_NOSYS", "mu_selected"),
    ("tau_selected_NOSYS", "tau_selected"),
]


class SelectionProcessor(Processor):
    def __init__(self, name: str, disable_variations: bool = False) -> None:
        super().__init__(name=name, disable_variations=disable_variations)
        self.sel_el: bool
        self.sel_mu: bool
        self.sel_tau: bool

        self.el_selected: str
        self.mu_selected: str
        self.tau_selected: str

    def run(self, arrays: Any) -> dict[str, Any]:
        return {"arrays": arrays}


def setup_selected_branches(processor: SelectionProcessor) -> None:
    if processor.sel_tau:
        branches = processor.varied_branches + processor.branches
        for br in branches:
            br_split = br.split("_")

            if br_split[0] != "tau" and br_split[1] == "selected" and br_split[2] != "taus":
                is_varied = processor.is_branch_varied(br)
                processor.remove_branch(br)

                if br_split[0] == "el":
                    new_br = ("el_selected_taus_NOSYS", "el_selected")
                elif br_split[0] == "mu":
                    new_br = ("mu_selected_taus_NOSYS", "mu_selected")
                else:
                    raise ValueError(f"Unexpected branch prefix {br_split[0]} for lepton selection!")

                processor.attach_branch(new_br, is_varied=is_varied, overwrite=True)

    present = {"el": processor.sel_el, "mu": processor.sel_mu, "tau": processor.sel_tau}

    for lepton, is_selected in present.items():
        del_br = f"{lepton}_selected" if not processor.sel_tau else f"{lepton}_selected_taus_NOSYS"
        if not is_selected and hasattr(processor, del_br):
            processor.remove_branch(getattr(processor, del_br))


@decorate_branches(*SELECTED_BRANCHES)
class LeptonSelectionProcessor(SelectionProcessor):
    def __init__(
        self,
        sel_el: bool = False,
        sel_mu: bool = False,
        sel_tau: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__(name=f"{prefix}leptonSelection")

        self.sel_el, self.sel_mu, self.sel_tau = sel_el, sel_mu, sel_tau

    def post_init(self) -> None:
        setup_selected_branches(self)

    @vary("arrays")
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        if self.sel_el:
            selected = arrays["el"][self.el_selected] == 1
            arrays["el"] = arrays["el"][selected]  # type: ignore[assignment, index]

        if self.sel_mu:
            selected = arrays["mu"][self.mu_selected] == 1
            arrays["mu"] = arrays["mu"][selected]  # type: ignore[assignment, index]

        if self.sel_tau:
            selected = arrays["tau"][self.tau_selected] == 1
            arrays["tau"] = arrays["tau"][selected]  # type: ignore[assignment, index]

        return {"arrays": arrays}


@decorate_branches(*SELECTED_BRANCHES)
class LeptonMultiplicityProcessor(SelectionProcessor):
    def __init__(
        self,
        n_el: int | None = None,
        n_mu: int | None = None,
        n_tau: int | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(name=f"{prefix}leptonMultiplicity")
        self.el_pdgid, self.mu_pdgid, self.tau_pdgid = 11, 13, 15

        self.sel_el, self.sel_mu, self.sel_tau = False, False, False

        self.requirement = {}
        if n_el is not None:
            self.requirement[self.el_pdgid] = n_el
            self.sel_el = True

        if n_mu is not None:
            self.requirement[self.mu_pdgid] = n_mu
            self.sel_mu = True

        if n_tau is not None:
            self.requirement[self.tau_pdgid] = n_tau
            self.sel_tau = True

    def post_init(self) -> None:
        setup_selected_branches(self)

    @vary("arrays")
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        all_parts = []

        if self.sel_el:
            all_parts.append(ak.ones_like(arrays["el"][self.el_selected]) * self.el_pdgid)

        if self.sel_mu:
            all_parts.append(ak.ones_like(arrays["mu"][self.mu_selected]) * self.mu_pdgid)

        if self.sel_tau:
            all_parts.append(ak.ones_like(arrays["tau"][self.tau_selected]) * self.tau_pdgid)

        if len(all_parts) == 0:
            return {"arrays": arrays}

        parts = ak.concatenate(all_parts, axis=1)

        mask = ak.ones_like(ak.num(parts, axis=1), dtype=bool)
        for pdgid, count in self.requirement.items():
            mask = mask & (ak.sum(parts == pdgid, axis=1) == count)

        arrays = arrays[None, mask]  # type: ignore[assignment, index]

        return {"arrays": arrays}


@decorate_branches(*SELECTED_BRANCHES)
class LeptonCountProcessor(SelectionProcessor):
    def __init__(
        self,
        n_leptons: int,
        sel_el: bool = False,
        sel_mu: bool = False,
        sel_tau: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__(name=f"{prefix}leptonCount")
        self.n_leptons = n_leptons
        self.sel_el, self.sel_mu, self.sel_tau = sel_el, sel_mu, sel_tau

        self.el_pdgid, self.mu_pdgid, self.tau_pdgid = 11, 13, 15

    def post_init(self) -> None:
        setup_selected_branches(self)

    @vary("arrays")
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        all_parts = []

        if self.sel_el:
            all_parts.append(arrays["el"][self.el_selected])

        if self.sel_mu:
            all_parts.append(arrays["mu"][self.mu_selected])

        if self.sel_tau:
            all_parts.append(arrays["tau"][self.tau_selected])

        if len(all_parts) == 0:
            return {"arrays": arrays}

        leptons = ak.concatenate(all_parts, axis=1)

        mask = ak.num(leptons, axis=1) == self.n_leptons

        arrays = arrays[None, mask]  # type: ignore[assignment, index]

        return {"arrays": arrays}
