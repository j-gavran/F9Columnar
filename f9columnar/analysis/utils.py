import re

VALID_BRANCH_GROUPS = {"el", "mu", "tau", "jet", "met", "weight"}
VALID_VARIATIONS = {"EG", "MUON", "TAUS", "JET", "MET", "EL_EFF", "MUON_EFF", "FT_EFF", "GEN", "extrapolation"}
VALID_VARIATIONS_PATTERN = rf"_({'|'.join(map(re.escape, VALID_VARIATIONS))})_(.*?)__"

ELECTRON_PDGID = 11
MUON_PDGID = 13
TAU_PDGID = 15


def find_variation_in_branch(branch: str) -> str | None:
    match = re.search(VALID_VARIATIONS_PATTERN, branch)

    if match:
        variation, payload = match.groups()
        result = f"{variation}_{payload}"
    else:
        result = None

    return result
