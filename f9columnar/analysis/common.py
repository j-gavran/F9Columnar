import os
from typing import Any

import awkward as ak

from f9columnar.arrays import GroupArrays
from f9columnar.processors import Processor
from f9columnar.processors_collection import decorate_branches
from f9columnar.utils.regex_helpers import (
    extract_campaign_from_file,
    extract_dsid_from_file,
    extract_user_from_file,
    extract_year_from_file,
)

SELECTED_BRANCHES = [
    ("el_selected_NOSYS", "el_selected"),
    ("mu_selected_NOSYS", "mu_selected"),
    ("tau_selected_NOSYS", "tau_selected"),
]


@decorate_branches("randomRunNumber", "runNumber")
class RunNumberProcessor(Processor):
    def __init__(self) -> None:
        super().__init__(name="runNumber", disable_variations=True)
        self.attach_branch(("tau_pt_NOSYS", "tau_pt"), is_varied=True)

    def _run_groups(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        if self.is_data:
            del arrays["randomRunNumber"]
        else:
            run_number = arrays["randomRunNumber"]
            del arrays["randomRunNumber"]
            del arrays["runNumber"]
            arrays["runNumber"] = run_number

        return {"arrays": arrays}

    def _run_arrays(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if self.is_data:
            arrays = ak.without_field(arrays, "randomRunNumber")
        else:
            run_number = arrays["randomRunNumber"]
            arrays["runNumber"] = run_number
            arrays = ak.without_fields(arrays, "randomRunNumber")

        return {"arrays": arrays}

    def run(self, arrays: Any) -> dict[str, Any]:
        if isinstance(arrays, GroupArrays):
            return self._run_groups(arrays)
        else:
            return self._run_arrays(arrays)


class SampleInfoProcessor(Processor):
    def __init__(self) -> None:
        super().__init__(name="sampleInfo", disable_variations=True)
        self._sample_info: dict[str, Any] = {}

        self._is_set: bool = False

    def run(self, arrays: Any) -> dict[str, Any]:
        if not self._is_set:
            if self.reports is None:
                raise RuntimeError("Reports data is not available for SampleInfoProcessor.")

            file_name = os.path.basename(self.reports["file_path"])

            campaign = extract_campaign_from_file(file_name)
            year = extract_year_from_file(file_name)

            if campaign is not None:
                if year is not None:
                    raise RuntimeError("Both campaign and year were extracted from the file name!")

                match campaign:
                    case "MC20a":
                        year = 1516
                    case "MC20d":
                        year = 17
                    case "MC20e":
                        year = 18
                    case "MC23a":
                        year = 22
                    case "MC23d":
                        year = 23
                    case _:
                        raise RuntimeError(f"Unknown campaign extracted from file name: {campaign}!")

            self._sample_info = {
                "dsid": extract_dsid_from_file(file_name),
                "campaign": extract_campaign_from_file(file_name),
                "year": year,
                "user": extract_user_from_file(file_name),
            }

            self._is_set = True

        return {"arrays": arrays}
