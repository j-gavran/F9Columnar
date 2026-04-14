import re
from dataclasses import dataclass
from pathlib import Path

from f9columnar.analysis.utils import get_year_from_campaign

_F9COL_DATASET_PATTERN = re.compile(r"f9col_(?:(?P<dataset>.+?)_)?(?P<campaign>MC\d{2}[a-z]|Data_\d{2})_.+?_\d+_.*")

_TN_MERGED_DATASET_PATTERN = re.compile(r"(?P<dataset>[^.]+)\.(?P<variation>[^.]+)\.root")
_TN_DATASET_PATTERN = re.compile(r"TN_.+?_(?P<variation>[A-Z][a-zA-Z0-9]+)_(?P<dataset>.+)_job_\d+")


def extract_dsid_from_file(file_name: str) -> int | None:
    match = re.search(r"user\.[^.]+\.(\d{6})(?!\d)", file_name)

    if match:
        dsid = int(match.group(1))
    else:
        dsid = None

    return dsid


def extract_campaign_from_file(file_name: str) -> str | None:
    match = re.search(r"MC\d{2}[a-zA-Z]", file_name)

    if match:
        campaign = match.group(0)
    else:
        campaign = None

    return campaign


def extract_year_from_file(file_name: str) -> int | None:
    match = re.search(r"Data_\d{2}", file_name)

    if match:
        year = int(match.group(0)[-2:])
    else:
        year = None

    return year


def extract_user_from_file(file_name: str) -> str | None:
    match = re.search(r"user\.([^.]+)\.", file_name)

    if match:
        user = match.group(1)
    else:
        user = None

    return user


def extract_process_name(name: str, job_name: str) -> str:
    match = re.search(rf"f9col_(.*?)_{re.escape(job_name)}", name)
    if match:
        return match.group(1)

    return "unknown"


@dataclass(frozen=True)
class ParsedJobDatasetInfo:
    dataset: str
    is_data: bool | None
    year: int | None
    campaign: str | None
    is_alt: bool = False

    @property
    def name(self) -> str:
        return f"{self.dataset}_{self.campaign}" if self.campaign else self.dataset


def _f9col_extract_dataset_from_job(file_name: str) -> ParsedJobDatasetInfo | None:
    match = _F9COL_DATASET_PATTERN.search(Path(file_name).name)

    if match:
        dataset = match.group("dataset")
        campaign = match.group("campaign")

        if campaign is None:
            return None

        is_data = "data" in campaign.lower()
        year = extract_year_from_file(campaign)
        campaign_name = extract_campaign_from_file(campaign)

        if year is None:
            if campaign_name is None:
                raise RuntimeError(f"Could not extract campaign or year from file name: {file_name}.")

            year = get_year_from_campaign(campaign_name)

        if dataset is None:
            dataset = f"Data_{year}"

        return ParsedJobDatasetInfo(dataset=dataset, is_data=is_data, year=year, campaign=campaign_name)

    return None


def _tn_merged_extract_dataset_from_job(file_name: str) -> ParsedJobDatasetInfo | None:
    alt_match = _TN_MERGED_DATASET_PATTERN.search(Path(file_name).name)

    if alt_match:
        dataset = alt_match.group("dataset")
        is_data = "data." in Path(file_name).name.lower()
        return ParsedJobDatasetInfo(dataset=dataset, is_data=is_data, year=None, campaign=None, is_alt=True)

    return None


def _tn_extract_dataset_from_job(file_name: str) -> ParsedJobDatasetInfo | None:
    parent_dir = Path(file_name).parent.name
    match = _TN_DATASET_PATTERN.search(parent_dir)

    if match:
        dataset = match.group("dataset")
        is_data = f"_{dataset}_".lower() == "_data_" or dataset.lower() == "data"
        return ParsedJobDatasetInfo(dataset=dataset, is_data=is_data, year=None, campaign=None)

    return None


def extract_dataset_from_job(file_name: str) -> ParsedJobDatasetInfo | None:
    main_match = _f9col_extract_dataset_from_job(file_name)

    if main_match is not None:
        return main_match

    tn_merged_match = _tn_merged_extract_dataset_from_job(file_name)

    if tn_merged_match is not None:
        return tn_merged_match

    tn_match = _tn_extract_dataset_from_job(file_name)

    if tn_match is not None:
        return tn_match

    return None
