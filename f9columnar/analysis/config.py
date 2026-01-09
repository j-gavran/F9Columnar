import os
from dataclasses import dataclass

import yaml  # type: ignore[import-untyped]


@dataclass
class AnalysisConfig:
    n_el: int | None = None
    n_mu: int | None = None
    n_tau: int | None = None

    n_leptons: int | None = None

    nominal_only: bool = False

    allow_el: bool = True
    allow_mu: bool = True
    allow_tau: bool = True

    el_prompt_matching: bool = False
    mu_prompt_matching: bool = False

    truth_mctc: bool = True


def read_analysis_config(config_path: str | None = None) -> AnalysisConfig:
    if config_path is None:
        config_path = os.environ.get("ANALYSIS_CONFIG_PATH", "analysis_config.yaml")

    with open(config_path) as f:
        config_data = yaml.safe_load(f)

    return AnalysisConfig(**config_data)
