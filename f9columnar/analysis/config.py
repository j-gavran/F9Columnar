import logging
import os
from dataclasses import dataclass, field
from typing import Any

import yaml

from f9columnar.analysis.utils import VALID_VARIATIONS


@dataclass
class CommonConfig:
    save_path: str = "."
    cut_flow: bool = False
    disable_progress_bar: bool = False
    truth_mctc: bool = True


@dataclass
class DataLoaderConfig:
    step_size: int = 1024
    key: str = "physics"
    num_workers: int = 1

    def __post_init__(self) -> None:
        if self.num_workers == -1:
            self.num_workers = os.cpu_count() or 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_size": self.step_size,
            "key": self.key,
            "num_workers": self.num_workers,
        }


@dataclass
class ElectronConfig:
    count: int | tuple[int, int | str] | None = None
    pt_cut: float | None = None
    select: bool = True
    prompt_matching: bool = False
    likelihood: str = ""
    isolation: str = ""

    def __post_init__(self) -> None:
        if self.pt_cut is not None:
            self.pt_cut = self.pt_cut * 1000.0

        if len(self.likelihood) == 0:
            logging.warning("Electron likelihood working point not specified!")

        if len(self.isolation) == 0:
            logging.warning("Electron isolation working point not specified!")


@dataclass
class MuonConfig:
    count: int | tuple[int, int | str] | None = None
    pt_cut: float | None = None
    select: bool = True
    prompt_matching: bool = False
    quality: str = ""
    isolation: str = ""

    def __post_init__(self) -> None:
        if self.pt_cut is not None:
            self.pt_cut = self.pt_cut * 1000.0

        if len(self.quality) == 0:
            logging.warning("Muon quality working point not specified!")

        if len(self.isolation) == 0:
            logging.warning("Muon isolation working point not specified!")


@dataclass
class TauConfig:
    count: int | tuple[int, int | str] | None = None
    pt_cut: float | None = None
    select: bool = True

    def __post_init__(self) -> None:
        if self.pt_cut is not None:
            self.pt_cut = self.pt_cut * 1000.0


@dataclass
class JetConfig:
    count: int | tuple[int, int | str] | None = None
    pt_cut: float | None = None
    select: bool = True
    bjet_veto: bool = False

    def __post_init__(self) -> None:
        if self.pt_cut is not None:
            self.pt_cut = self.pt_cut * 1000.0


@dataclass
class SystematicsConfig:
    nominal_only: bool = False
    filter_variations: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.filter_variations) > 0:
            for var in self.filter_variations:
                if var not in VALID_VARIATIONS:
                    raise ValueError(f"Invalid variation to filter: {var}. Must be one of {VALID_VARIATIONS}!")


@dataclass
class RegionConfig:
    name: str

    electron: ElectronConfig = field(default_factory=ElectronConfig)
    muon: MuonConfig = field(default_factory=MuonConfig)
    tau: TauConfig = field(default_factory=TauConfig)
    jet: JetConfig = field(default_factory=JetConfig)

    n_leptons: int | tuple[int, int | str] | None = None

    def __str__(self) -> str:
        return yaml.dump(self.to_dict(), default_flow_style=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "electron": self.electron.__dict__,
            "muon": self.muon.__dict__,
            "tau": self.tau.__dict__,
            "jet": self.jet.__dict__,
            "n_leptons": self.n_leptons,
        }


@dataclass
class AnalysisConfig:
    common: CommonConfig = field(default_factory=CommonConfig)
    dataloader: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    systematics: SystematicsConfig = field(default_factory=SystematicsConfig)

    regions: dict[str, RegionConfig] = field(default_factory=dict)

    def __str__(self) -> str:
        output = ["Analysis Configuration", "=" * 50, ""]
        output.append(f"Common: save_path={self.common.save_path}")
        output.append(
            f"DataLoader: step_size={self.dataloader.step_size}, "
            f"key={self.dataloader.key}, "
            f"num_workers={self.dataloader.num_workers}"
        )
        output.append(f"\nRegions ({len(self.regions)}):")
        for region_name in self.regions:
            output.append(f"  - {region_name}")
        return "\n".join(output)

    def __repr__(self):
        return f"AnalysisConfig(regions={list(self.regions.keys())})"

    def __getattr__(self, name: str) -> RegionConfig:
        if name in self.regions:
            return self.regions[name]
        raise AttributeError(f"'AnalysisConfig' object has no attribute '{name}'")


class AnalysisConfigBuilder:
    def __init__(self, config_path: str | None = None):
        if config_path is None:
            config_path = os.environ.get("COLUMNAR_CONFIG_PATH", "analysis_config.yaml")

        self.config_path = config_path

    def _load_yaml(self) -> dict[str, Any]:
        with open(self.config_path) as f:
            raw_config = yaml.safe_load(f)
        return raw_config

    def _normalize_count(self, value: Any) -> int | tuple[int, int | str] | None:
        if value is None:
            return None
        elif isinstance(value, int):
            return value
        elif isinstance(value, list):
            if len(value) != 2:
                raise ValueError(f"Count range must have exactly two elements [min, max], got {value}")
            else:
                return (value[0], value[1])
        else:
            raise ValueError(f"Invalid count specification: {value}")

    def _check_valid_keys(self, config_dict: dict[str, Any], check_obj: Any) -> None:
        allowed_keys = set(check_obj.__dataclass_fields__.keys())
        for key in config_dict.keys():
            if key not in allowed_keys:
                raise ValueError(f"Invalid key in config: {key}. Allowed keys are: {allowed_keys}")

    def _build_common_config(self, raw_config: dict[str, Any]) -> CommonConfig:
        common_dict = raw_config.get("common", raw_config.get("common_config"))

        if common_dict is None:
            raise ValueError("Common configuration not found in config file!")

        self._check_valid_keys(common_dict, CommonConfig)

        return CommonConfig(
            save_path=common_dict.get("save_path", "."),
            cut_flow=common_dict.get("cut_flow", False),
            disable_progress_bar=common_dict.get("disable_progress_bar", False),
            truth_mctc=common_dict.get("truth_mctc", True),
        )

    def _build_dataloader_config(self, raw_config: dict[str, Any]) -> DataLoaderConfig:
        dataloader_dict = raw_config.get("dataloader", raw_config.get("dataloader_config"))

        if dataloader_dict is None:
            raise ValueError("DataLoader configuration not found in config file!")

        if "step_size" not in dataloader_dict:
            raise ValueError("DataLoader config missing required field: 'step_size'")

        if "key" not in dataloader_dict:
            raise ValueError("DataLoader config missing required field: 'key'")

        return DataLoaderConfig(
            step_size=dataloader_dict["step_size"],
            key=dataloader_dict["key"],
            num_workers=dataloader_dict.get("num_workers", 1),
        )

    def _build_systematic_config(self, config_dict: dict[str, Any]) -> SystematicsConfig:
        sys_dct = config_dict.get("systematics", config_dict.get("sys", {}))

        self._check_valid_keys(sys_dct, SystematicsConfig)

        return SystematicsConfig(
            nominal_only=sys_dct.get("nominal_only", True),
            filter_variations=sys_dct.get("filter_variations", []),
        )

    def _build_electron_config(self, config_dict: dict[str, Any]) -> ElectronConfig:
        el_dct = config_dict.get("el", config_dict.get("electron", {}))

        self._check_valid_keys(el_dct, ElectronConfig)

        return ElectronConfig(
            count=self._normalize_count(el_dct.get("count", None)),
            pt_cut=el_dct.get("pt_cut", None),
            select=el_dct.get("select", False),
            prompt_matching=el_dct.get("prompt_matching", False),
            likelihood=el_dct.get("likelihood", ""),
            isolation=el_dct.get("isolation", ""),
        )

    def _build_muon_config(self, config_dict: dict[str, Any]) -> MuonConfig:
        mu_dct = config_dict.get("mu", config_dict.get("muon", {}))

        self._check_valid_keys(mu_dct, MuonConfig)

        return MuonConfig(
            count=self._normalize_count(mu_dct.get("count", None)),
            pt_cut=mu_dct.get("pt_cut", None),
            select=mu_dct.get("select", False),
            prompt_matching=mu_dct.get("prompt_matching", False),
            quality=mu_dct.get("quality", ""),
            isolation=mu_dct.get("isolation", ""),
        )

    def _build_tau_config(self, config_dict: dict[str, Any]) -> TauConfig:
        tau_dct = config_dict.get("tau", {})

        self._check_valid_keys(tau_dct, TauConfig)

        return TauConfig(
            count=self._normalize_count(tau_dct.get("count", None)),
            pt_cut=tau_dct.get("pt_cut", None),
            select=tau_dct.get("select", False),
        )

    def _build_jet_config(self, config_dict: dict[str, Any]) -> JetConfig:
        jet_dct = config_dict.get("jet", {})

        self._check_valid_keys(jet_dct, JetConfig)

        return JetConfig(
            count=self._normalize_count(jet_dct.get("count", None)),
            pt_cut=jet_dct.get("pt_cut", None),
            select=jet_dct.get("select", False),
            bjet_veto=jet_dct.get("bjet_veto", False),
        )

    def _build_region(self, name: str, analysis_dct: dict[str, Any]) -> RegionConfig:
        return RegionConfig(
            name=name,
            electron=self._build_electron_config(analysis_dct),
            muon=self._build_muon_config(analysis_dct),
            tau=self._build_tau_config(analysis_dct),
            jet=self._build_jet_config(analysis_dct),
            n_leptons=analysis_dct.get("n_leptons"),
        )

    def _build_regions(self, raw_config: dict[str, Any]) -> dict[str, RegionConfig]:
        regions: dict[str, RegionConfig] = {}

        for config_key in raw_config.keys():
            if config_key.endswith("_region"):
                region_name = config_key[:-7]
                regions[region_name] = self._build_region(region_name, raw_config[config_key])

        if not regions:
            logging.warning("No regions found in the configuration!")

        return regions

    def build(self) -> AnalysisConfig:
        raw_config = self._load_yaml()

        common_config = self._build_common_config(raw_config)
        dataloader_config = self._build_dataloader_config(raw_config)
        systematics_config = self._build_systematic_config(raw_config)
        regions = self._build_regions(raw_config)

        return AnalysisConfig(
            common=common_config,
            dataloader=dataloader_config,
            systematics=systematics_config,
            regions=regions,
        )
