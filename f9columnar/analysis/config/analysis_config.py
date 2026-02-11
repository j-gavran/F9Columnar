import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Any

import yaml

from f9columnar.analysis.utils import VALID_VARIATIONS
from f9columnar.submit.act_driver import ACT_CLUSTERS


@dataclass
class BaseConfig:
    @classmethod
    def required(self) -> set[str]:
        return set()

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items()}


@dataclass
class CommonConfig(BaseConfig):
    results_path: str = ""
    data_path: str = ""
    cut_flow: bool = False
    no_plot_cut_flow: bool = False
    disable_progress_bar: bool = False
    root_files: dict[str, list[str]] = field(default_factory=dict)
    truth_mctc: bool = True
    truth_mctc_charge_flip_fallback: bool = False
    truth_mode: str = "Nominal"

    @classmethod
    def required(self) -> set[str]:
        return {"results_path", "data_path"}

    def __post_init__(self) -> None:
        os.makedirs(self.results_path, exist_ok=True)
        os.makedirs(self.data_path, exist_ok=True)


@dataclass
class SamplesConfig(BaseConfig):
    years: list[int] = field(default_factory=list)
    campaigns: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    dsids: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.datasets = [str(ds) for ds in self.datasets]


@dataclass
class DataLoaderConfig(BaseConfig):
    step_size: int = -1
    key: str = ""
    num_workers: int = 1

    @classmethod
    def required(self) -> set[str]:
        return {"step_size", "key"}


@dataclass
class ActConfig(BaseConfig):
    clusters: list[str] = field(default_factory=list)
    dcache_user: str = ""
    cpu_time: int = 30
    wall_time: int = 30
    memory: int = 2000
    thread_count: int = 1
    max_resub: int = 3
    refresh_time: int = 5

    def __post_init__(self) -> None:
        for cluster in self.clusters:
            if cluster not in ACT_CLUSTERS:
                raise ValueError(f"Invalid aCT cluster name: {cluster}. Must be one of {list(ACT_CLUSTERS.keys())}!")

    @property
    def job_spec(self) -> dict[str, Any]:
        return {
            "cpu_time": self.cpu_time,
            "wall_time": self.wall_time,
            "memory": self.memory,
            "thread_count": self.thread_count,
        }


@dataclass
class SubmitConfig(BaseConfig):
    local_run: bool = True
    job_name: str = ""
    submit_dir: str = ""
    test_files: list[str] = field(default_factory=list)
    dataset_scope: str | None = None
    ntuple_location: str | None = None
    force_rucio_db_refresh: bool = False
    max_root_files: int | None = None
    events_per_job: int | None = None
    act_config: ActConfig = field(default_factory=ActConfig)
    disable: bool = True

    def __post_init__(self) -> None:
        if not self.local_run and not self.disable:
            logging.info("Running in submit mode, setting Ntuple location to 'rucio'.")
            self.ntuple_location = "rucio"

            if self.job_name == "":
                raise ValueError("Job name must be specified when running in submit mode!")

            if self.submit_dir == "":
                raise ValueError("Submit directory must be specified when running in submit mode!")

            if self.act_config.dcache_user == "":
                raise ValueError("dcache_user must be specified in act_config when running in submit mode!")

        if self.ntuple_location is not None and self.ntuple_location != "rucio":
            os.makedirs(self.ntuple_location, exist_ok=True)


@dataclass
class ElectronConfig(BaseConfig):
    count: int | tuple[int, int | str] | None = None
    pt_cut: float | None = None
    select: bool = True
    charge_flip: bool = False
    likelihood: str = ""
    isolation: str = ""

    @classmethod
    def required(self) -> set[str]:
        return {"likelihood", "isolation"}

    def __post_init__(self) -> None:
        if self.pt_cut is not None:
            self.pt_cut = self.pt_cut * 1000.0

        if len(self.likelihood) == 0:
            logging.warning("Electron likelihood working point not specified!")

        if len(self.isolation) == 0:
            logging.warning("Electron isolation working point not specified!")


@dataclass
class MuonConfig(BaseConfig):
    count: int | tuple[int, int | str] | None = None
    pt_cut: float | None = None
    select: bool = True
    quality: str = ""
    isolation: str = ""
    high_pt_threshold: float | None = None

    @classmethod
    def required(self) -> set[str]:
        return {"quality", "isolation"}

    def __post_init__(self) -> None:
        if self.pt_cut is not None:
            self.pt_cut = self.pt_cut * 1000.0

        if self.high_pt_threshold is not None:
            self.high_pt_threshold = self.high_pt_threshold * 1000.0

        if len(self.quality) == 0:
            logging.warning("Muon quality working point not specified!")

        if len(self.isolation) == 0:
            logging.warning("Muon isolation working point not specified!")

    @property
    def use_high_pt_muons(self) -> bool:
        return self.quality == "HighPt" or self.high_pt_threshold is not None


@dataclass
class TauConfig(BaseConfig):
    count: int | tuple[int, int | str] | None = None
    pt_cut: float | None = None
    select: bool = True

    def __post_init__(self) -> None:
        if self.pt_cut is not None:
            self.pt_cut = self.pt_cut * 1000.0


@dataclass
class JetConfig(BaseConfig):
    count: int | tuple[int, int | str] | None = None
    pt_cut: float | None = None
    select: bool = True
    bjet_veto: bool = False
    cjet_veto: bool = False
    enable_fjvt: bool = False
    forward_jets: bool = False

    def __post_init__(self) -> None:
        if self.pt_cut is not None:
            self.pt_cut = self.pt_cut * 1000.0


@dataclass
class SystematicsConfig(BaseConfig):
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
    samples: SamplesConfig = field(default_factory=SamplesConfig)
    dataloader: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    submit: SubmitConfig = field(default_factory=SubmitConfig)
    systematics: SystematicsConfig = field(default_factory=SystematicsConfig)

    regions: dict[str, RegionConfig] = field(default_factory=dict)

    def __str__(self) -> str:
        output = ["Analysis Configuration", "=" * 50, ""]
        output.append(f"Common: results_path={self.common.results_path}")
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
            config_path = os.environ.get("COLUMNAR_CONFIG_PATH", None)
            if config_path is None:
                raise ValueError("No configuration path provided and COLUMNAR_CONFIG_PATH is not set!")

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

    def _check_valid_keys(self, config_dict: dict[str, Any], check_conf: type[BaseConfig]) -> None:
        allowed_keys = set(check_conf.__dataclass_fields__.keys())
        for key in config_dict.keys():
            if key not in allowed_keys:
                raise ValueError(f"Invalid key in config: {key}. Allowed keys are: {allowed_keys}.")

    def _report_missing_keys(self, config_dict: dict[str, Any], check_conf: type[BaseConfig]) -> None:
        for key in check_conf.required():
            if key not in config_dict:
                raise ValueError(f"Missing required key in config: {key} for {check_conf.__name__}!")

    def _check_config(self, config_dict: dict[str, Any], check_conf: type[BaseConfig]) -> None:
        self._check_valid_keys(config_dict, check_conf)
        self._report_missing_keys(config_dict, check_conf)

    def _build_common_config(self, raw_config: dict[str, Any]) -> CommonConfig:
        common_dct = raw_config.get("common", raw_config.get("common_config"))

        if common_dct is None:
            raise ValueError("Common configuration not found in config file!")

        self._check_config(common_dct, CommonConfig)

        return CommonConfig(
            results_path=common_dct["results_path"],
            data_path=common_dct["data_path"],
            cut_flow=common_dct.get("cut_flow", False),
            no_plot_cut_flow=common_dct.get("no_plot_cut_flow", False),
            disable_progress_bar=common_dct.get("disable_progress_bar", False),
            root_files=common_dct.get("root_files", {}),
            truth_mctc=common_dct.get("truth_mctc", True),
            truth_mctc_charge_flip_fallback=common_dct.get("truth_mctc_charge_flip_fallback", False),
            truth_mode=common_dct.get("truth_mode", "Nominal"),
        )

    def _build_samples_config(self, raw_config: dict[str, Any]) -> SamplesConfig:
        samples_dct = raw_config.get("samples", raw_config.get("samples_config", {}))

        self._check_config(samples_dct, SamplesConfig)

        return SamplesConfig(
            years=samples_dct.get("years", []),
            campaigns=samples_dct.get("campaigns", []),
            datasets=samples_dct.get("datasets", []),
            dsids=samples_dct.get("dsids", []),
        )

    def _build_dataloader_config(self, raw_config: dict[str, Any]) -> DataLoaderConfig:
        dataloader_dct = raw_config.get("dataloader", raw_config.get("dataloader_config"))

        if dataloader_dct is None:
            raise ValueError("DataLoader configuration not found in config file!")

        return DataLoaderConfig(
            step_size=dataloader_dct["step_size"],
            key=dataloader_dct["key"],
            num_workers=dataloader_dct.get("num_workers", 1),
        )

    def _build_submit_config(self, raw_config: dict[str, Any]) -> SubmitConfig:
        submit_dct = raw_config.get("submit", raw_config.get("submit_config", {}))

        if len(submit_dct) == 0:
            return SubmitConfig()

        self._check_config(submit_dct, SubmitConfig)

        if "act" in submit_dct or "act_config" in submit_dct:
            act_dct = submit_dct.get("act", submit_dct.get("act_config", {}))
            submit_dct["act_config"] = ActConfig(
                clusters=act_dct.get("clusters", list(ACT_CLUSTERS.keys())),
                dcache_user=act_dct.get("dcache_user", ""),
                cpu_time=act_dct.get("cpu_time", 30),
                wall_time=act_dct.get("wall_time", 30),
                memory=act_dct.get("memory", 2000),
                thread_count=act_dct.get("thread_count", 1),
                max_resub=act_dct.get("max_resub", 3),
                refresh_time=act_dct.get("refresh_time", 5),
            )

        events_per_job = submit_dct.get("events_per_job", None)
        if events_per_job is not None:
            events_per_job = int(events_per_job)

        return SubmitConfig(
            local_run=submit_dct.get("local_run", True),
            job_name=submit_dct.get("job_name", ""),
            submit_dir=submit_dct.get("submit_dir", ""),
            test_files=submit_dct.get("test_files", []),
            dataset_scope=submit_dct.get("dataset_scope", None),
            ntuple_location=submit_dct.get("ntuple_location", None),
            force_rucio_db_refresh=submit_dct.get("force_rucio_db_refresh", False),
            max_root_files=submit_dct.get("max_root_files", None),
            events_per_job=events_per_job,
            act_config=submit_dct.get("act_config", ActConfig()),
            disable=submit_dct.get("disable", False),
        )

    def _build_systematic_config(self, config_dict: dict[str, Any]) -> SystematicsConfig:
        sys_dct = config_dict.get("systematics", config_dict.get("sys", {}))

        self._check_config(sys_dct, SystematicsConfig)

        return SystematicsConfig(
            nominal_only=sys_dct.get("nominal_only", True),
            filter_variations=sys_dct.get("filter_variations", []),
        )

    def _build_electron_config(self, config_dict: dict[str, Any]) -> ElectronConfig:
        el_dct = config_dict.get("el", config_dict.get("electron", {}))

        if len(el_dct) == 0:
            return ElectronConfig()

        self._check_config(el_dct, ElectronConfig)

        return ElectronConfig(
            count=self._normalize_count(el_dct.get("count", None)),
            pt_cut=el_dct.get("pt_cut", None),
            select=el_dct.get("select", False),
            charge_flip=el_dct.get("charge_flip", False),
            likelihood=el_dct.get("likelihood", ""),
            isolation=el_dct.get("isolation", ""),
        )

    def _build_muon_config(self, config_dict: dict[str, Any]) -> MuonConfig:
        mu_dct = config_dict.get("mu", config_dict.get("muon", {}))

        if len(mu_dct) == 0:
            return MuonConfig()

        self._check_config(mu_dct, MuonConfig)

        return MuonConfig(
            count=self._normalize_count(mu_dct.get("count", None)),
            pt_cut=mu_dct.get("pt_cut", None),
            select=mu_dct.get("select", False),
            quality=mu_dct.get("quality", ""),
            isolation=mu_dct.get("isolation", ""),
            high_pt_threshold=mu_dct.get("high_pt_threshold", None),
        )

    def _build_tau_config(self, config_dict: dict[str, Any]) -> TauConfig:
        tau_dct = config_dict.get("tau", {})

        self._check_config(tau_dct, TauConfig)

        return TauConfig(
            count=self._normalize_count(tau_dct.get("count", None)),
            pt_cut=tau_dct.get("pt_cut", None),
            select=tau_dct.get("select", False),
        )

    def _build_jet_config(self, config_dict: dict[str, Any]) -> JetConfig:
        jet_dct = config_dict.get("jet", {})

        self._check_config(jet_dct, JetConfig)

        return JetConfig(
            count=self._normalize_count(jet_dct.get("count", None)),
            pt_cut=jet_dct.get("pt_cut", None),
            select=jet_dct.get("select", False),
            bjet_veto=jet_dct.get("bjet_veto", False),
            cjet_veto=jet_dct.get("cjet_veto", False),
            enable_fjvt=jet_dct.get("enable_fjvt", False),
            forward_jets=jet_dct.get("forward_jets", False),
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
        samples_config = self._build_samples_config(raw_config)
        dataloader_config = self._build_dataloader_config(raw_config)
        systematics_config = self._build_systematic_config(raw_config)
        submit_config = self._build_submit_config(raw_config)
        regions_config = self._build_regions(raw_config)

        if not submit_config.local_run and not submit_config.disable:
            num_workers = submit_config.act_config.thread_count
            dataloader_config.num_workers = num_workers if num_workers > 1 else 0

        return AnalysisConfig(
            common=common_config,
            samples=samples_config,
            dataloader=dataloader_config,
            systematics=systematics_config,
            submit=submit_config,
            regions=regions_config,
        )
