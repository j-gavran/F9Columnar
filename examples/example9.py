"""Example 9: Rucio ntuples and batch processing on the Vega HPC with aCT

This example shows the grid round trip of a real analysis: the ntuples live on the grid as
Rucio datasets, batch jobs process them on the Vega HPC through aCT, and the processed
ntuples come back as merged local ROOT files.

Unlike examples 1-8 this example does not run on the dummy data. It needs a grid proxy, the
Rucio and aCT clients (`setupATLAS`, `lsetup rucio`, `act`) and a dCache account. Without
them the default stage still writes the config file, so the full workflow can be read and
adapted. Edit the `EDIT ME` fields of the config before real use.

Each ntuple production registers two Rucio datasets per sample: a `*_tree` dataset with the
large ntuple files and a `*_hist` dataset with small metadata files. A metadata file holds
the CutBookkeeper sum of weights and the event count of one ntuple file. The analysis only
downloads the metadata, the ntuples stay on the grid.

The processors of this example show the submit-relevant patterns:

- `decorate_branches` declares the branches of a processor. The collected branches build
  the read filter, so a job reads only the declared branches.
- `AnalysisVariableSelector` zips the selected variables into `self.arrays` and returns no
  arrays. The `RootWriterPostprocessor` reads this leaf node (`save_node`) and writes the
  events to ROOT files, split by `events_per_file`.

"""

import argparse
import logging
import os
import shutil
from typing import Any

import awkward as ak
from f9columnar.analysis.analysis_builder import PhysicsAnalysis
from f9columnar.analysis.config.analysis_config import AnalysisConfigBuilder
from f9columnar.analysis.processors_collection import decorate_branches
from f9columnar.analysis.rucio import RucioHandler
from f9columnar.pipeline.processors import Processor
from f9columnar.submit.act_driver import ActDriver
from f9columnar.submit.act_merger import ActMerger
from f9columnar.utils.loggers import setup_logger

# setup library default logger
setup_logger(min_level="info")

data_path = os.path.join(os.path.dirname(__file__), "data")
config_path = os.path.join(data_path, "example9_config.yaml")

# the directory with the cross section JSON files (`xsec_Run2.json`, `xsec_Run3.json`),
# a copy of `SeeSawColumnar/xsec` that maps a DSID to its effective cross section in pb
xsec_path = os.path.join(data_path, "xsec")

# the config template, the layout follows the real configs in `SeeSawColumnar/config`.
# YAML anchors (&name) define a value once, aliases (*name) reuse it
CONFIG_TEMPLATE = """# Example 9 analysis configuration.
# EDIT ME: replace <rucio_user>, <production>, <test file> and <dcache_user> before use.

results_path: &results_path {base}/results
data_path: &data_path {base}/rucio_data
metadata_path: &metadata_path {base}/metadata
submit_dir: &submit_dir {base}/submit
ntuple_location: &ntuple_location {base}/test_ntuples
root_output_path: &root_output_path {base}/results/root_files

common:
  results_path: *results_path
  data_path: *data_path      # the RucioDB dataframe and the samples configs go here
  metadata_path: *metadata_path  # the mirror of the Rucio `*_hist` metadata datasets
  cut_flow: true

# filters on the RucioDB dataframe: which years, MC campaigns and samples to process
samples:
  years:
    - 15
    - 16
  campaigns:
    - MC20a
  datasets:
    - Zjets
    - ttbar_inclusive_sliced

dataloader:
  step_size: 65536
  key: physics               # the tree name of the ntuples
  num_workers: 0

systematics:
  nominal_only: true

submit:
  local_run: true            # true: run in this process, false: prepare the batch jobs
  job_name: example9
  submit_dir: *submit_dir    # the xrsl jobs, pickled datasets and outputs go here
  ntuple_location: *ntuple_location  # local test ntuples, `rucio` is forced for batch
  events_per_job: 5.0e+5     # split every sample into jobs of this many events

  # the Rucio scope of the production, a comma separates several scopes
  dataset_scope: user.<rucio_user>:user.<rucio_user>.<production>
  # a few files for the local run, downloaded by the `inputs` stage
  test_files:
    - user.<rucio_user>.<test file>.tree.root

  act_config:
    dcache_user: <dcache_user>  # dCache user for the shared job inputs
    clusters:                # the ARC endpoints of the Vega HPC
      - vega01
      - vega02
    cpu_time: 20             # minutes
    wall_time: 20
    memory: 2000             # MB per job
    thread_count: 1
    max_resub: 3             # resubmit a failed job at most this many times
    refresh_time: 10         # seconds between act stat polls

# the processor graph: one selection chain, one write chain and a postprocessor
selection_graph:
  chain:
    - CheckpointProcessor
    - SelectLeptons
  CheckpointProcessor:
    name: input
  SelectLeptons:
    pt_cut: 30.0

write_graph:
  chain:
    - AnalysisVariableSelector
  AnalysisVariableSelector:
    variables:
      - el_pt
      - el_eta
      - el_phi
      - mu_pt
      - mu_eta
      - mu_phi
      - weight_final

analysis_graph:
  RootWriterPostprocessor:
    output_files_path: *root_output_path
    events_per_file: 5.0e+5
    save_node: analysisVariableSelector__write_graph  # the leaf node with the arrays
    tree_name: physics
    compression_level: 4

  connect:
    selection_graph:
      - write_graph
    postprocessors:
      - RootWriterPostprocessor
"""


@decorate_branches(
    ("el_pt_NOSYS", "el_pt"),
    ("mu_pt_NOSYS", "mu_pt"),
    "el_eta",
    "el_phi",
    "mu_eta",
    "mu_phi",
)
class SelectLeptons(Processor):
    """Keep leptons above a pT threshold and events with at least two of them."""

    el_pt: str
    mu_pt: str
    el_eta: str
    el_phi: str
    mu_eta: str
    mu_phi: str

    def __init__(self, pt_cut: float, name: str = "selectLeptons") -> None:
        super().__init__(name)
        self.pt_cut = pt_cut * 1.0e3  # GeV to MeV

    def run(self, arrays: ak.Array) -> dict[str, Any]:
        el_mask = arrays[self.el_pt] > self.pt_cut
        for field in [self.el_pt, self.el_eta, self.el_phi]:
            arrays[field] = arrays[field][el_mask]

        mu_mask = arrays[self.mu_pt] > self.pt_cut
        for field in [self.mu_pt, self.mu_eta, self.mu_phi]:
            arrays[field] = arrays[field][mu_mask]

        keep = (ak.num(arrays[self.el_pt]) + ak.num(arrays[self.mu_pt])) >= 2
        arrays = arrays[keep]

        return {"arrays": arrays}


class AnalysisVariableSelector(Processor):
    """Zip the output variables into `self.arrays` for the ROOT writer."""

    def __init__(self, variables: list[str], prefix: str = "") -> None:
        super().__init__(name=f"{prefix}analysisVariableSelector")
        self.variables = variables

    def run(self, arrays: ak.Array) -> dict[str, Any]:
        fields = set(arrays.fields)

        sel_vars: dict[str, ak.Array] = {}
        for var in self.variables:
            if var in fields:
                key = var
            elif f"{var}_NOSYS" in fields:
                key = f"{var}_NOSYS"
            else:
                continue

            sel_vars[var] = arrays[key]

        self.arrays = ak.zip(sel_vars, depth_limit=1)

        # the leaf keeps the arrays, nothing flows further
        return {"arrays": None}


def require_command(*commands: str) -> None:
    """Fail early with a clear message when a grid command is not available."""
    for command in commands:
        if shutil.which(command) is None:
            raise RuntimeError(
                f"Command {command!r} not found! This stage needs the grid environment: "
                "`setupATLAS`, `lsetup rucio` (and a voms proxy), the aCT client and `arccp`."
            )


def stage_config() -> None:
    """Write the analysis config YAML and log the workflow."""
    base = os.path.join(data_path, "example9")
    os.makedirs(base, exist_ok=True)

    with open(config_path, "w") as f:
        f.write(CONFIG_TEMPLATE.format(base=base))

    logging.info(f"Wrote the analysis config to {config_path}.")
    logging.info("Edit the EDIT ME fields, then run the stages in order:")
    logging.info("1. `python example9.py inputs` - mirror the Rucio metadata and get the test files.")
    logging.info("2. `python example9.py run` - local run over the test files (submit.local_run: true).")
    logging.info("3. `python example9.py run` - with submit.local_run: false, prepare the batch jobs.")
    logging.info("4. `python example9.py submit` - drive the aCT jobs on Vega and merge the outputs.")


def stage_inputs() -> None:
    """Mirror the Rucio metadata and download the test files.

    The same flow as `python -m f9columnar.analysis.rucio.prepare_inputs -c <config> -m -t`.
    """
    require_command("rucio")

    analysis_config = AnalysisConfigBuilder(config_path).build()

    dataset_scope = analysis_config.submit.dataset_scope
    if dataset_scope is None:
        raise ValueError("submit.dataset_scope is not set in the config!")

    scopes = []
    for scope in dataset_scope.split(","):
        scopes.append(scope.strip())

    handlers = []
    for scope in scopes:
        handler = RucioHandler(
            data_path=analysis_config.common.data_path,
            metadata_path=analysis_config.common.metadata_path,
            dataset_scope=scope,
        )
        handlers.append(handler)

    # download the small `*_hist` metadata datasets of every scope
    for handler in handlers:
        handler.get_hists(overwrite=True)

    # read the event count of every ntuple file from the metadata
    handlers[0].get_events_per_file()

    # a few real ntuple files for the local run
    test_files = analysis_config.submit.test_files
    if test_files:
        logging.info(f"Downloading {len(test_files)} test files to {analysis_config.submit.ntuple_location}.")
        handlers[0].download_from_file_list(list(test_files), files_path=analysis_config.submit.ntuple_location)


def stage_run() -> None:
    """Build the `PhysicsAnalysis` and run it."""
    analysis = PhysicsAnalysis(config_path, xsec_path)
    analysis.build(extra_processors=[SelectLeptons, AnalysisVariableSelector])

    if analysis.analysis_config is not None and not analysis.analysis_config.submit.local_run:
        require_command("arccp")

    analysis.initialize()
    analysis.run()


def stage_submit() -> None:
    """Drive the prepared aCT jobs and merge the outputs.

    The same flow as `python -m f9columnar.submit.act_submit -c <config>`.
    """
    require_command("act")

    analysis_config = AnalysisConfigBuilder(config_path).build()

    job_name = analysis_config.submit.job_name
    act_config = analysis_config.submit.act_config

    # submit, poll, resubmit and download until every job is back
    driver = ActDriver(
        analysis_config.submit.submit_dir,
        job_name,
        cluster_names=act_config.clusters,
        max_resub=act_config.max_resub,
        refresh_time=act_config.refresh_time,
    )
    finished = driver.run()

    if finished is None:
        logging.warning("Some jobs did not finish, merging the downloaded outputs anyway.")

    # merge histograms and cut flows per process, group the written ROOT files
    merger = ActMerger(job_name=job_name, submit_dir=analysis_config.submit.submit_dir)
    merger.merge()

    merged_path = os.path.join(analysis_config.submit.submit_dir, job_name, "merged")
    logging.info(f"Done! The merged outputs and processed ntuples are in {merged_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rucio inputs and aCT batch processing on the Vega HPC.")
    parser.add_argument(
        "stage",
        nargs="?",
        default="config",
        choices=["config", "inputs", "run", "submit"],
        help="Workflow stage to run, `config` writes the YAML config.",
    )
    args = parser.parse_args()

    if args.stage != "config" and not os.path.exists(config_path):
        raise FileNotFoundError(f"No config at {config_path}, run `python example9.py config` first!")

    if args.stage == "config":
        stage_config()
    elif args.stage == "inputs":
        stage_inputs()
    elif args.stage == "run":
        stage_run()
    elif args.stage == "submit":
        stage_submit()
