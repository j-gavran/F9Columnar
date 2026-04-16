# F9 Columnar

<div align="center">

[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![python](https://img.shields.io/badge/-Python_3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/-PyTorch_2.9+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](./LICENSE)
[![pytorch](https://img.shields.io/pypi/v/f9columnar)](https://pypi.org/project/f9columnar/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19312298.svg)](https://doi.org/10.5281/zenodo.19312298)

</div>

A PyTorch-based library for processing ROOT and HDF5 event data in high energy physics.

### Project description

F9Columnar is a Python library designed to streamline the processing of physics datasets from ROOT and HDF5 files for machine learning applications. Built on top of PyTorch, Uproot and Awkward Array, it provides a modular framework for efficient data loading, transformation, and analysis in high-energy physics research.

The library bridges the gap between traditional high-energy physics data formats (ROOT) and modern machine learning workflows. It enables physicists and data scientists to:

- Process ROOT and HDF5 datasets using PyTorch DataLoaders
- Apply event selections, calculate variables, and create histograms
- Convert ROOT data to HDF5 format for ML training

Check out the [PyHEP 2025 talk](https://indico.cern.ch/event/1566263/timetable/?view=standard#14-from-root-to-pytorch-seamle) for a good overview of what the library can do.

##  Setup

The library comes without any PyTorch dependencies by default to allow flexible installations. You can install it with or without PyTorch GPU support depending on your needs.

### Install with PyTorch for GPU

```shell
pip install f9columnar
pip install torch
```

### Install with PyTorch for CPU

```shell
pip install f9columnar
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Library overview

- [Aim of the library](#aim-of-the-library)
- [Getting started](#getting-started)
- [Basic data loading](#basic-data-loading)
- [Using processors and histogramming](#using-processors-and-histogramming)
- [Converting ROOT to HDF5](#converting-root-to-hdf5)
- [Feature scaling](#feature-scaling)
- [HDF5 ML DataLoader](#hdf5-ml-dataloader)

### Aim of the library

The main goal of this library is to provide a simple and efficient way to process large ROOT and HDF5 datasets using PyTorch DataLoaders. The library is designed to be modular and extensible, allowing users to easily add new processors and functionality as needed. A common workflow is illustrated in the diagram below:

<div align="center">

![F9Columnar](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/raw/main/docs/f9columnar_flow.svg)

</div>

### Getting started

To illustrate the basic usage of the library, we need some ROOT files. We can create artificial ROOT files using the `AwkwardEventGenerator` utility. This utility allows us to define flat and jagged branches with different distributions.
Let's create some artificial ROOT files with 100,000 events, containing electrons and muons with transverse momentum (pt), pseudorapidity (eta), and azimuthal angle (phi) distributions, and a flat weight distribution.

```python
from f9columnar.utils.ak_events import AwkwardEventGenerator

gen = AwkwardEventGenerator(n_events=100000, min_particles=0, max_particles=5)

flat_spec = {"weight": {"dist_type": "normal", "params": {"mean": 1.0, "stddev": 0.1}}}

jagged_spec = {
    "el": {
        "pt": {"dist_type": "pt", "params": {"pt_min": 2.0e4, "pt_max": 3.0e5, "n": 5.0}},
        "eta": {"dist_type": "eta", "params": {}},
        "phi": {"dist_type": "phi", "params": {}},
    },
    "mu": {
        "pt": {"dist_type": "pt", "params": {"pt_min": 2.0e4, "pt_max": 5.0e5, "n": 5.0}},
        "eta": {"dist_type": "eta", "params": {}},
        "phi": {"dist_type": "phi", "params": {}},
    },
}

arrays = gen.from_spec_to_dict(flat_spec=flat_spec, jagged_spec=jagged_spec)
gen.to_root(arrays, file_path="data/simpleNTuple.root", tree_name="physics", n_splits=5)
```

This will create 5 ROOT files named `simpleNTuple_part<idx>.root` each having 20,000 events in the `data/` directory with artificial event data. We can now use the library to load and process this test data.

### Basic data loading

The most basic usage of the library is to load data from ROOT files using the `get_root_dataloader` function. This function returns a PyTorch DataLoader that yields batches of events as Awkward arrays.

```python
import glob

from f9columnar.root_dataloader import get_root_dataloader

def filter_branch(branch: str) -> bool:
    # select only these two branches
    return branch == "el_pt" or branch == "mu_pt"

# root_dataloader is an instance of a torch DataLoader that uses an IterableDataset
root_dataloader, total, _ = get_root_dataloader(
    name="awkwardEvents",  # name identifier
    files=glob.glob("data/simpleNTuple_part*.root"),  # root files
    key="physics",  # root file tree name
    step_size=1024,  # number of events per array batch to read into memory
    num_workers=0,  # number of workers for parallel processing (single threaded if 0)
    processors=None,  # arbitrary calculations on arrays
    filter_name=filter_branch,  # filter branches
)

# loop over batches of events from .root file(s), each batch is an awkward array
for events in root_dataloader:
    arrays, reports = events  # reports includes useful information about the batch
    el_pt, mu_pt = arrays["el_pt"], arrays["mu_pt"]  # awkward arrays of electron and muon pT
    # ... do something with the arrays
```

### Using processors and histogramming

The following example demonstrates how to define variables, apply a cut, and create a histogram using processors.

Calculations on arrays within worker processes can be performed using a `Processor`. Multiple processors can be linked together in a `ProcessorsGraph`, forming a directed acyclic graph (DAG). These processors are applied to arrays in the sequence determined by the DAG's topological order.

Each worker executes the same processor graph on batches of event data and returns the results to the event loop once processing is complete.

Lets make a simple analysis that performs a pT cut on leptons, selects a leading lepton (highest pT), and creates a histogram of the leading lepton pT.

First, we define the processors:

```python
import awkward as ak

from f9columnar.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.processors_collection import decorate_branches

@decorate_branches("el_pt", "el_eta", "el_phi", "mu_pt", "mu_eta", "mu_phi", "weight")
class CutLeptons(Processor):
    def __init__(self, name: str, pt_cut: float) -> None:
        super().__init__(name)
        self.pt_cut = pt_cut

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        # apply pt cut particle mask on electrons and muons
        mask_el, mask_mu = arrays["el_pt"] > self.pt_cut, arrays["mu_pt"] > self.pt_cut

        # mask arrays to keep only leptons passing the pt cut
        for field in ["el_pt", "el_eta", "el_phi"]:
            arrays[field] = arrays[field][mask_el]

        for field in ["mu_pt", "mu_eta", "mu_phi"]:
            arrays[field] = arrays[field][mask_mu]

        # return must be a dictionary with key name for the argument of the next processor
        return {"arrays": arrays}

class LeadingLeptons(Processor):
    def __init__(self, name: str) -> None:
        super().__init__(name)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        # get leading electron (highest pt)
        el_pt_argmax = ak.argmax(arrays["el_pt"], axis=1, keepdims=True)
        for field in ["el_pt", "el_eta", "el_phi"]:
            arrays[field] = arrays[field][el_pt_argmax]
            arrays[field] = ak.drop_none(arrays[field])

        # get leading muon (highest pt)
        mu_pt_argmax = ak.argmax(arrays["mu_pt"], axis=1, keepdims=True)
        for field in ["mu_pt", "mu_eta", "mu_phi"]:
            arrays[field] = arrays[field][mu_pt_argmax]
            arrays[field] = ak.drop_none(arrays[field])

        return {"arrays": arrays}
```

The `decorate_branches` decorator is used to specify the branches that the processor depends on. This allows the dataloader to only load the necessary branches from the ROOT files.

Making a histogram processor is also straightforward:

```python
from f9columnar.histograms import HistogramProcessor

class LeadingLeptonHistogram(HistogramProcessor):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.make_hist1d("leading_el_pt", 50, 20.0, 300.0)  # num. bins, min, max
        self.make_hist1d("leading_mu_pt", 50, 20.0, 500.0)  # num. bins, min, max

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        # fill histogram with leading lepton pT in GeV
        leading_el_pt, leading_mu_pt = arrays["el_pt"] / 1e3, arrays["mu_pt"] / 1e3

        non_empty_el = ak.num(leading_el_pt) > 0
        leading_el_pt = ak.firsts(leading_el_pt[non_empty_el])
        el_weight = arrays["weight"][non_empty_el]

        # fill electron histogram with pt and weights
        self.fill_hist1d("leading_el_pt", leading_el_pt, el_weight)

        non_empty_mu = ak.num(leading_mu_pt) > 0
        leading_mu_pt = ak.firsts(leading_mu_pt[non_empty_mu])
        mu_weight = arrays["weight"][non_empty_mu]

        # fill muon histogram with pt and weights
        self.fill_hist1d("leading_mu_pt", leading_mu_pt, mu_weight)

        return {"arrays": arrays}
```

We can now build the processor graph from the defined processors:

```python
from f9columnar.processors import CheckpointProcessor, ProcessorsGraph
from f9columnar.processors_collection import ProcessorsCollection

# define a collection of processors for bookkeeping
analysis_collection = ProcessorsCollection("leptonCollection")

# add processors to the collection
analysis_collection += CutLeptons(name="cutLeptons", pt_cut=25.0)  # pt cut at 25 GeV
analysis_collection += LeadingLeptons(name="leadingLeptons")
analysis_collection += LeadingLeptonHistogram(name="leadingLeptonHistogram")

# define the processor graph
analysis_graph = ProcessorsGraph()

# build a linear chain of processors
analysis_graph.add(
    CheckpointProcessor("input"),
    *analysis_collection.as_list(),
    CheckpointProcessor("output"),
)

# if the graph is a linear chain we can use chain() to connect the nodes
# for more complex graphs use connect() method that defines edges explicitly
analysis_graph.chain()

# draw the graph with pygraphviz
analysis_graph.draw("analysis_graph.pdf")
```

We now have a processor graph that can be passed into the `DataLoader` to process events. The graph will be executed in each worker process for each batch of events. Instead of using a simple `get_root_dataloader` function, we can create a `RootPhysicsDataset` and initialize the dataloader with the processor graph:

```python
from f9columnar.dataset_builder import RootPhysicsDataset

# make one or more root datasets as a list of RootPhysicsDataset objects
root_datasets = [
    RootPhysicsDataset(
        name="awkwardEvents",
        root_files=glob.glob("data/simpleNTuple_part*.root"),
        is_data=False,
    )
]

# analysis collection provides the branch name filter automatically
branch_name_filter = analysis_collection.get_branch_name_filter()

# setup dataloader configuration
dataloader_config = {
    "step_size": 1024,
    "key": "physics",
    "num_workers": 0,
    "filter_name": branch_name_filter,
}

# setup and initialize the dataloader for the root dataset
root_datasets[0].setup_dataloader(**dataloader_config)
# runs get_root_dataloader() internally
root_datasets[0].init_dataloader(analysis_graph)
```

We have build a processor graph (the actual calculations) and a dataloader that uses the graph to process events. We can now run the event loop over batches of events:

```python
from f9columnar.run import ColumnarEventLoop

# define the event loop over the root datasets
event_loop = ColumnarEventLoop(
    mc_datasets=root_datasets,
    data_datasets=None,
    cut_flow=False,
    save_path="results/",
)
# run it!
event_loop.run(mc_only=True)
```

That's it! After running the event loop, the histograms will be saved in the `results/` directory as `awkwardEvents_mc_0_hists.p`.

### Converting ROOT to HDF5

The library includes `Hdf5WriterProcessor` - a processor that converts ROOT ntuples into HDF5 files suitable for ML training. It supports both **flat** (event-level) and **jagged** (variable-length, e.g. per-jet) arrays, with two storage modes for jagged data.

#### Storage modes

**Padded mode** (`varlen=False`): jagged arrays are stored as fixed-size 2D arrays `(n_events, max_length)`, with short sequences filled using a configurable `pad_value`.

**Variable-length mode** (`varlen=True`): jagged arrays are flattened into 1D packed arrays, with boundaries tracked by a cumulative-lengths dataset (`culens`). For example, an object group `jets` with `culens = [0, 3, 5]` means event 0 owns jets at indices 0-2 and event 1 owns jets at indices 3-4. This avoids wasting space when sequence lengths vary significantly.

#### Pile-based shuffling

Output is split across multiple HDF5 "pile" files (`p0.hdf5`, `p1.hdf5`, ..., `p{n-1}.hdf5`). During writing, each chunk of events is assigned to a pile either randomly (`pile_assignment="random"`) or in round-robin order (`pile_assignment="deque"`). During reading, piles are loaded independently - the ML dataloader shuffles within each pile, giving efficient pseudo-random access without loading the full dataset into memory.

```
-- writing step --
for batch of events from ROOT file do
    for chunk of size chunk_shape in batch do
        j <- pile index (random or round-robin)
        append chunk to pile p[j]

-- reading step --
for pile p[j] in selected range do
    load p[j], shuffle in memory
    yield batches to DataLoader
```

#### Valid masks

The writer can produce a boolean `valid` column inside each jagged object struct. When `valid=True`, slots holding real data are marked `True` and padding slots are `False`. Passing a dict (e.g. `valid={"jets": ("jet_type", [2])}`) additionally filters by a type field - only slots where `jet_type == 2` are marked valid.

#### Example usage

`Hdf5WriterProcessor` is a regular `Processor` that runs inside the processor graph (alongside any custom transformation processors) rather than as a separate postprocessor:

```python
from f9columnar.dataset_builder import RootPhysicsDataset
from f9columnar.hdf5_writer import Hdf5WriterProcessor
from f9columnar.processors import CheckpointProcessor, ProcessorsGraph
from f9columnar.run import ColumnarEventLoop

# build the processor graph -- the writer sits in the chain like any other processor
analysis_graph = ProcessorsGraph()
analysis_graph.add(
    CheckpointProcessor("input"),
    *analysis_collection.as_list(),  # custom processors (weights, labels, scaling, ...)
    Hdf5WriterProcessor(
        output_files_path="output/hdf5/",
        flat_column_names=["ptl1", "ptl2", "mll", "weights", "label_type"],
        jagged_column_names={
            "jets": ["jet_e", "jet_pt", "jet_eta", "jet_phi"],
        },
        default_chunk_shape=32,
        max_lengths={"jets": 15},
        pad_values={"jets": 999.0},
        n_piles=256,
        pile_assignment="random",
        enforce_dtypes={"nbjets": "int64"},
        varlen=True,                   # use variable-length storage
        enforce_varlen_max_length=False,
        valid={"jets": ("jet_type", [2])},  # per-slot valid mask filtered by jet_type
        extra_metadata={"scale": {"jet_e": 1.0e-3}},
    ),
    CheckpointProcessor("output", save_arrays=True),
)
analysis_graph.chain()

# create ROOT datasets
mc_dataset = RootPhysicsDataset("MC", [str(f) for f in mc_files], is_data=False)
mc_dataset.setup_dataloader(**dataloader_config)
mc_dataset.init_dataloader(processors=analysis_graph)

# run the event loop
event_loop = ColumnarEventLoop(
    mc_datasets=[mc_dataset],
    data_datasets=None,
    cut_flow=False,
)
event_loop.run(mc_only=True)
```

#### Output HDF5 structure

Each pile file (`p0.hdf5`, ...) contains:

```
/events                  # flat event-level structured array (n_events,)
    fields: ptl1, ptl2, mll, weights, label_type, ...

/jets                    # varlen: packed 1D (total_jets,) | padded: 2D (n_events, max_length)
    fields: jet_e, jet_pt, jet_eta, jet_phi, valid

/jets_culens             # varlen only: (n_events+1,) cumulative offsets
                         # jets[culens[i]:culens[i+1]] = jets for event i

/metadata                # JSON string
```

### Feature scaling

`DatasetScaler` fits sklearn-based scalers over HDF5 datasets produced by the conversion step. It handles numerical and categorical features separately, iterating over the HDF5 dataloader in batches so that scaling works on datasets that don't fit in memory.

#### Numerical scalers

The following numerical scaler types are supported (passed as `numer_scaler_type`):

| Type | sklearn class | Supports partial fit | NN scaler |
|---|---|---|---|
| `"minmax"` | `MinMaxScaler` | yes | `NNMinMaxScaler` |
| `"maxabs"` | `MaxAbsScaler` | yes | - |
| `"standard"` | `StandardScaler` | yes | `NNStandardScaler` |
| `"robust"` | `RobustScaler` | no | - |
| `"quantile"` | `QuantileTransformer` | no | - |
| `"power"` | `PowerTransformer` | no | - |
| `"logit"` | `MinMaxScaler` -> `LogitTransform` | yes | `NNLogitScaler` |
| `"standard_logit"` | `MinMaxScaler` -> `LogitTransform` -> `StandardScaler` | yes | `NNStandardLogitScaler` |

When a scaler does not support partial fit, all events (up to `n_max`) are accumulated before fitting. Scalers that support partial fit are updated incrementally per batch.

#### Categorical scaler

Setting `categ_scaler_type="categorical"` enables a custom `CategoricalFeatureScaler` (a `LabelEncoder` variant that supports partial fitting). It maps each unique category value to a consecutive integer per column, and can be updated incrementally as new batches arrive.

Either scaler can be disabled by passing `None` for its type. At least one must be enabled.

#### Example usage

```python
from f9columnar.ml.dataset_scaling import DatasetScaler

ds_scaler = DatasetScaler(
    files=hdf5_files,                  # list of HDF5 pile files
    column_names=feature_columns,      # columns to scale
    numer_scaler_type="standard",      # numerical scaler type (or None to disable)
    categ_scaler_type="categorical",   # categorical scaler type (or None to disable)
    scaler_save_path=save_path,        # directory to save fitted scalers
    n_max=1_000_000,                   # max events for non-partial-fit scalers (None = all)
    extra_hash="v2",                   # optional string appended to scaler filename
    scaler_kwargs={},                  # extra kwargs passed to the sklearn scaler
    dataset_kwargs={},                 # kwargs for the HDF5 dataset
    dataloader_kwargs={},              # kwargs for the PyTorch DataLoader
)
ds_scaler.feature_scale()
```

This produces pickle files with fitted scaler objects (one per dataset, per scaler type). To use them at training time with the HDF5 ML DataLoader:

```python
dataset_kwargs = {
    "scaler_type": "standard",
    "scaler_path": save_path,
    "scalers_extra_hash": "v2",
}
```

For jagged (3D) data, `DatasetScaler` automatically computes a padding mask from the configured `pad_value` so that padded slots are excluded from the scaler fit.

#### NN scalers (torch nn.Module wrappers)

The fitted sklearn scalers are saved as pickle files, but at inference time (and during training) you typically want pure PyTorch operations that live inside the model graph. `nn_scalers.py` provides `nn.Module` wrappers that extract the fitted statistics from sklearn scalers and register them as non-trainable buffers, so they move with the model across devices and are included in `state_dict` / ONNX exports.

Each scaler provides both `forward()` (scale) and `inverse()` (unscale) methods.

The composite `NNDatasetScaler` wraps all per-dataset scalers into a single module. It takes a `NumerCategDatasetScaler` (the fitted scaler utility) and a `ColumnSelection` (which columns are numerical vs categorical), and applies the correct scaler to the correct feature columns of each dataset (events, jets, electrons, ...):

```python
from f9columnar.ml.nn_scalers import NNDatasetScaler

nn_scaler = NNDatasetScaler(scaler_util, selection)

# forward: raw features -> scaled features
X_events_scaled, Xs_scaled = nn_scaler(X_events, [X_jets, X_electrons])

# inverse: scaled features -> raw features
X_events_raw, Xs_raw = nn_scaler.inverse(X_events_scaled, Xs_scaled)
```

Padded rows are preserved - the scaler computes a padding mask before applying transforms and restores the pad value afterwards.

### HDF5 ML DataLoader

The library provides `LightningHdf5DataModule` - a PyTorch Lightning `DataModule` that wraps the HDF5 pile-based dataloader for training, validation, and test stages.

#### Pile-based stage splitting

The pile files produced by the conversion step are split across stages using `stage_split_piles`. Each stage gets a disjoint subset of piles. You can specify either explicit pile index lists or just the number of piles per stage (assigned in order):

```python
# explicit pile indices
stage_split_piles = {"train": [0, 1, 2, 3], "val": [4, 5], "test": [6, 7]}

# or just counts -- piles are assigned in order
stage_split_piles = {"train": 512, "val": 128, "test": 128}
```

Shuffling is automatically disabled for non-training stages.

#### setup_fn and collate_fn

Two customization hooks control how raw HDF5 data becomes model input:

- **`setup_fn`**: a pile-level transform `(StackedDatasets, Hdf5Iterator) -> WeightedDatasetBatch | None` that runs inside each DataLoader worker. It converts the raw stacked datasets into a `WeightedDatasetBatch` (containing `X`, `y`, `w`, `y_aux` tensors). Defaults to `DefaultSetupFn()` if not provided.
- **`collate_fn`**: a batch-level transform `(WeightedDatasetBatch, dict) -> Any` that extracts the final tensors from the batch. This runs in the main process.

#### Per-stage batch sizes

`dataloader_kwargs` supports per-stage batch size overrides using the `{stage}_batch_size` prefix. The default `batch_size` is used for any stage without an explicit override:

```python
dataloader_kwargs = {
    "batch_size": 512,          # default for train
    "val_batch_size": 2048,     # larger batch for validation
    "test_batch_size": 2048,    # larger batch for test
    "num_workers": -1,          # -1 = all available cores
    "prefetch_factor": 2,
}
```

#### Example usage

```python
from f9columnar.ml.lightning_data_module import LightningHdf5DataModule

def events_collate_fn(batch):
    ds_batch, reports = batch
    ds = ds_batch["events"]
    return ds.X, ds.y, ds.w, ds.y_aux, reports

dataset_kwargs = {
    "shuffle": True,
    "drop_last": True,
    "imbalanced_sampler": None,
}

dm = LightningHdf5DataModule(
    name="ttHcc_2L",
    files=hdf5_pile_files,
    column_names=feature_columns,
    stage_split_piles={"train": 512, "val": 128, "test": 128},
    step_size=100_000,                  # entries loaded into memory per step (None = all at once)
    shuffle=True,
    setup_fn=None,                      # None uses DefaultSetupFn()
    collate_fn=events_collate_fn,
    dataset_kwargs=dataset_kwargs,
    dataloader_kwargs=dataloader_kwargs,
)

# use with a Lightning Trainer
trainer = L.Trainer(...)
trainer.fit(model, datamodule=dm)
```

The `selection` property (available after the first dataloader is created) exposes a `ColumnSelection` object with metadata about numerical/categorical column indices, pad values, and column names - useful for configuring downstream model layers.

## Citation

If you found F9Columnar useful, please consider citing its Zenodo record [10.5281/zenodo.19312298](https://zenodo.org/records/19312298).

You can find an example bibtex entry below.
```
@software{F9Columnar,
  author       = {Gavranovic, Jan},
  title        = {F9Columnar: A PyTorch-Based Library for High Energy Physics Data Processing and Analysis},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.19312298},
  url          = {https://doi.org/10.5281/zenodo.19312298},
}
```
