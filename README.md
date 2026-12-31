# F9 Columnar

<div align="center">

[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![python](https://img.shields.io/badge/-Python_3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/-PyTorch_2.9+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/blob/main/LICENSE)
[![pypi](https://img.shields.io/pypi/v/f9columnar)](https://pypi.org/project/f9columnar/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19312298.svg)](https://doi.org/10.5281/zenodo.19312298)

</div>

A PyTorch-based library for processing event data in high energy physics for ML applications.

### Project description

F9Columnar is a Python library designed to streamline the processing of physics datasets (ROOT, HDF5, parquet) for machine learning. It is built on top of PyTorch, Uproot and Awkward Arrays. It provides a modular framework for efficient data loading, transformation, and analysis in high-energy physics research.

The library bridges the gap between traditional high-energy physics data formats and modern machine learning workflows. It enables physicists and data scientists to:

- Process large datasets in many formats using PyTorch DataLoaders
- Apply event selections, calculate variables, and create histograms
- Convert data to piles, HDF5 files with events prepared for fast random-access reads during ML training

The library is designed to be modular and extensible, allowing users to easily add new processors and functionality as needed. A common workflow is illustrated in the diagram below:

<div align="center">

![F9Columnar](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/raw/main/docs/f9columnar_flow.svg)

</div>

Check out the [PyHEP 2025 talk](https://indico.cern.ch/event/1566263/timetable/?view=standard#14-from-root-to-pytorch-seamle) for a good overview of what the library can do.

## Setup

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

### Install for development

```shell
git clone https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar.git
cd F9Columnar
uv sync
```

Run the tests with `uv run pytest`.

## Getting started

The [examples](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/tree/main/examples) folder walks through the library step by step. The examples are self-contained, you do not need real data. Example 1 generates dummy ROOT files that the other examples use. The last example is the exception, it shows the grid workflow and needs a grid environment to run.

1. [Making dummy ROOT inputs](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/blob/main/examples/example1.py)
2. [Basic data loading and histogramming with awkward arrays](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/blob/main/examples/example2.py)
3. [Data loading and processing with a processor graph](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/blob/main/examples/example3.py)
4. Converting ROOT files into HDF5 piles used for ML training, [in one set of piles](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/blob/main/examples/example4a.py) and [in k folds](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/blob/main/examples/example4b.py)
5. [One ML training loader from two sources](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/blob/main/examples/example5.py)
6. A Lightning training loop over [partitioned ROOT files](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/blob/main/examples/example6a.py) and over [HDF5 piles](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/blob/main/examples/example6b.py)
7. [Inference on the trained model with the inference server](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/blob/main/examples/example7.py)
8. [Feature scaling with fitted scalers as torch modules](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/blob/main/examples/example8.py)
9. [Rucio ntuples and batch processing on the Vega HPC with aCT](https://gitlab.cern.ch/ijs-f9-ljubljana/F9Columnar/-/blob/main/examples/example9.py)

## Projects using F9Columnar

- [SeeSawML](https://gitlab.cern.ch/ijs-f9-ljubljana/SeeSawML): multi-dataset, multi-modal and multi-task ML training framework.

## Citation

If you found F9Columnar useful, please consider citing its Zenodo record [10.5281/zenodo.19312298](https://zenodo.org/records/19312298).

You can find an example bibtex entry below.
```
@software{F9Columnar,
  author       = {Gavranovic, Jan},
  title        = {F9Columnar: A PyTorch-Based Library for High Energy Physics Data Processing and Analysis},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.19312298},
  url          = {https://doi.org/10.5281/zenodo.19312298},
}
```

## License

Copyright 2024-2027 Jan Gavranovic and F9Columnar contributors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
