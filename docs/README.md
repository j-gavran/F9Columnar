# Development

## Getting Started

#### Clone the repository

```shell
git clone ssh://git@gitlab.cern.ch:7999/ijs-f9-ljubljana/F9Columnar.git
cd f9columnar
```

#### Install `uv` package manager

`uv` is a fast Python package installer and resolver. If you don't have it installed:

```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Verify Installation with `uv --version`, you should see output like `uv 0.x.x`.


#### Set up development environment

Create a virtual environment and install all dependencies:

```shell
uv sync --extra torch-cpu --group dev # or torch-cuda
```

This will:

- Create a `.venv` directory with a virtual environment
- Install all runtime dependencies including `torch`
- Install all development dependencies (`pytest`, `mypy`, `ruff`, etc.)

#### Activate the virtual environment

```shell
source .venv/bin/activate
```

#### Install pre-commit hooks

```shell
pre-commit install
```

This ensures code quality checks run automatically before each commit.

#### Development workflow

```shell
# Run tests
pytest

# Run tests with coverage
pytest --cov=f9columnar --cov-report=html

# Lint code
ruff check .

# Format code
ruff format .

# Type checking
mypy f9columnar

# Update dependencies
uv sync --upgrade

# Update lock file
uv lock --upgrade

```

## Docker container

A Docker container with the virtual environment that has all the required dependencies is built automatically by the GitLab CI. It is based on Ubuntu 26.04, whose Python 3.14 matches the official ROOT binary distribution installed in `/opt/root` (`COLUMNAR_ROOT_PATH` is set). You can pull and run it with:

```shell
singularity exec docker://gitlab-registry.cern.ch/ijs-f9-ljubljana/f9columnar:latest bash
```

If you want to make a `SIF` file for offline use:

```shell
singularity pull f9columnar.sif docker://gitlab-registry.cern.ch/ijs-f9-ljubljana/f9columnar:latest
```

By default, `singularity` will store the cache in your home directory, which will cause space issues. This can be changed by setting the environment variables:

```shell
export SINGULARITY_CACHEDIR=/path/to/some/large/directory
export SINGULARITY_TMPDIR=/tmp/user/singularity
mkdir -p "${SINGULARITY_TMPDIR}"
```

## Making a portable venv with conda

This is an alternative way of making a portable virtual environment using `conda`. Docker method is preferred.

Make sure you have [Miniconda](https://docs.anaconda.com/miniconda/) installed:

```shell
mkdir miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda3/miniconda.sh
bash miniconda3/miniconda.sh -b -u -p miniconda3
rm -rf miniconda3/miniconda.sh
miniconda3/bin/conda init bash
```

`init` command will add some path variables to your `~/.bashrc` that you can delete when done.

To test conda install use:

```shell
conda -V
```

Next, make a virtual environment:

```shell
conda create -n batch_venv python=3.12.4
source activate batch_venv
```

Install the required packages:

```shell
pip install f9columnar
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

In order to make this environment portable use [conda-pack](https://conda.github.io/conda-pack/):

```shell
conda install conda-pack
conda pack
conda deactivate
```

On remote machine unpack the environment:

```shell
tar -xzf batch_venv.tar.gz
source batch_venv/bin/activate
conda-unpack
```

## aCT

Basic job submitting to Slovenian grid is also possible using aCT. It supports Ntuple analysis data format from rucio (e.g. [R21](https://gitlab.cern.ch/atlas-dch-seesaw-analyses/MultiLeptonAnalysis) and [R25](https://gitlab.cern.ch/atlas-dch-seesaw-analyses/EnhancedCPToolkit)).

### Installation

[ARC](https://doc.vega.izum.si/arc) Control Tower (aCT) is a system for submitting and managing payloads on ARC (and other) Computing Elements. It is used to submit jobs on sites in Slovenia.
The command `act` is available in `PATH` as the virtual environment is activated. See the scripts in the [`submit`](f9columnar/submit/) directory for further details.

### dCache

Basic instructions can be found [here](https://doc.sling.si/en/navodila/podatki/).

To upload the above described venv (or anything else) to dCache use:

```shell
arccp batch_venv.tar davs://dcache.sling.si:2880/atlas/jang/
```

where you can make your own directory with `arcmkdir`.

### Voms proxy setup

Note that it is recommended to be in `/atlas/si` group and make the proxy with it. Active it using (in a separate terminal):

```shell
setupATLAS
lsetup emi
voms-proxy-init --valid 96:0 --voms atlas:/atlas/si
```

To propagate the proxy to the system use

```shell
act proxy
```

At this point you are ready to use aCT.

### ROOT (optional)

ROOT is not a pip dependency. If you want to use ROOT, you need to install it separately and set the
`COLUMNAR_ROOT_PATH` environment variable to point to the ROOT installation. For example:

```shell
export COLUMNAR_ROOT_PATH=/opt/root                          # the prefix of a binary distribution
export COLUMNAR_ROOT_PATH=/usr/lib/python3.14/site-packages  # the package directory of a system ROOT
```

`f9columnar.utils.root_import.import_root()` imports only PyROOT from that path.
