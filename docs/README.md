# Development

### Getting Started

#### Clone the repository:

```shell
git clone ssh://git@gitlab.cern.ch:7999/ijs-f9-ljubljana/F9Columnar.git
cd f9columnar
```

#### Install `uv` package manager:

`uv` is a fast Python package installer and resolver. If you don't have it installed:

```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Verify Installation with `uv --version`, you should see output like `uv 0.x.x`.


#### Set up development environment

Create a virtual environment and install all dependencies:

```shell
uv sync --group torch-cpu --group dev
```

This will:

- Create a `.venv` directory with a virtual environment
- Install all runtime dependencies
- Install all development dependencies (`pytest`, `mypy`, `ruff`, etc.)
- Install `f9columnar` in editable mode


#### Activate the virtual environment:

```shell
source .venv/bin/activate
```

#### Install pre-commit hooks:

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
```

### Making a portable venv with conda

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

### dCache

Basic instructions can be found [here](https://doc.sling.si/en/navodila/podatki/).

To upload the above described venv to dCache use:

```shell
arccp batch_venv.tar davs://dcache.sling.si:2880/atlas/jang/
```

where you can make your own directory with `arcmkdir`.

## aCT

Basic job submitting to Slovenian grid is also possible using aCT. Currently it only supports Ntuple analysis data format from rucio (for [R21](https://gitlab.cern.ch/atlas-dch-seesaw-analyses/MultiLeptonAnalysis) and [R25](https://gitlab.cern.ch/atlas-dch-seesaw-analyses/EnhancedCPToolkit)).

### Installation

[ARC](https://doc.vega.izum.si/arc) Control Tower (aCT) is a system for submitting and managing payloads on ARC (and other) Computing Elements. It is used to submit jobs on sites in Slovenia. Install aCT client from the repository with the following command to the virtual environment (or with poetry):

```shell
pip install "git+https://github.com/ARCControlTower/aCT.git@test#subdirectory=src/act/client/aCT-client"
```

The command `act` is available in `PATH` as the virtual environment is activated. See the scripts in the [`submit`](f9columnar/submit/) directory for further details.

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
