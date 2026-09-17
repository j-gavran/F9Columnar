# Use official Python image as base
FROM registry.cern.ch/docker.io/ubuntu:26.04

# Set working directory
WORKDIR /app

# Install system dependencies, libtbb12 and libgif7 are the libraries ROOT needs on top of them
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    graphviz \
    libgif7 \
    libtbb12 \
    python3.14 \
    python3.14-dev \
    && rm -rf /var/lib/apt/lists/*

# Install the official ROOT binary distribution, f9columnar imports PyROOT from COLUMNAR_ROOT_PATH
# See: https://root.cern/install/all_releases/
ARG ROOT_VERSION=6.40.04
RUN curl -fsSL "https://root.cern/download/root_v${ROOT_VERSION}.Linux-ubuntu26.04-x86_64-gcc15.2.tar.gz" \
    | tar -xz -C /opt
ENV COLUMNAR_ROOT_PATH=/opt/root

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Set UV environment variables
ENV UV_LINK_MODE=copy
ENV UV_NO_CACHE=1
ENV UV_PYTHON_DOWNLOADS=never

# Create virtual environment with the Python of the ROOT binaries
RUN uv venv --python /usr/bin/python3.14 /app/.venv

# Activate virtual environment
ENV PATH="/app/.venv/bin:$PATH"
ENV VIRTUAL_ENV="/app/.venv"

# Copy project files
COPY pyproject.toml .
COPY uv.lock .

# Install dependencies using uv pip
RUN uv pip install -r pyproject.toml --extra torch-cpu --group dev

# Set Python to run in unbuffered mode
ENV PYTHONUNBUFFERED=1

# Default command
CMD ["python"]
