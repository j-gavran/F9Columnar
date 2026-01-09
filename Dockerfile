# Use official Python image as base
FROM registry.cern.ch/docker.io/python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    graphviz \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Set UV environment variables
ENV UV_CACHE_DIR=/root/.cache/uv
ENV UV_LINK_MODE=copy

# Create virtual environment
RUN uv venv /app/.venv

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
