import ctypes
import ctypes.util
import datetime
import gc
import json
import logging
import os
import pickle
import tarfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Literal

import dill
import hist
import numpy as np
import requests
import torch
import torch.distributed as dist
import torch.utils.data as torch_data
import uproot
import yaml
from lightning.fabric.utilities.seed import pl_worker_init_function
from matplotlib import rc
from tqdm import tqdm
from uncertainties import unumpy
from uproot.exceptions import KeyInFileError

INVALID_CATEG_TOKEN = np.iinfo(np.int32).min  # -2147483648


def load_pickle(name: str) -> Any:
    with open(name, "rb") as f:
        data = dill.load(f)
    return data


def dump_pickle(name: str, data: Any, recurse: bool = False, pickle_fallback: bool = False) -> None:
    if pickle_fallback:
        with open(name, "wb") as f:
            pickle.dump(data, f)

        return None

    if recurse:
        dill.settings["recurse"] = True

    with open(name, "wb") as f:
        dill.dump(data, f)


def load_json(path: str) -> dict:
    with open(path, "r") as f:
        dct = json.load(f)
    return dct


def dump_json(dct: dict, path: str, indent: int = 2) -> None:
    with open(path, "w") as f:
        json.dump(dct, f, indent=indent)


def load_yaml(file_path: str) -> dict[str, Any]:
    with open(file_path, "r") as f:
        try:
            dct = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise RuntimeError(f"Error while loading yaml file {file_path}: {exc}")

    return dct


def dump_yaml(dct: dict, file_path: str, indent: int = 2, **kwargs: Any) -> None:
    class CustomDumper(yaml.Dumper):
        def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
            return super().increase_indent(flow, False)

    with open(file_path, "w") as f:
        yaml.dump(dct, f, Dumper=CustomDumper, default_flow_style=False, indent=indent, **kwargs)


def get_ms_time() -> int:
    return time.time_ns() // 1_000_000


def get_ms_datetime() -> datetime.datetime:
    ms_time = get_ms_time()
    return datetime.datetime.fromtimestamp(int(ms_time) // 1000)


def get_file_size(file_path: str, convert_to: str = "gb") -> float:
    byte_size = os.path.getsize(file_path)

    if convert_to.lower() == "gb":
        return byte_size / 1024 / 1024 / 1024
    elif convert_to.lower() == "mb":
        return byte_size / 1024 / 1024
    elif convert_to.lower() == "kb":
        return byte_size / 1024
    else:
        return byte_size


def get_act_run() -> None:
    run_file_names = ["act_run.py", "act_run.sh"]

    for run_file in run_file_names:
        file_path = f"{os.path.dirname(os.path.abspath(__file__))}/../submit/{run_file}"
        os.system(f"cp {file_path} .")


def open_root_file(
    file_path: str, key: str = "physics", branches: list[str] | None = None, to_arrays: bool = True
) -> Any:
    with uproot.open(file_path) as f:
        f_data = f[key]

    if to_arrays:
        return f_data.arrays(branches if branches else f_data.keys())
    else:
        return f_data


def get_num_entries(file_path: str, key: str = "physics") -> int:
    try:
        with uproot.open(file_path) as f:
            f_data = f[key]
            num_entries = f_data.num_entries
        return num_entries
    except KeyInFileError:
        logging.error(f"Key {key} not found in file {file_path}!")
        return 0


def hist_to_unumpy(h: hist.Hist, std: bool = True, flatten: bool = False, zero_to_nan: bool = False) -> unumpy.uarray:
    if flatten:
        values, err = h.values().flatten(), h.variances()
    else:
        values, err = h.values(), h.variances()

    if err is None:
        err = np.zeros_like(values)

    if flatten:
        err = err.flatten()

    if zero_to_nan:
        values[np.where(values == 0.0)[0]] = np.nan
        err[np.where(err == 0.0)[0]] = np.nan

    if std:
        err = np.sqrt(err)

    return unumpy.uarray(values, err)


def split_by_chunk(total: int, chunk_size: int) -> list[int]:
    """Split a number into chunks of a given size."""
    n_full_chunks = total // chunk_size
    remainder = total % chunk_size

    result = [chunk_size] * n_full_chunks
    if remainder > 0:
        result.append(remainder)

    return result


def handle_plot_exception(func: Callable[..., Any]) -> Callable[..., Any | None]:
    """Decorator to handle all exceptions in plotting functions."""

    def wrapper(*args: Any, **kwargs: Any) -> Any | None:
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logging.warning(f"Plotting of {func.__name__} failed with exception: {e}")
            return None

    return wrapper


def set_default_font_family() -> None:
    """Set the matplotlib default font family to Latin Modern sans."""
    rc("font", **{"family": "serif", "serif": ["Latin Modern sans"]})


def url_download(url: str, data_dir: str, fname: str | None = None, chunk_size: int = 1024) -> str:
    """Downloads file from url to data_dir.

    Parameters
    ----------
    url : str
        URL of file to download.
    data_dir : str
        Downloaded in this directory (needs to exist).
    fname : str, optional
        File name, by default None.
    chunk_size : int, optional
        Chunk size for downloading, by default 1024

    Returns
    -------
    File name of downloaded file.

    References
    ----------
    .. [1] https://gist.github.com/yanqd0/c13ed29e29432e3cf3e7c38467f42f51

    """
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    if fname is None:
        fname = data_dir + url.split("/")[-1]
    else:
        fname = data_dir + fname

    if Path(fname).is_file() is not True:
        logging.info(f"Started downloading from {url} ...")

        resp = requests.get(url, stream=True)
        total = int(resp.headers.get("content-length", 0))

        with (
            open(fname, "wb") as file,
            tqdm(desc=fname, total=total, unit="iB", unit_scale=True, unit_divisor=1024) as bar,
        ):
            for data in resp.iter_content(chunk_size=chunk_size):
                size = file.write(data)
                bar.update(size)
    else:
        logging.info(f"Already downloaded {fname}!")

    return fname


def create_tar_file(
    source_dir: str | Path,
    output_tar: str | Path,
    exclude: list[str] | None = None,
    compression: Literal["", "gz", "bz2", "xz"] = "gz",
) -> None:
    """Create a tar archive from a directory, excluding specified files/directories.

    Parameters
    ----------
    source_dir : str or Path
        Path to the directory to archive.
    output_tar : str or Path
        Path for the output tar file. If compression is specified, appropriate
        extension (.tar.gz, .tar.bz2, .tar.xz) should be included.
    exclude : list of str, optional
        List of file or directory names to exclude from the archive. Names are
        matched against any part of the relative path. For example, if
        "__pycache__" is in the exclude list, all __pycache__ directories at
        any level will be excluded. Default is None (no exclusions).
    compression : {"", "gz", "bz2", "xz"}, default "gz"
        Compression algorithm to use.

    Notes
    -----
    The exclusion mechanism checks each component of a file's path. If any
    component matches a name in the exclude list, the entire path is excluded.
    This means that specifying "temp" will exclude:
        - A file named "temp" in the root directory
        - A directory named "temp" anywhere in the tree
        - All contents within any "temp" directory

    Returns
    -------
    None

    """
    source_path = Path(source_dir)
    output_path = Path(output_tar)

    exclude_set = set(exclude or [])

    mode: Literal["w", "w:gz", "w:bz2", "w:xz"]
    if compression == "":
        mode = "w"
    elif compression == "gz":
        mode = "w:gz"
    elif compression == "bz2":
        mode = "w:bz2"
    else:
        mode = "w:xz"

    def filter_func(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        rel_path = Path(tarinfo.name).relative_to(source_path.name)

        for part in rel_path.parts:
            if part in exclude_set:
                return None

        return tarinfo

    with tarfile.open(str(output_path), mode) as tar:
        tar.add(str(source_path), arcname=source_path.name, filter=filter_func)


def sanitize_invalid(array: np.ndarray, target_dtype: np.dtype | None) -> np.ndarray:
    """Sanitize invalid values in the input array and cast to `target_dtype`.

    How it works:
      - For floating arrays, builds invalid_mask = ~np.isfinite(array), true at
        NaN / +Inf / -Inf slots.
      - If any invalid:
        - If target_dtype is integer: replaces invalid slots with INVALID_CATEG_TOKEN
          (casting NaN/Inf directly to int is undefined).
        - Otherwise (target is float or None): replaces invalid slots with np.nan,
          normalizing +Inf/-Inf to NaN so downstream consumers only have to handle one invalid marker.
      - Integer/bool inputs are not scanned for invalids.
      - Finally, if `target_dtype` is provided, casts the array to it.

    Parameters
    ----------
    array : np.ndarray
        Input array for sanitization.
    target_dtype : np.dtype | None
        Dtype the column will be cast to after sanitization. Used to determine the
        replacement value for invalid entries in integer columns. If None, no cast
        is performed.

    Returns
    -------
    np.ndarray
        Sanitized (and, if `target_dtype` is set, cast) array.
    """
    if np.issubdtype(array.dtype, np.floating):
        invalid_mask = ~np.isfinite(array)
        if invalid_mask.any():
            if target_dtype is not None and np.issubdtype(target_dtype, np.integer):
                array = np.where(invalid_mask, INVALID_CATEG_TOKEN, array)
            else:
                array = np.where(invalid_mask, np.nan, array)

    if target_dtype is not None:
        array = array.astype(target_dtype, copy=False)

    return array


def force_cleanup() -> None:
    """Aggressive memory cleanup.

    See: https://stackoverflow.com/questions/51938963/python-memory-not-being-released-on-linux

    """
    gc.collect()

    try:
        ctypes.CDLL(ctypes.util.find_library("c")).malloc_trim(0)
    except Exception:
        pass

    return None


def _periodic_cleanup_loop() -> None:
    while True:
        time.sleep(30.0)
        force_cleanup()


def resolve_ddp_context(
    rank: int | None = None,
    world_size: int | None = None,
) -> tuple[int, int]:
    """Return `(rank, world_size)` for the current process."""
    if rank is not None and world_size is not None:
        return int(rank), int(world_size)

    # for testing/debugging, allow overriding via env vars
    env_rank = os.environ.get("F9_DDP_RANK")
    env_world = os.environ.get("F9_DDP_WORLD_SIZE")

    if env_rank is not None and env_world is not None:
        return int(env_rank), int(env_world)

    if dist.is_available() and dist.is_initialized():
        return int(dist.get_rank()), int(dist.get_world_size())

    return 0, 1


def _seed_numpy_for_worker(worker_id: int) -> None:
    """Seed NumPy's legacy global RNG from the per-worker seed PyTorch derived.

    PyTorch's DataLoader seeds `random` and `torch.manual_seed` per worker
    but does NOT seed NumPy. Without this, every worker forks with identical
    NumPy state and emits identical `np.random.*` sequences.

    The DDP rank is mixed into the seed so that, even when PyTorch's per-worker
    seed coincides across ranks (e.g. when the launcher seeds all ranks
    identically), each rank's NumPy stream stays independent.
    """
    info = torch_data.get_worker_info()
    if info is None:
        return None

    rank, _ = resolve_ddp_context()
    seed = (int(info.seed) ^ (rank * 2_654_435_761)) % (2**32)
    np.random.seed(seed)
    return None


def dataloader_worker_init_fn(worker_id: int) -> None:
    """`DataLoader.worker_init_fn` that seeds NumPy per worker and starts the
    periodic `force_cleanup` thread.

    Behaviour:

      1. If `PL_SEED_WORKERS=1` (i.e. the user called Lightning's
         `seed_everything(..., workers=True)`), defer seeding to Lightning's
         `pl_worker_init_function` so seeds are deterministic across ranks.
      2. Otherwise, seed NumPy from the per-worker base seed PyTorch already
         derived (`torch.utils.data.get_worker_info().seed`).
      3. Always start the periodic cleanup thread.
    """
    seeded = False
    if os.environ.get("PL_SEED_WORKERS", "0") == "1":
        pl_worker_init_function(worker_id)
        seeded = True

    if not seeded:
        _seed_numpy_for_worker(worker_id)

    threading.Thread(target=_periodic_cleanup_loop, daemon=True, name="f9columnar-cleanup").start()


def _local_world_size() -> int:
    """Number of DDP ranks co-located on this node.

    Used to divide CPU cores across co-located ranks when resolving
    `num_workers=-1`. Falls back to 1 (no division) when the launcher does not
    expose the local world size.
    """
    for key in ("LOCAL_WORLD_SIZE", "SLURM_NTASKS_PER_NODE", "SLURM_GPUS_ON_NODE"):
        value = os.environ.get(key)
        if value:
            try:
                parsed = int(value)
            except ValueError:
                continue
            if parsed > 0:
                return parsed
    return 1


def resolve_num_workers(num_workers: int | None, *, world_size: int, group: Any = None) -> int:
    """Resolve `num_workers` to a concrete non-negative integer for DDP.

    `-1` means "use all available CPU cores", but under DDP several ranks are
    co-located on one node, so the cores must be split across them. `-1` resolves
    to `cpu_count // local_world_size` to avoid oversubscription.

    The manual DDP shard math (`num_workers = num_workers * world_size`) requires
    every rank to use the SAME `num_workers`. On heterogeneous nodes `cpu_count`
    differs, so once `dist` is initialized the resolved value is all-gathered and
    a mismatch raises (overlapping/missing reads would otherwise occur silently).
    """
    if num_workers is None:
        num_workers = 0

    if num_workers == -1:
        cores = os.cpu_count() or 1
        num_workers = max(1, cores // _local_world_size())

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        local = torch.tensor([int(num_workers)], dtype=torch.int64)
        if torch.cuda.is_available() and dist.get_backend(group) == "nccl":
            local = local.cuda()

        gathered = [torch.zeros_like(local) for _ in range(world_size)]
        dist.all_gather(gathered, local, group=group)
        values = sorted({int(t.item()) for t in gathered})

        if len(values) != 1:
            raise RuntimeError(
                f"num_workers differs across DDP ranks: {values}. The shard math requires identical "
                "num_workers on every rank. Set num_workers to an explicit integer (do not use -1 on "
                "heterogeneous nodes)."
            )

    return int(num_workers)


def equalize_worker_batch_counts(local_counts: np.ndarray, *, world_size: int, group: Any = None) -> np.ndarray:
    """Element-wise MIN-reduce the per-local-worker batch-count vector across DDP ranks.

    `local_counts[w]` is the number of batches local worker slot `w` will yield on
    this rank. Reducing with MIN and capping every rank's worker `w` to
    `min_r local_counts_r[w]` makes the per-rank total (`sum_w`) identical across
    ranks, so the gradient all-reduce never deadlocks on uneven batch counts.

    No-op (returns the input unchanged) for single-process runs and for the
    env-var-simulated DDP used in tests (no real process group).
    """
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return local_counts

    capped = torch.as_tensor(np.asarray(local_counts), dtype=torch.int64)
    if torch.cuda.is_available() and dist.get_backend(group) == "nccl":
        capped = capped.cuda()

    dist.all_reduce(capped, op=dist.ReduceOp.MIN, group=group)
    return capped.cpu().numpy()
