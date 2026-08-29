from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
from pathlib import Path

import h5py
import numpy as np

from f9columnar.pipeline.pile_writer import HDF5_SUPPORTED_COMPRESSIONS, _resolve_compression
from f9columnar.utils.array_utils import make_packed_batch
from f9columnar.utils.loggers import get_progress_events, setup_logger


def _write_dataset(
    out_file: h5py.File,
    name: str,
    data: np.ndarray,
    template: h5py.Dataset,
    compression: str,
    shuffle_filter: bool,
    compression_opts: int | None,
) -> None:
    if template.shape == ():
        ds = out_file.create_dataset(name, data=data, dtype=template.dtype)
        ds.attrs.update(template.attrs)
        return None

    chunks = template.chunks

    if chunks is None:
        chunks = True

    ds = out_file.create_dataset(
        name,
        data=data,
        shape=data.shape,
        maxshape=template.maxshape,
        dtype=template.dtype,
        chunks=chunks,
        shuffle=shuffle_filter,
        compression=_resolve_compression(compression),
        compression_opts=compression_opts,
    )
    ds.attrs.update(template.attrs)


def shuffle_pile(
    file_path: str | Path,
    seed: int,
    output_path: str | Path | None = None,
    compression: str = "lz4",
    shuffle_filter: bool = True,
    compression_opts: int | None = None,
) -> None:
    """Shuffle all datasets in one HDF5 pile file in-place.

    Uses a single random permutation so that all datasets remain aligned
    after the shuffle.

    Parameters
    ----------
    file_path : str | Path
        Path to the HDF5 pile file.
    seed : int
        Random seed for reproducibility.
    output_path : str | Path | None
        If provided, write shuffled data to a new file instead of in-place.
    compression : str
        Compression algorithm for output datasets.
    shuffle_filter : bool
        Whether to apply the shuffle filter to output datasets.
    compression_opts : int | None
        Compression options passed to HDF5.
    """
    file_path = Path(file_path)
    output_path = Path(output_path) if output_path is not None else None

    skip = {"metadata"}

    in_mode = "r" if output_path is not None else "r+"
    with h5py.File(file_path, in_mode) as f:
        all_keys = set(f.keys())

        # read N from events dataset
        if "events" not in all_keys:
            raise ValueError(f"No 'events' dataset found in {file_path}")

        n_events = len(f["events"])

        # generate permutation
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_events)

        if output_path is not None and "metadata" in all_keys:
            with h5py.File(output_path, "w") as out_f:
                _write_dataset(
                    out_f,
                    "metadata",
                    f["metadata"][()],
                    f["metadata"],
                    compression,
                    shuffle_filter,
                    compression_opts,
                )

        for key in sorted(all_keys - skip):
            if key.endswith("_culens"):
                continue  # handled with its parent

            ds = f[key]
            if key == "events":
                # flat structured array (N,)
                data = ds[:]
                shuffled = data[perm]
                if output_path is None:
                    ds[:] = shuffled
                else:
                    with h5py.File(output_path, "a") as out_f:
                        _write_dataset(
                            out_f,
                            key,
                            shuffled,
                            ds,
                            compression,
                            shuffle_filter,
                            compression_opts,
                        )
            elif f"{key}_culens" in all_keys:
                # varlen packed — shuffle with make_packed_batch
                culens = f[f"{key}_culens"][:]
                packed = ds[:]
                new_culens, new_packed = make_packed_batch(perm, culens, packed)

                # resize and write back
                culens_ds = f[f"{key}_culens"]
                if output_path is None:
                    culens_ds.resize(new_culens.shape)
                    culens_ds[:] = new_culens

                    ds.resize(new_packed.shape)
                    ds[:] = new_packed
                else:
                    with h5py.File(output_path, "a") as out_f:
                        _write_dataset(
                            out_f,
                            f"{key}_culens",
                            new_culens,
                            culens_ds,
                            compression,
                            shuffle_filter,
                            compression_opts,
                        )
                        _write_dataset(
                            out_f,
                            key,
                            new_packed,
                            ds,
                            compression,
                            shuffle_filter,
                            compression_opts,
                        )
            elif ds.ndim == 2:
                # padded jagged (N, max_len) — shuffle like flat
                data = ds[:]
                shuffled = data[perm]
                if output_path is None:
                    ds[:] = shuffled
                else:
                    with h5py.File(output_path, "a") as out_f:
                        _write_dataset(
                            out_f,
                            key,
                            shuffled,
                            ds,
                            compression,
                            shuffle_filter,
                            compression_opts,
                        )
            else:
                raise ValueError(f"Unknown dataset kind: {key!r} in {file_path}")


def _shuffle_pile_star(args: tuple[str, int, str | None, str, bool, int | None]) -> None:
    """Unpack args for multiprocessing."""
    shuffle_pile(*args)


class PileShuffler:
    """Shuffle events within all HDF5 pile files in a directory.

    Parameters
    ----------
    pile_dir : str
        Directory containing pile HDF5 files.
    seed : int | None
        Base seed for reproducibility. Per-pile seed is `seed + pile_index`.
    n_workers : int | None
        Number of parallel workers. `None` or `-1` uses `os.cpu_count()`.
    glob_pattern : str
        Pattern to find pile files in the directory.
    """

    def __init__(
        self,
        pile_dir: str,
        seed: int | None = None,
        n_workers: int | None = None,
        glob_pattern: str = "p*.hdf5",
        output_dir: str | None = None,
        overwrite: bool = False,
        compression: str = "lz4",
        shuffle_filter: bool = True,
        compression_opts: int | None = None,
    ) -> None:
        self.pile_dir = Path(pile_dir)
        self.seed = seed if seed is not None else 0

        cpu_workers = os.cpu_count() or 1

        if n_workers is None or n_workers == -1:
            self.n_workers = cpu_workers
        else:
            if n_workers <= 0:
                raise ValueError("n_workers must be a positive integer, or -1 to use all CPUs.")

            self.n_workers = n_workers

        self.glob_pattern = glob_pattern
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.overwrite = overwrite

        if compression not in HDF5_SUPPORTED_COMPRESSIONS:
            raise ValueError(
                f"Compression {compression} not supported! Supported compressions are: {HDF5_SUPPORTED_COMPRESSIONS}."
            )

        self.compression = compression
        self.shuffle_filter = shuffle_filter
        self.compression_opts = compression_opts

    def run(self) -> None:
        """Discover and shuffle all pile files in parallel."""
        pile_files = sorted(self.pile_dir.glob(self.glob_pattern))
        if not pile_files:
            logging.warning(f"No pile files matching {self.glob_pattern!r} in {self.pile_dir}!")
            return None

        if self.output_dir is None and not self.overwrite:
            raise ValueError("In-place shuffling requires --overwrite to avoid accidental data loss.")

        logging.info(f"Shuffling {len(pile_files)} pile files with {self.n_workers} workers.")

        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        args: list[tuple[str, int, str | None, str, bool, int | None]] = []
        for i, f in enumerate(pile_files):
            output_path = None
            if self.output_dir is not None:
                output_path = str(self.output_dir / f.name)
                if not self.overwrite and Path(output_path).exists():
                    raise FileExistsError(f"Output file already exists: {output_path}")

            args.append(
                (
                    str(f),
                    self.seed + i,
                    output_path,
                    self.compression,
                    self.shuffle_filter,
                    self.compression_opts,
                )
            )

        with multiprocessing.Pool(self.n_workers) as pool, get_progress_events() as progress:
            task_id = progress.add_task("Shuffling piles", total=len(args), unit="piles/s")
            for _ in pool.imap_unordered(_shuffle_pile_star, args):
                progress.update(task_id, advance=1)

        logging.info(f"All {len(pile_files)} piles shuffled.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Shuffle events within HDF5 pile files for class-balanced training.")
    parser.add_argument(
        "pile_dir",
        help="Directory containing pile HDF5 files",
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=0,
        help="Base random seed (default: 0)",
    )
    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=None,
        help="Number of parallel workers (default: cpu_count, use -1 for all CPUs)",
    )
    parser.add_argument(
        "--glob",
        "-g",
        default="p*.hdf5",
        help='Glob pattern for pile files (default: "p*.hdf5")',
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default=None,
        help="Directory for shuffled output files (default: in-place)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting files (required for in-place shuffling)",
    )
    parser.add_argument(
        "--compression",
        default="lz4",
        choices=sorted(HDF5_SUPPORTED_COMPRESSIONS),
        help="Compression for output datasets (default: lz4)",
    )
    parser.add_argument(
        "--compression-opts",
        type=int,
        default=None,
        help="Compression options passed to HDF5 (default: None)",
    )
    parser.add_argument(
        "--no-shuffle-filter",
        action="store_true",
        help="Disable the shuffle filter for output datasets",
    )
    args = parser.parse_args()

    setup_logger()

    PileShuffler(
        args.pile_dir,
        seed=args.seed,
        n_workers=args.workers,
        glob_pattern=args.glob,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        compression=args.compression,
        shuffle_filter=not args.no_shuffle_filter,
        compression_opts=args.compression_opts,
    ).run()


if __name__ == "__main__":
    main()
