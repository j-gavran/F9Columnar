from __future__ import annotations

import argparse
import logging
import math
import multiprocessing
import os
import shutil
from collections import defaultdict
from multiprocessing.pool import Pool
from pathlib import Path

import h5py
import numpy as np

from f9columnar.pipeline.pile_writer import HDF5_SUPPORTED_COMPRESSIONS, _resolve_compression
from f9columnar.utils.array_utils import make_packed_batch
from f9columnar.utils.loggers import setup_logger

BUCKETS = "shuffle_buckets"  # every pile of a folder in a random order, while the folder mixes
LAYOUT = "layout"  # in BUCKETS: the datasets of the piles without events, for the gather to write the piles alike
COMPLETE = "complete"  # in BUCKETS once every bucket is written


def _read(path: Path, j: int = 0, n: int = 1) -> dict[str, np.ndarray]:
    """Read part `j` of `n` equal parts of the events of a pile, all of them by default, with their objects."""
    part = {}
    with h5py.File(path, "r") as file:
        if "events" not in file:
            raise ValueError(f"No 'events' dataset in {path}!")

        n_events = len(file["events"])
        start, stop = j * n_events // n, (j + 1) * n_events // n
        for name, dataset in file.items():
            if name == "metadata" or name.endswith("_culens"):
                continue  # the metadata is not per event, and the offsets are read with their objects

            if f"{name}_culens" in file:  # objects packed one event after the other
                culens = file[f"{name}_culens"][start : stop + 1]
                part[f"{name}_culens"] = culens - culens[0]
                part[name] = dataset[culens[0] : culens[-1]]
            else:  # a row per event: the events, or objects padded to a fixed number
                part[name] = dataset[start:stop]

    return part


def _take(pile: dict[str, np.ndarray], index: np.ndarray) -> dict[str, np.ndarray]:
    """Take the events `index` of a pile, in that order, with their objects."""
    part = {}
    for name, data in pile.items():
        if name.endswith("_culens"):
            continue  # taken with its objects

        if f"{name}_culens" in pile:  # objects packed one event after the other
            part[f"{name}_culens"], part[name] = make_packed_batch(index, pile[f"{name}_culens"], data)
        else:  # a row per event: the events, or objects padded to a fixed number
            part[name] = data[index]

    return part


def _join(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Join parts into one pile, their events one part after the other."""
    pile = {}
    for name in parts[0]:
        if name.endswith("_culens"):
            # the offsets of every part start at 0: shift them past the objects of the parts before it
            offsets = [np.zeros(1, dtype=parts[0][name].dtype)]
            n_objects = 0
            for part in parts:
                offsets.append(part[name][1:] + n_objects)
                n_objects += part[name][-1]

            pile[name] = np.concatenate(offsets)
        else:
            pile[name] = np.concatenate([part[name] for part in parts])

    return pile


class PileShuffler:
    """Mix the events of the HDF5 piles of every folder across its piles, in place.

    Parameters
    ----------
    pile_dir : str
        Directory of the piles.
    seed : int | None
        Seed of the mix.
    n_workers : int | None
        Number of parallel workers. `None` or `-1` uses `os.cpu_count()`.
    glob_pattern : str
        Pattern of the pile files in `pile_dir`. The piles of every folder it matches mix among themselves, so
        `fold_*/p*.hdf5` mixes every fold on its own.
    compression : str
        Compression of the mixed piles.
    shuffle_filter : bool | None
        Whether the mixed piles use the HDF5 shuffle filter. `None` keeps what the piles have.
    compression_opts : int | None
        Compression options passed to HDF5.
    """

    def __init__(
        self,
        pile_dir: str,
        seed: int | None = None,
        n_workers: int | None = None,
        glob_pattern: str = "p*.hdf5",
        compression: str = "lz4",
        shuffle_filter: bool | None = None,
        compression_opts: int | None = None,
    ) -> None:
        self.pile_dir = Path(pile_dir)
        self.seed = seed if seed is not None else 0

        if n_workers is None or n_workers == -1:
            self.n_workers = os.cpu_count() or 1
        elif n_workers <= 0:
            raise ValueError("n_workers must be a positive integer, or -1 to use all CPUs.")
        else:
            self.n_workers = n_workers

        if compression not in HDF5_SUPPORTED_COMPRESSIONS:
            raise ValueError(
                f"Compression {compression} not supported! Supported compressions are: {HDF5_SUPPORTED_COMPRESSIONS}."
            )

        self.glob_pattern = glob_pattern
        self.compression = compression
        self.shuffle_filter = shuffle_filter
        self.compression_opts = compression_opts

    def run(self) -> None:
        """Mix the piles of every folder, one folder after the other."""
        folders: dict[Path, list[Path]] = defaultdict(list)
        for path in sorted(self.pile_dir.glob(self.glob_pattern)):
            if path.parent.name != BUCKETS:  # a recursive pattern finds the buckets of a stopped run
                folders[path.parent].append(path)

        if not folders:
            logging.warning(f"No pile files matching {self.glob_pattern!r} in {self.pile_dir}!")
            return None

        with multiprocessing.Pool(self.n_workers) as pool:
            for number, (folder, piles) in enumerate(folders.items()):
                self._mix(pool, folder, piles, number)

    def _mix(self, pool: Pool, folder: Path, piles: list[Path], number: int) -> None:
        """Mix the piles of one folder, the `number`th: scatter every pile into a bucket, then gather the piles from the
        buckets and delete them."""
        buckets = folder / BUCKETS
        bucket_paths = [buckets / pile.name for pile in piles]

        # every task has a seed of its own: the run's, the folder's, the step's and the pile's
        if not (buckets / COMPLETE).exists():  # else a run stopped in the gather, and this one gathers again
            shutil.rmtree(buckets, ignore_errors=True)  # of a run that stopped in the scatter
            buckets.mkdir()

            # the gather writes over the piles, so their layout is kept apart: the datasets of the first, without events
            with h5py.File(piles[0], "r") as first:
                no_events = {}
                for name, dataset in first.items():
                    if name != "metadata":
                        no_events[name] = dataset[:0]

            self._write_pile(buckets / LAYOUT, no_events, piles[0])

            scatter_tasks = []
            for i, pile in enumerate(piles):
                seed = (self.seed, number, 0, i)
                scatter_tasks.append((pile, bucket_paths[i], len(piles), seed))

            datasets = set(pool.map(self._scatter, scatter_tasks))
            if len(datasets) > 1:
                raise ValueError(f"The piles of {folder} must hold the same datasets, not {sorted(datasets)}.")

            # from here on the gather writes over the piles: the buckets hold every event
            (buckets / COMPLETE).touch()

        gather_tasks = []
        for j, pile in enumerate(piles):
            seed = (self.seed, number, 1, j)
            gather_tasks.append((j, bucket_paths, pile, seed))

        n_events = sum(pool.map(self._gather, gather_tasks))
        shutil.rmtree(buckets)
        logging.info(f"Mixed {n_events} events across the {len(piles)} piles of {folder}.")

    def _scatter(self, task: tuple[Path, Path, int, tuple[int, ...]]) -> tuple[str, ...]:
        """Write the events of a pile in a random order into its bucket, for `n_piles` gathers to read a part each.
        Return the names of its datasets."""
        pile_path, bucket_path, n_piles, seed = task

        pile = _read(pile_path)
        pile = _take(pile, np.random.default_rng(seed).permutation(len(pile["events"])))
        self._write_pile(bucket_path, pile, pile_path, n_piles)

        return tuple(sorted(pile))

    def _gather(self, task: tuple[int, list[Path], Path, tuple[int, ...]]) -> int:
        """Join part `j` of every bucket into pile `j`, shuffle it and write it over the old pile. Return the number of
        events."""
        j, bucket_paths, pile_path, seed = task

        pile = _join([_read(bucket_path, j, len(bucket_paths)) for bucket_path in bucket_paths])
        n_events = len(pile["events"])
        pile = _take(pile, np.random.default_rng(seed).permutation(n_events))
        self._write_pile(pile_path, pile, pile_path.parent / BUCKETS / LAYOUT)

        return n_events

    def _write_pile(
        self, path: Path, pile: dict[str, np.ndarray], template_path: Path, n_parts: int | None = None
    ) -> None:
        """Write a pile with the datasets and metadata of the pile at `template_path`, for `n_parts` reads of a part
        each if given."""
        with h5py.File(template_path, "r") as template, h5py.File(path, "w") as file:
            for name, data in pile.items():
                self._write(file, name, data, template[name], n_parts)

            if "metadata" in template:
                self._write(file, "metadata", template["metadata"][()], template["metadata"])

    def _write(
        self, file: h5py.File, name: str, data: np.ndarray, template: h5py.Dataset, n_parts: int | None = None
    ) -> None:
        """Write a dataset with the dtype, chunks and attributes of `template`, its chunks no longer than one of
        `n_parts` equal parts of it if given."""
        if template.shape == ():  # the metadata
            dataset = file.create_dataset(name, data=data, dtype=template.dtype)
        else:
            chunks = template.chunks or True
            if n_parts is not None and template.chunks is not None:
                # a read decompresses every chunk it touches whole: one longer than a part is read mostly for nothing
                part_rows = max(1, math.ceil(len(data) / n_parts))
                chunks = (min(template.chunks[0], part_rows), *template.chunks[1:])

            dataset = file.create_dataset(
                name,
                data=data,
                maxshape=(None, *template.maxshape[1:]),  # the number of events changes
                dtype=template.dtype,
                chunks=chunks,
                shuffle=template.shuffle if self.shuffle_filter is None else self.shuffle_filter,
                compression=_resolve_compression(self.compression),
                compression_opts=self.compression_opts,
            )

        dataset.attrs.update(template.attrs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mix the events of the HDF5 piles of every folder across its piles, in place."
    )
    parser.add_argument(
        "pile_dir",
        help="Directory containing pile HDF5 files",
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=0,
        help="Random seed (default: 0)",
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
        compression=args.compression,
        shuffle_filter=False if args.no_shuffle_filter else None,
        compression_opts=args.compression_opts,
    ).run()


if __name__ == "__main__":
    main()
