from collections import defaultdict

from f9columnar.pipeline.planner import ChunkPlanner, StepSizeChunks


def _entries_per_worker(rows: list[tuple[int, str, int, int, int]]) -> dict[int, int]:
    entries: dict[int, int] = defaultdict(int)
    for worker_id, _, start, stop, _ in rows:
        entries[worker_id] += stop - start

    return dict(entries)


def test_step_size_chunks_cover_the_ranges() -> None:
    ranges = {f"f{i}.root": (0, 100) for i in range(8)}
    rows = StepSizeChunks(entry_ranges_dct=ranges, partition_dct={}, step_size=30, num_workers=4).rows()

    covered: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for worker_id, file_name, start, stop, step_size in rows:
        assert 0 <= worker_id < 4
        assert step_size == stop - start
        covered[file_name].append((start, stop))

    # the windows of every file are contiguous and cover its full range
    for file_name, (range_start, range_stop) in ranges.items():
        windows = sorted(covered[file_name])
        assert windows[0][0] == range_start
        assert windows[-1][1] == range_stop
        for (_, prev_stop), (next_start, _) in zip(windows, windows[1:]):
            assert prev_stop == next_start


def test_step_size_chunks_spread_the_tail_windows() -> None:
    # 8 files of 100 entries with step 30: 3 full windows and one 10-entry tail per file.
    # 4 windows per file divide 4 workers, so one shared counter would put every tail on
    # the last worker, which then reads 8 * 10 = 80 entries against 240 for the others.
    ranges = {f"f{i}.root": (0, 100) for i in range(8)}
    rows = StepSizeChunks(entry_ranges_dct=ranges, partition_dct={}, step_size=30, num_workers=4).rows()

    entries = _entries_per_worker(rows)
    assert entries == {0: 200, 1: 200, 2: 200, 3: 200}


def test_step_size_chunks_spread_files_smaller_than_the_step() -> None:
    # every file is one tail window, the tails alone must still turn through the workers
    ranges = {f"f{i}.root": (0, 10) for i in range(8)}
    rows = StepSizeChunks(entry_ranges_dct=ranges, partition_dct={}, step_size=30, num_workers=4).rows()

    entries = _entries_per_worker(rows)
    assert entries == {0: 20, 1: 20, 2: 20, 3: 20}


def test_step_size_plan_keeps_every_partition_on_every_worker() -> None:
    # partition A gives one full and one tail window per file, partition B one full window per
    # file. The tails continue the rotation of A behind its full windows, so workers 2 and 3
    # still read A and `_check_worker_partitions` passes, exactly as with a single counter.
    ranges = {"a1": (0, 45), "a2": (0, 45), "b1": (0, 30), "b2": (0, 30), "b3": (0, 30), "b4": (0, 30)}
    partition_dct = {"a1": "A", "a2": "A", "b1": "B", "b2": "B", "b3": "B", "b4": "B"}

    planner = ChunkPlanner(
        name="test",
        entry_ranges_dct=ranges,
        step_size=30,
        num_workers=4,
        divide_strategy="step_size",
        partition_dct=partition_dct,
        partitions={"A": ["a"], "B": ["b"]},
    )
    df = planner.make()

    for _, worker_df in df.groupby("worker_id"):
        assert set(worker_df["partition"]) == {"A", "B"}


def test_step_size_chunks_keep_per_partition_counters() -> None:
    ranges = {f"f{i}.root": (0, 100) for i in range(4)}
    partitions = {f"f{i}.root": "even" if i % 2 == 0 else "odd" for i in range(4)}
    rows = StepSizeChunks(entry_ranges_dct=ranges, partition_dct=partitions, step_size=50, num_workers=4).rows()

    # each partition holds 4 full windows and deals them from worker 0 on its own counter
    workers: dict[str, list[int]] = defaultdict(list)
    for worker_id, file_name, _, _, _ in rows:
        workers[partitions[file_name]].append(worker_id)

    assert sorted(workers["even"]) == [0, 1, 2, 3]
    assert sorted(workers["odd"]) == [0, 1, 2, 3]
