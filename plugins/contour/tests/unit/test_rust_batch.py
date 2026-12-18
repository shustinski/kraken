from __future__ import annotations

import pytest

pytestmark = pytest.mark.fast


def test_chunk_ranges_preserve_input_order_and_split_the_tail() -> None:
    from contour._native.backend import chunk_ranges

    assert chunk_ranges(0, 2, 3) == []
    assert chunk_ranges(10, 2, 3) == [(0, 3), (3, 6), (6, 7), (7, 8), (8, 9), (9, 10)]


def test_chunk_stops_between_frames_and_counts_errors() -> None:
    from threading import Event

    from contour._native.backend import run_chunk

    cancelled = Event()
    ticks = []

    def frame(path):
        if path == "bad":
            raise ValueError("decode")
        cancelled.set()
        return path

    rows, elapsed = run_chunk(
        ["bad", "good", "unstarted"], frame, lambda path, error, ms: (path, error), cancelled, lambda: ticks.append(1)
    )
    assert rows == [("bad", "decode"), "good"]
    assert len(ticks) == 2
    assert elapsed >= 0


def test_native_scheduler_bounds_admission_and_stops_before_next_submit() -> None:
    from concurrent.futures import Future

    from contour._native.backend import schedule

    submitted = []
    results = []

    def submit(item):
        submitted.append(item)
        future = Future()
        future.set_result(item)
        return future

    def consume(item, future):
        results.append(future.result())
        assert item == future.result()

    schedule(range(10), 2, submit, consume, lambda: bool(results), lambda *_: None, lambda *_: None, 1.0)
    assert submitted == [0, 1]
    assert sorted(results) == submitted


def test_distributed_admission_preserves_first_error_and_bounds_prefetch():
    from concurrent.futures import Future

    import pytest

    from contour._native.backend import process_inputs

    seen = []

    class Executor:
        def submit(self, fn, item):
            seen.append(item)
            task = Future()
            task.set_exception(ValueError(str(item)))
            return task

    with pytest.raises(ValueError, match=r"^0$"):
        process_inputs(iter(range(12)), 2, str, Executor())
    assert seen == [0, 1]
    seen.clear()
    process_inputs(iter(range(5)), 1, seen.append, None)
    assert seen == list(range(5))
