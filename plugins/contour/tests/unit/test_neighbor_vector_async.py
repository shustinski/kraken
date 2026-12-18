from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QWidget

from contour.domain import PolygonData
from contour.widget_parts.processing_mixin_parts import apply_cached_neighbor_frames as module


class Host(QWidget, module.ApplyCachedNeighborFramesMixin):
    def __init__(self, paths):
        super().__init__()
        self.states = {}
        self._workspace = SimpleNamespace(cached_state=self.states.get)
        self._neighbor_vector_cache = {}
        self._neighbor_frame_specs = [(i, 0, path) for i, path in enumerate(paths)]
        self.current = True
        self.applies = 0

    def _neighbor_vectors_enabled(self):
        return True

    def _neighbor_sync_is_current(self):
        return self.current

    def _find_matching_cif_path(self, path):
        return path + ".cif"

    def _schedule_neighbor_frame_apply(self, *, delay_ms=0):
        self.applies += 1


def polygon(identifier=1):
    return PolygonData(identifier, [(0, 0), (20, 0), (20, 20), (0, 20)])


def test_cif_parsing_is_off_ui_thread_and_retains_cached_identity(qtbot, monkeypatch):
    calls = []
    host = Host(["frame.png"])
    qtbot.addWidget(host)
    monkeypatch.setattr(
        module, "load_polygons_vector", lambda path: calls.append(get_ident()) or ("", (20, 20), [polygon()])
    )
    assert host._neighbor_frame_vectors("frame.png") == ([], None)
    qtbot.waitUntil(lambda: bool(host._neighbor_vector_cache["frame.png"][0]))
    cached = host._neighbor_frame_vectors("frame.png")
    assert cached is host._neighbor_frame_vectors("frame.png")
    assert calls and all(identifier != get_ident() for identifier in calls)
    assert cached[0][0]._description_invalid is False


def test_streamed_source_cif_loader_is_used_for_neighbor_vectors(qtbot, monkeypatch):
    # Managed (server-streamed) jobs: the CIF is not a local file, so the neighbor
    # field must fetch labels through ``_source_cif_loader`` like the frame switch does.
    local_calls: list[str] = []
    stream_calls: list[str] = []
    host = Host(["frame.png"])
    qtbot.addWidget(host)

    def local_load(path):
        local_calls.append(path)
        return "", (20, 20), [polygon()]

    def stream(path):
        stream_calls.append(path)
        return "", (20, 20), [polygon()]

    monkeypatch.setattr(module, "load_polygons_vector", local_load)
    host._source_cif_loader = stream

    assert host._neighbor_frame_vectors("frame.png") == ([], None)
    qtbot.waitUntil(lambda: bool(host._neighbor_vector_cache["frame.png"][0]))

    assert stream_calls == ["frame.png.cif"]
    assert local_calls == []


def test_closing_does_not_start_waiting_vector_batches(qtbot, monkeypatch):
    gate = Event()
    calls = []
    host = Host([f"{i}.png" for i in range(100)])
    qtbot.addWidget(host)

    def load(path):
        calls.append(path)
        gate.wait(3)
        return "", (20, 20), [polygon()]

    monkeypatch.setattr(module, "load_polygons_vector", load)
    host._prepare_neighbor_vector_loads(host._neighbor_frame_specs)
    try:
        host._closing = True
        gate.set()
        qtbot.waitUntil(lambda: not host._neighbor_vector_jobs)
        assert len(calls) <= 64
        assert not host._neighbor_vector_waiting
    finally:
        host.current = False
        gate.set()


@pytest.mark.parametrize("invalidate", ["pop", "clear", "switch"])
def test_inflight_completion_cannot_restore_invalidated_vectors(qtbot, monkeypatch, invalidate):
    gate = Event()
    started = Event()
    host = Host(["frame.png"])
    qtbot.addWidget(host)

    def load(path):
        started.set()
        gate.wait(3)
        return "", (20, 20), [polygon()]

    monkeypatch.setattr(module, "load_polygons_vector", load)
    host._neighbor_frame_vectors("frame.png")
    try:
        qtbot.waitUntil(started.is_set)
        if invalidate == "pop":
            host._neighbor_vector_cache.pop("frame.png")
        elif invalidate == "clear":
            host._neighbor_vector_cache.clear()
        else:
            host._neighbor_frame_specs = []
        gate.set()
        qtbot.waitUntil(lambda: not host._neighbor_vector_jobs)
        assert "frame.png" not in host._neighbor_vector_cache
    finally:
        gate.set()


def test_visible_requests_are_bounded_and_memory_edits_win(qtbot, monkeypatch):
    gate = Event()
    calls = []
    host = Host([f"{i}.png" for i in range(10_000)])
    qtbot.addWidget(host)

    def load(path):
        calls.append(path)
        gate.wait(3)
        return "", (20, 20), [polygon()]

    monkeypatch.setattr(module, "load_polygons_vector", load)
    host._prepare_neighbor_vector_loads(host._neighbor_frame_specs)
    try:
        for _ in range(10):
            host._prepare_neighbor_vector_loads(host._neighbor_frame_specs)
        assert len(host._neighbor_vector_jobs) <= 2
        assert len(host._neighbor_vector_cache) <= 64
        assert len(host._neighbor_vector_waiting) == 10_000 - len(host._neighbor_vector_cache)
        host.states["0.png"] = SimpleNamespace(
            recognition_produced=False,
            polygons_dirty=True,
            source_image=np.zeros((40, 30), dtype=np.uint8),
            polygons=[polygon(99)],
        )
        values, size = host._neighbor_frame_vectors("0.png")
        assert [value.id for value in values] == [99] and size == (30, 40)
        beats = []
        QTimer.singleShot(0, lambda: beats.append(True))
        qtbot.waitUntil(lambda: bool(beats))
        host.current = False  # No further batches after the viewport is retired.
        gate.set()
        qtbot.waitUntil(lambda: not host._neighbor_vector_jobs)
        assert len(calls) <= 64
    finally:
        host.current = False
        gate.set()


def test_switch_replaces_waiting_paths_and_starts_new_batches(qtbot, monkeypatch):
    gate = Event()
    started = Event()
    calls = []
    host = Host([f"old-{i}.png" for i in range(100)])
    qtbot.addWidget(host)

    def load(path):
        calls.append(path)
        started.set()
        gate.wait(3)
        return "", (20, 20), [polygon()]

    monkeypatch.setattr(module, "load_polygons_vector", load)
    host._prepare_neighbor_vector_loads(host._neighbor_frame_specs)
    try:
        qtbot.waitUntil(started.is_set)
        host._neighbor_frame_specs = [(1, 0, "new.png")]
        host._prepare_neighbor_vector_loads(host._neighbor_frame_specs)
        gate.set()
        qtbot.waitUntil(lambda: bool(host._neighbor_vector_cache.get("new.png", ([], None))[0]))
        qtbot.waitUntil(lambda: not host._neighbor_vector_jobs)
        assert all(not key.startswith("old-") for key in host._neighbor_vector_cache)
        assert len(calls) <= 65 and calls[-1] == "new.png.cif"
    finally:
        gate.set()


def test_invalidated_pending_read_reloads_and_failures_do_not_loop(qtbot, monkeypatch):
    gate = Event()
    calls = []
    host = Host(["frame.png"])
    qtbot.addWidget(host)

    def load(path):
        calls.append(path)
        if len(calls) == 1:
            gate.wait(3)
            return "", (20, 20), [polygon(1)]
        raise ValueError("Damaged CIF")

    monkeypatch.setattr(module, "load_polygons_vector", load)
    host._neighbor_frame_vectors("frame.png")
    try:
        qtbot.waitUntil(lambda: bool(calls))
        host._neighbor_vector_cache.clear()
        host._neighbor_frame_vectors("frame.png")
        gate.set()
        qtbot.waitUntil(lambda: len(calls) == 2 and not host._neighbor_vector_jobs)
        for _ in range(10):
            assert host._neighbor_frame_vectors("frame.png") == ([], None)
        assert len(calls) == 2
    finally:
        gate.set()


def test_frame_switch_repaints_neighbors_shared_with_pending_old_view(qtbot, monkeypatch):
    gate = Event()
    started = Event()
    host = Host(["shared.png"])
    qtbot.addWidget(host)

    def load(path):
        started.set()
        gate.wait(3)
        return "", (20, 20), [polygon()]

    monkeypatch.setattr(module, "load_polygons_vector", load)
    host._prepare_neighbor_vector_loads(host._neighbor_frame_specs)
    try:
        qtbot.waitUntil(started.is_set)
        host._neighbor_frame_specs = [(2, 0, "shared.png")]
        host._prepare_neighbor_vector_loads(host._neighbor_frame_specs)
        gate.set()
        qtbot.waitUntil(lambda: not host._neighbor_vector_jobs)
        assert host.applies > 0
        host._neighbor_frame_vectors("shared.png")  # Repaint requests the fresh view's data.
        qtbot.waitUntil(lambda: bool(host._neighbor_vector_cache.get("shared.png", ([], None))[0]))
    finally:
        gate.set()


def test_missing_cif_queue_yields_between_small_scheduling_slices(qtbot, monkeypatch):
    import time

    host = Host([f"{i}.png" for i in range(80)])
    qtbot.addWidget(host)
    inspected = []

    def find(path):
        time.sleep(0.001)
        inspected.append(path)
        return None

    monkeypatch.setattr(host, "_find_matching_cif_path", find)
    host._prepare_neighbor_vector_loads(host._neighbor_frame_specs)
    assert len(inspected) < 80
    beats = []
    QTimer.singleShot(0, lambda: beats.append(True))
    qtbot.waitUntil(lambda: bool(beats))
    qtbot.waitUntil(lambda: not host._neighbor_vector_waiting)
    assert len(inspected) == 80 and not host._neighbor_vector_jobs
