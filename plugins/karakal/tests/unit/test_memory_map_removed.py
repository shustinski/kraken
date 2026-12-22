"""Memory-map feature removed: modules/UI gone; lattice matching kept for sparse cells."""

from __future__ import annotations

import importlib
import pickle
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from karakal.app.project_controller import RESULT_FIELDS, VIEW_FIELDS
from karakal.core import frame_lattice as fl
from karakal.core.frame_lattice import MemoryMapConfig, Pitch, Seam, match_frames, read_frame_sites
from karakal.core.memory_map import MemoryMap
from karakal.core.project_store import RESULTS_FILE, VIEW_FILE, read_results, write_results


def test_memory_map_ui_and_export_modules_gone() -> None:
    for name in (
        "karakal.ui.memory_map_panel",
        "karakal.ui.memory_map_export_dialog",
        "karakal.ui.memory_map_seams_dialog",
        "karakal.app.memory_map_controller",
        "karakal.core.memory_map_export",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)


def test_assemble_and_build_memory_map_removed() -> None:
    import karakal.core.memory_map as mm

    assert not hasattr(mm, "assemble_memory_map")
    assert not hasattr(mm, "build_memory_map")
    assert not hasattr(mm, "with_block_roles")


def test_project_fields_drop_memory_map() -> None:
    assert "memory_map" not in RESULT_FIELDS
    assert "memory_map_signature" not in RESULT_FIELDS
    assert "memory_map_roles" not in VIEW_FIELDS


def _dump_like_legacy_memory_map_project(folder) -> None:
    """Write results/view pickles whose nested lattice types GLOBAL to ``memory_map`` (old path)."""

    # Temporarily claim the old module path so the blob matches pre-cut projects.
    remapped = ("Pitch", "Seam", "FrameSites")
    previous = {name: getattr(fl, name).__module__ for name in remapped}
    for name in remapped:
        getattr(fl, name).__module__ = "karakal.core.memory_map"
    try:
        mmap = MemoryMap(
            mode="ones",
            pitch=Pitch(10.0, 10.0),
            field=np.zeros((2, 2), np.uint8),
            source=np.full((2, 2), -1, np.int32),
            blocks=(),
            frames=(),
            seams=(Seam(0, 1, "right", "bits", (1.0, 0.0), 1.0, 32, 0.1),),
        )
        # Empty FrameSites also goes through the remapped class (not stored on MemoryMap,
        # but must pickle/unpickle under memory_map like old site caches could).
        from karakal.core.frame_lattice import FrameSites

        sites = FrameSites(
            frame_id="f",
            shape=(2, 2),
            x=np.zeros(0, np.float64),
            y=np.zeros(0, np.float64),
            state=np.zeros(0, np.uint8),
            group=np.zeros(0, np.int16),
            phases=(),
        )
        results = {
            "tab": {
                "memory_map": mmap,
                "memory_map_signature": ("legacy",),
                "grid_inspection_results_ready": True,
                "_legacy_sites": sites,
            }
        }
        view = {
            "tab": {
                "memory_map_roles": {(0, 0, 1, 1): True},
                "grid_matrix_fill_mode": "dirt",
            }
        }
        probe = BytesIO()
        pickle.dump(results, probe)
        assert b"frame_lattice" not in probe.getvalue(), "legacy blob must GLOBAL memory_map, not frame_lattice"
        write_results(folder, results, RESULTS_FILE)
        write_results(folder, view, VIEW_FILE)
    finally:
        for name, module in previous.items():
            getattr(fl, name).__module__ = module


def _apply_project_tab_fields(state, results: dict, view: dict) -> None:
    """Same filter as ProjectController open path (RESULT_FIELDS / VIEW_FIELDS)."""

    for name, value in dict(results.get("tab") or {}).items():
        if name in RESULT_FIELDS:
            setattr(state, name, value)
    for name, value in dict(view.get("tab") or {}).items():
        if name in VIEW_FIELDS:
            setattr(state, name, value)


def test_legacy_memory_map_pickle_still_loads(tmp_path) -> None:
    """Old projects embed MemoryMap under karakal.core.memory_map.* — stubs + field filter keep open safe."""

    _dump_like_legacy_memory_map_project(tmp_path)
    raw = (tmp_path / RESULTS_FILE).read_bytes()
    assert b"frame_lattice" not in raw

    results = read_results(tmp_path, RESULTS_FILE)
    view = read_results(tmp_path, VIEW_FILE)
    assert isinstance(results["tab"]["memory_map"], MemoryMap)
    assert results["tab"]["memory_map"].pitch == Pitch(10.0, 10.0)
    assert results["tab"]["memory_map_signature"] == ("legacy",)

    state = SimpleNamespace()
    _apply_project_tab_fields(state, results, view)
    assert not hasattr(state, "memory_map")
    assert not hasattr(state, "memory_map_signature")
    assert not hasattr(state, "memory_map_roles")
    assert not hasattr(state, "_legacy_sites")
    assert state.grid_inspection_results_ready is True
    assert state.grid_matrix_fill_mode == "dirt"


def test_frame_lattice_api_still_callable() -> None:
    mask = np.zeros((40, 40), np.uint8)
    sites = read_frame_sites(mask, None, Pitch(20.0, 20.0), frame_id="f", config=MemoryMapConfig())
    assert sites is not None
    assert sites.shape == (40, 40)
    assert callable(match_frames)


def test_main_ui_has_no_memory_map_tab(tmp_path, qtbot) -> None:
    from PyQt6.QtCore import QSettings

    from karakal.app.main_window import KarakalWidget

    widget = KarakalWidget(settings=QSettings(str(tmp_path / "karakal.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(widget)
    assert not hasattr(widget, "memory_map_panel")
    assert getattr(widget, "_presenter", None) is not None
    assert not hasattr(widget._presenter, "_memory_map_controller")
    assert hasattr(widget, "dirt_controls")
    assert hasattr(widget, "grid_inspection_matrix_view")
    assert hasattr(widget, "grid_matrix_fill_combo")
