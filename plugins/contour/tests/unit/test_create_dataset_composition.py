"""Dataset-create sessions: «Состав выборки» shows the composition as it is built.

A create session is a plain ``frames.dataset.prepare.v1`` job (no
``parameters.edit_of``). Its composition is whatever the user has exported into
``outputs/images`` + ``outputs/cif`` so far: rows appear live after every
export, and removing a row deletes the exported copies without excluding the
stem — a later re-export legitimately adds the frame back.
"""

from __future__ import annotations

import hashlib
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from kraken_core.plugin_protocol import PluginFrameInput, PluginJobManifest
from PyQt6.QtWidgets import QCheckBox, QMainWindow, QWidget

from contour.kraken_bridge import ContourKrakenSession

pytestmark = pytest.mark.fast

CIF = b"DS 1 1 1;\nL NM;\n( S 2 2 );\nP 0 0 1 0 1 1;\nDF;\nE\n"

EDIT_OF = {
    "artifact_version_id": "11111111-1111-1111-1111-111111111111",
    "artifact_series_id": "22222222-2222-2222-2222-222222222222",
}


def _manifest(*, edit_of: object = None) -> PluginJobManifest:
    # Declared (b, a) so coordinate ordering must reorder the composition rows.
    inputs = (
        PluginFrameInput(
            frame_id="frame-b",
            x=2,
            y=1,
            artifact_version_id="version-b",
            media_type="image/png",
            relative_path="inputs/b.png",
            sha256=hashlib.sha256(b"image-b").hexdigest(),
        ),
        PluginFrameInput(
            frame_id="frame-a",
            x=1,
            y=1,
            artifact_version_id="version-a",
            media_type="image/png",
            relative_path="inputs/a.png",
            sha256=hashlib.sha256(b"image-a").hexdigest(),
        ),
    )
    parameters: dict[str, object] = {}
    if edit_of is not None:
        parameters["edit_of"] = edit_of
    return PluginJobManifest(
        job_id="create-job",
        operation="frames.dataset.prepare.v1",
        project_id="project",
        layer_id="layer",
        actor_id="actor",
        target_representation_id="target",
        inputs=inputs,
        parameters=parameters,
    )


def _session(tmp_path, manifest: PluginJobManifest | None = None) -> ContourKrakenSession:
    output = tmp_path / "outputs"
    output.mkdir(exist_ok=True)
    return ContourKrakenSession(
        manifest or _manifest(),
        tmp_path,
        tmp_path / "job.json",
        tmp_path / "result.json",
        (tmp_path / "inputs" / "b.png", tmp_path / "inputs" / "a.png"),
        output,
    )


def _export_samples(session: ContourKrakenSession, *stems: str) -> None:
    images = session.output_directory / "images"
    labels = session.output_directory / "cif"
    images.mkdir(exist_ok=True)
    labels.mkdir(exist_ok=True)
    for stem in stems:
        (images / f"{stem}.png").write_bytes(f"image-{stem}".encode())
        (labels / f"{stem}.cif").write_bytes(CIF)


def _export_image_only(session: ContourKrakenSession, *stems: str) -> None:
    images = session.output_directory / "images"
    images.mkdir(exist_ok=True)
    for stem in stems:
        (images / f"{stem}.png").write_bytes(f"image-{stem}".encode())


class _CompositionEditor(QWidget):
    """Minimal widget surface the bridge needs plus composition-panel hooks."""

    def __init__(self) -> None:
        super().__init__()
        self._batch_processor = SimpleNamespace(is_running=False)
        self.dataset_mode_checkbox = QCheckBox()
        self.setup_calls: list[list[object]] = []
        self.setup_edit_flags: list[object] = []
        self.loaded_images: list[list[str]] = []

    def setup_dataset_composition(self, members) -> None:
        self.setup_calls.append(list(members))
        # Captured during the call: the bridge must set the mode flag first.
        self.setup_edit_flags.append(getattr(self, "_dataset_composition_is_edit", None))

    def load_images(self, paths, **_kwargs) -> None:
        self.loaded_images.append(list(paths))


class _AttachWindow(QMainWindow):
    def __init__(self, editor: _CompositionEditor) -> None:
        super().__init__()
        self._widget = editor


# --- create-mode composition rows ----------------------------------------------


def test_create_composition_is_empty_before_any_export(tmp_path) -> None:
    session = _session(tmp_path)

    assert session.composition_members() == ()


def test_create_composition_lists_exported_pairs_by_coordinate(tmp_path) -> None:
    session = _session(tmp_path)
    _export_samples(session, "b", "a")

    members = session.composition_members()

    assert [member.stem for member in members] == ["a", "b"]
    assert [(member.x, member.y) for member in members] == [(1, 1), (2, 1)]
    assert [member.frame_id for member in members] == ["frame-a", "frame-b"]
    # Mapped rows carry the workspace INPUT path so double-click opens the frame.
    assert members[0].image_path == str(tmp_path / "inputs" / "a.png")
    assert all(member.has_cif for member in members)


def test_create_composition_shows_image_exported_without_label(tmp_path) -> None:
    session = _session(tmp_path)
    _export_samples(session, "a")
    _export_image_only(session, "b")

    members = session.composition_members()

    assert [member.stem for member in members] == ["a", "b"]
    assert [member.has_cif for member in members] == [True, False]


def test_create_composition_places_unmapped_stems_last_alphabetically(tmp_path) -> None:
    session = _session(tmp_path)
    _export_samples(session, "a", "zz", "cc", "b")

    members = session.composition_members()

    assert [member.stem for member in members] == ["a", "b", "cc", "zz"]
    unmapped = [member for member in members if member.frame_id == ""]
    assert [member.stem for member in unmapped] == ["cc", "zz"]
    # Unmapped rows cannot activate a workspace frame.
    assert all(member.image_path == "" for member in unmapped)


def test_create_composition_keeps_label_only_stems_without_image(tmp_path) -> None:
    # The union keeps a CIF-only stem visible so the user sees the odd state.
    session = _session(tmp_path)
    _export_samples(session, "a")
    labels = session.output_directory / "cif"
    (labels / "stray.cif").write_bytes(CIF)

    members = session.composition_members()

    assert [member.stem for member in members] == ["a", "stray"]
    assert [member.has_cif for member in members] == [True, True]


def test_create_composition_skips_hidden_and_non_image_files(tmp_path) -> None:
    # Windows Explorer drops desktop.ini (hidden) into every folder; thumbnails
    # and notes must not become phantom composition rows.
    session = _session(tmp_path)
    _export_samples(session, "a")
    images = session.output_directory / "images"
    (images / "desktop.ini").write_text("[.ShellClassInfo]\n", encoding="utf-8")
    (images / ".thumb.png").write_bytes(b"thumb")
    (images / "notes.txt").write_text("notes", encoding="utf-8")

    members = session.composition_members()

    assert [member.stem for member in members] == ["a"]


# --- create-mode removal ---------------------------------------------------------


def test_create_delete_removes_exported_files_without_excluding(tmp_path) -> None:
    session = _session(tmp_path)
    _export_samples(session, "a", "b")

    session.drop_dataset_member("a")

    assert not (session.output_directory / "images" / "a.png").exists()
    assert not (session.output_directory / "cif" / "a.cif").exists()
    assert (session.output_directory / "images" / "b.png").exists()
    # A create session must not exclude: re-export is a legitimate re-add.
    assert session.excluded_stems == set()
    assert [member.stem for member in session.composition_members()] == ["b"]


def test_create_reexport_after_delete_readds_the_row(tmp_path) -> None:
    session = _session(tmp_path)
    _export_samples(session, "a")
    session.drop_dataset_member("a")

    _export_samples(session, "a")

    assert [member.stem for member in session.composition_members()] == ["a"]


def test_edit_delete_still_excludes_from_composition(tmp_path) -> None:
    session = _session(tmp_path, _manifest(edit_of=EDIT_OF))
    _export_samples(session, "a", "b")

    session.drop_dataset_member("a")

    assert session.excluded_stems == {"a"}
    # Refreshed edit rows are the members minus removed ones.
    assert [member.stem for member in session.composition_members()] == ["b"]


# --- attach wires the panel for create sessions -----------------------------------


def test_attach_create_session_populates_panel_and_keeps_dataset_mode_free(tmp_path) -> None:
    session = _session(tmp_path)
    _export_samples(session, "a")
    editor = _CompositionEditor()
    window = _AttachWindow(editor)

    session.attach_return_action(window)

    assert editor.setup_calls == [list(session.composition_members())]
    assert editor.setup_edit_flags == [False]
    assert callable(editor._dataset_composition_remove_handler)
    assert callable(editor._dataset_composition_provider)
    # Unlike the edit session, a create session never forces dataset mode on.
    assert editor.dataset_mode_checkbox.isChecked() is False


def test_attach_create_session_reveals_empty_composition(tmp_path) -> None:
    session = _session(tmp_path)
    editor = _CompositionEditor()
    window = _AttachWindow(editor)

    session.attach_return_action(window)

    assert editor.setup_calls == [[]]


def test_attach_vectorize_session_never_wires_the_panel(tmp_path) -> None:
    manifest = PluginJobManifest(
        job_id="vectorize-job",
        operation="frames.vectorize.v1",
        project_id="project",
        layer_id="layer",
        actor_id="actor",
        target_representation_id="target",
        inputs=_manifest().inputs,
        parameters={},
    )
    session = _session(tmp_path, manifest)
    editor = _CompositionEditor()
    window = _AttachWindow(editor)

    session.attach_return_action(window)

    assert editor.setup_calls == []
    assert not hasattr(editor, "_dataset_composition_remove_handler")
    assert not hasattr(editor, "_dataset_composition_provider")
