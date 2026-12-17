"""Managed dataset-edit sessions: composition wiring, streamed CIF binding, republish.

An edit session is a ``frames.dataset.prepare.v1`` job whose manifest carries
``parameters.edit_of``. The composition is the session's frame set; frames the
user removes via the «Состав выборки» panel leave both the exported archive and
its ``manifest/frames.json``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from kraken_core.plugin_protocol import PluginFrameInput, PluginJobManifest
from PyQt6.QtWidgets import QCheckBox, QMainWindow, QWidget

from contour.kraken_bridge import (
    ContourKrakenSession,
    DatasetCompositionMember,
    KrakenBridgeError,
    prepare_contour_launch,
)

pytestmark = pytest.mark.fast

CIF = b"DS 1 1 1;\nL NM;\n( S 2 2 );\nP 0 0 1 0 1 1;\nDF;\nE\n"


def _inputs() -> tuple[PluginFrameInput, ...]:
    return (
        PluginFrameInput(
            frame_id="frame-a",
            x=1,
            y=1,
            artifact_version_id="version-a",
            media_type="image/png",
            relative_path="inputs/a.png",
            sha256=hashlib.sha256(b"image-a").hexdigest(),
        ),
        PluginFrameInput(
            frame_id="frame-b",
            x=2,
            y=1,
            artifact_version_id="version-b",
            media_type="image/png",
            relative_path="inputs/b.png",
            sha256=hashlib.sha256(b"image-b").hexdigest(),
        ),
    )


def _vectors() -> list[dict[str, str]]:
    return [
        {
            "frame_id": "frame-a",
            "artifact_version_id": "cif-version-a",
            "sha256": hashlib.sha256(CIF).hexdigest(),
            "relative_path": "inputs/vectors/a.cif",
        },
        {
            "frame_id": "frame-b",
            "artifact_version_id": "cif-version-b",
            "sha256": hashlib.sha256(CIF).hexdigest(),
            "relative_path": "inputs/vectors/b.cif",
        },
    ]


def _manifest(*, operation: str = "frames.dataset.prepare.v1", edit_of: object = None) -> PluginJobManifest:
    parameters: dict[str, object] = {"vector_inputs": _vectors()}
    if edit_of is not None:
        parameters["edit_of"] = edit_of
    return PluginJobManifest(
        job_id="edit-job",
        operation=operation,
        project_id="project",
        layer_id="layer",
        actor_id="actor",
        target_representation_id="target",
        inputs=_inputs(),
        parameters=parameters,
    )


def _staged_root(tmp_path: Path) -> Path:
    (tmp_path / "inputs" / "vectors").mkdir(parents=True)
    (tmp_path / "inputs" / "a.png").write_bytes(b"image-a")
    (tmp_path / "inputs" / "b.png").write_bytes(b"image-b")
    (tmp_path / "inputs" / "vectors" / "a.cif").write_bytes(CIF)
    (tmp_path / "inputs" / "vectors" / "b.cif").write_bytes(CIF)
    return tmp_path


EDIT_OF = {
    "artifact_version_id": "11111111-1111-1111-1111-111111111111",
    "artifact_series_id": "22222222-2222-2222-2222-222222222222",
}


def _load_staged(tmp_path: Path, manifest: PluginJobManifest) -> ContourKrakenSession:
    root = _staged_root(tmp_path)
    job = root / "job.json"
    job.write_text(manifest.to_json(), encoding="utf-8")
    return ContourKrakenSession.load(job_manifest=job, result_manifest=root / "result.json", staging_root=root)


def _direct_session(tmp_path: Path, manifest: PluginJobManifest) -> ContourKrakenSession:
    output = tmp_path / "outputs"
    output.mkdir(exist_ok=True)
    return ContourKrakenSession(
        manifest,
        tmp_path,
        tmp_path / "job.json",
        tmp_path / "result.json",
        (tmp_path / "inputs" / "a.png", tmp_path / "inputs" / "b.png"),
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


def _composition(archive: ZipFile) -> dict:
    return json.loads(archive.read("manifest/frames.json").decode("utf-8"))


class _CompositionEditor(QWidget):
    """Minimal widget surface the bridge needs plus composition-panel hooks."""

    def __init__(self) -> None:
        super().__init__()
        self._batch_processor = SimpleNamespace(is_running=False)
        self.dataset_mode_checkbox = QCheckBox()
        self.setup_calls: list[list[DatasetCompositionMember]] = []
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


# --- edit session identity and composition -----------------------------------


def test_edit_of_manifest_is_recognized_as_dataset_edit(tmp_path) -> None:
    session = _load_staged(tmp_path, _manifest(edit_of=EDIT_OF))
    assert session.is_dataset_edit is True


@pytest.mark.parametrize("edit_of", [None, {}, {"artifact_series_id": "x"}])
def test_dataset_prepare_without_edit_of_is_not_an_edit(tmp_path, edit_of) -> None:
    session = _load_staged(tmp_path, _manifest(edit_of=edit_of))
    assert session.is_dataset_edit is False


def test_vectorize_job_with_edit_of_is_not_an_edit(tmp_path) -> None:
    session = _load_staged(tmp_path, _manifest(operation="frames.vectorize.v1", edit_of=EDIT_OF))
    assert session.is_dataset_edit is False


def test_composition_lists_every_frame_input_with_coordinates(tmp_path) -> None:
    session = _load_staged(tmp_path, _manifest(edit_of=EDIT_OF))
    members = session.composition_members()
    assert [member.stem for member in members] == ["a", "b"]
    assert [member.frame_id for member in members] == ["frame-a", "frame-b"]
    assert [(member.x, member.y) for member in members] == [(1, 1), (2, 1)]
    assert [member.image_path for member in members] == [str(path) for path in session.input_paths]


# --- streamed edit sessions reuse the existing CIF->frame binding -------------


def test_streamed_edit_session_binds_pinned_cifs_to_their_frames(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("KRAKEN_ASSET_TOKEN", "secret")

    payloads = {
        "inputs/a.png": b"image-a",
        "inputs/b.png": b"image-b",
        "inputs/vectors/a.cif": CIF,
        "inputs/vectors/b.cif": CIF,
    }

    class _StubAssetSource:
        def __init__(self, *, base_url, job_id, inputs, token):
            self.inputs = inputs

        @contextmanager
        def open(self, relative_path, *, profile=None):
            yield io.BytesIO(payloads[relative_path])

    # Loading an edit session unpacks the composition through the asset stream;
    # the stub keeps this binding test offline like before.
    monkeypatch.setattr("contour.kraken_bridge.ServerAssetSource", _StubAssetSource)
    root = tmp_path
    manifest = _manifest(edit_of=EDIT_OF)
    parameters = dict(manifest.parameters)
    parameters["input_transport"] = "server"
    parameters["server_url"] = "http://kraken.invalid"
    streamed = PluginJobManifest(
        job_id=manifest.job_id,
        operation=manifest.operation,
        project_id=manifest.project_id,
        layer_id=manifest.layer_id,
        actor_id=manifest.actor_id,
        target_representation_id=manifest.target_representation_id,
        inputs=manifest.inputs,
        parameters=parameters,
    )
    job = root / "job.json"
    job.write_text(streamed.to_json(), encoding="utf-8")
    session = ContourKrakenSession.load(job_manifest=job, result_manifest=root / "result.json", staging_root=root)

    assert session.is_dataset_edit is True
    assert session.server_source is not None
    vector_input = session.server_source.inputs["inputs/vectors/a.cif"]
    assert vector_input.media_type == "chemical/x-cif"
    assert vector_input.frame_id == "frame-a"
    assert session.vector_paths == (root / "inputs" / "vectors" / "a.cif", root / "inputs" / "vectors" / "b.cif")


# --- launch keeps the persist path: --dataset-dir enables dataset mode --------


def test_edit_session_launch_targets_the_dataset_directory(tmp_path) -> None:
    root = _staged_root(tmp_path)
    job = root / "job.json"
    job.write_text(_manifest(edit_of=EDIT_OF).to_json(), encoding="utf-8")

    session, controlled = prepare_contour_launch(
        [
            "--kraken-job-manifest",
            str(job),
            "--kraken-result-manifest",
            str(root / "result.json"),
            "--kraken-staging-root",
            str(root),
        ]
    )

    assert isinstance(session, ContourKrakenSession) and session.is_dataset_edit
    # --dataset-dir is what makes the presenter enable dataset mode, so edits
    # keep persisting into the dataset copy for re-export.
    assert controlled[controlled.index("--dataset-dir") + 1] == str(session.output_directory)


# --- attach wires the panel only for edit sessions -----------------------------


def test_attach_edit_session_populates_panel_and_ensures_dataset_mode(tmp_path) -> None:
    session = _load_staged(tmp_path, _manifest(edit_of=EDIT_OF))
    editor = _CompositionEditor()
    window = _AttachWindow(editor)

    session.attach_return_action(window)

    assert editor.setup_calls == [list(session.composition_members())]
    assert editor.setup_edit_flags == [True]
    assert editor.dataset_mode_checkbox.isChecked() is True
    assert callable(editor._dataset_composition_remove_handler)


def test_attach_edit_session_enables_dataset_mode_even_when_off(tmp_path) -> None:
    session = _load_staged(tmp_path, _manifest(edit_of=EDIT_OF))
    editor = _CompositionEditor()
    editor.dataset_mode_checkbox.setChecked(False)
    window = _AttachWindow(editor)

    session.attach_return_action(window)

    assert editor.dataset_mode_checkbox.isChecked() is True


def test_attach_non_edit_dataset_session_wires_the_empty_composition(tmp_path) -> None:
    session = _load_staged(tmp_path, _manifest())
    editor = _CompositionEditor()
    window = _AttachWindow(editor)

    session.attach_return_action(window)

    # A create session shows the panel too; nothing has been exported yet.
    assert editor.setup_calls == [[]]
    assert editor.setup_edit_flags == [False]
    assert callable(editor._dataset_composition_remove_handler)
    assert callable(editor._dataset_composition_provider)
    # Dataset mode is not forced in a create session.
    assert editor.dataset_mode_checkbox.isChecked() is False


# --- republish excludes dropped members from the archive and manifest ---------


def test_dropped_member_files_are_deleted_and_row_excluded(tmp_path) -> None:
    session = _direct_session(tmp_path, _manifest(edit_of=EDIT_OF))
    _export_samples(session, "a", "b")

    session.drop_dataset_member("b")

    assert not (session.output_directory / "images" / "b.png").exists()
    assert not (session.output_directory / "cif" / "b.cif").exists()
    assert (session.output_directory / "images" / "a.png").exists()
    assert session.excluded_stems == {"b"}


def test_republish_archive_and_manifest_skip_dropped_members(tmp_path) -> None:
    session = _direct_session(tmp_path, _manifest(edit_of=EDIT_OF))
    _export_samples(session, "a", "b")
    session.drop_dataset_member("b")

    session._dataset_result()

    with ZipFile(session.output_directory / "dataset.zip") as archive:
        assert set(archive.namelist()) == {"images/a.png", "cif/a.cif", "manifest/frames.json"}
        composition = _composition(archive)
    assert composition["items"] == [{"frame_id": "frame-a", "image": "images/a.png", "cif": "cif/a.cif"}]


def test_republish_skips_dropped_files_written_back_by_persistence(tmp_path) -> None:
    session = _direct_session(tmp_path, _manifest(edit_of=EDIT_OF))
    _export_samples(session, "a", "b")
    session.drop_dataset_member("b")
    # Persistence of the still-open frame writes its copy back to the folder.
    _export_samples(session, "b")

    session._dataset_result()

    with ZipFile(session.output_directory / "dataset.zip") as archive:
        assert "images/b.png" not in archive.namelist()
        assert "cif/b.cif" not in archive.namelist()
        composition = _composition(archive)
    assert [item["frame_id"] for item in composition["items"]] == ["frame-a"]


def test_export_after_dropping_every_member_reports_empty_selection(tmp_path) -> None:
    session = _direct_session(tmp_path, _manifest(edit_of=EDIT_OF))
    _export_samples(session, "a", "b")
    session.drop_dataset_member("a")
    session.drop_dataset_member("b")

    with pytest.raises(KrakenBridgeError, match="Выборка пуста"):
        session._dataset_result()


def test_export_without_any_sample_reports_empty_selection(tmp_path) -> None:
    session = _direct_session(tmp_path, _manifest())
    (session.output_directory / "images").mkdir()
    (session.output_directory / "cif").mkdir()

    with pytest.raises(KrakenBridgeError, match="Выборка пуста"):
        session._dataset_result()


# --- Task-1 review minors pinned ------------------------------------------------


def test_manifest_frame_is_stored_without_deflate(tmp_path) -> None:
    session = _direct_session(tmp_path, _manifest(edit_of=EDIT_OF))
    _export_samples(session, "a")

    session._dataset_result()

    with ZipFile(session.output_directory / "dataset.zip") as archive:
        assert archive.getinfo("manifest/frames.json").compress_type == ZIP_STORED
        assert archive.getinfo("images/a.png").compress_type == ZIP_DEFLATED


def test_vector_input_disagreeing_with_image_frame_raises(tmp_path) -> None:
    manifest = _manifest(edit_of=EDIT_OF)
    conflicting = dict(manifest.parameters)
    conflicting["vector_inputs"] = [
        {
            "frame_id": "frame-other",
            "artifact_version_id": "cif-version-a",
            "sha256": hashlib.sha256(CIF).hexdigest(),
            "relative_path": "inputs/vectors/a.cif",
        },
    ]
    conflicted = PluginJobManifest(
        job_id=manifest.job_id,
        operation=manifest.operation,
        project_id=manifest.project_id,
        layer_id=manifest.layer_id,
        actor_id=manifest.actor_id,
        target_representation_id=manifest.target_representation_id,
        inputs=manifest.inputs,
        parameters=conflicting,
    )
    session = _direct_session(tmp_path, conflicted)
    _export_samples(session, "a")

    with pytest.raises(KrakenBridgeError, match="disagrees"):
        session._dataset_result()


def test_exported_stems_matching_no_manifest_frame_yield_empty_items(tmp_path) -> None:
    session = _direct_session(tmp_path, _manifest(edit_of=EDIT_OF))
    _export_samples(session, "unknown1", "unknown2")

    session._dataset_result()

    with ZipFile(session.output_directory / "dataset.zip") as archive:
        assert {"images/unknown1.png", "images/unknown2.png"} <= set(archive.namelist())
        composition = _composition(archive)
    assert composition["items"] == []


def test_case_mismatched_exported_stem_still_matches_its_frame(tmp_path) -> None:
    upper = PluginJobManifest(
        job_id="edit-job",
        operation="frames.dataset.prepare.v1",
        project_id="project",
        layer_id="layer",
        actor_id="actor",
        target_representation_id="target",
        inputs=(
            PluginFrameInput(
                frame_id="frame-a",
                x=1,
                y=1,
                artifact_version_id="version-a",
                media_type="image/png",
                relative_path="inputs/A.png",
                sha256=hashlib.sha256(b"image-a").hexdigest(),
            ),
        ),
        parameters={"edit_of": EDIT_OF},
    )
    session = _direct_session(tmp_path, upper)
    _export_samples(session, "a")

    session._dataset_result()

    with ZipFile(session.output_directory / "dataset.zip") as archive:
        composition = _composition(archive)
    assert composition["items"] == [{"frame_id": "frame-a", "image": "images/a.png", "cif": "cif/a.cif"}]


# --- C1: an edit session republishes the whole edited composition --------------

THREE = ("a", "b", "c")
IMAGE_BYTES = {"a": b"image-a", "b": b"image-b", "c": b"image-c"}


def _three_member_manifest() -> PluginJobManifest:
    inputs: list[PluginFrameInput] = []
    vectors: list[dict[str, str]] = []
    for index, stem in enumerate(THREE, start=1):
        inputs.append(
            PluginFrameInput(
                frame_id=f"frame-{stem}",
                x=index,
                y=1,
                artifact_version_id=f"version-{stem}",
                media_type="image/png",
                relative_path=f"inputs/{stem}.png",
                sha256=hashlib.sha256(IMAGE_BYTES[stem]).hexdigest(),
            )
        )
        vectors.append(
            {
                "frame_id": f"frame-{stem}",
                "artifact_version_id": f"cif-version-{stem}",
                "sha256": hashlib.sha256(CIF).hexdigest(),
                "relative_path": f"inputs/vectors/{stem}.cif",
            }
        )
    return PluginJobManifest(
        job_id="edit-job",
        operation="frames.dataset.prepare.v1",
        project_id="project",
        layer_id="layer",
        actor_id="actor",
        target_representation_id="target",
        inputs=tuple(inputs),
        parameters={"vector_inputs": vectors, "edit_of": EDIT_OF},
    )


def _stage_three(root: Path) -> None:
    (root / "inputs" / "vectors").mkdir(parents=True)
    for stem in THREE:
        (root / "inputs" / f"{stem}.png").write_bytes(IMAGE_BYTES[stem])
        (root / "inputs" / "vectors" / f"{stem}.cif").write_bytes(CIF)


def _load_edit_session(root: Path) -> ContourKrakenSession:
    job = root / "job.json"
    job.write_text(_three_member_manifest().to_json(), encoding="utf-8")
    return ContourKrakenSession.load(
        job_manifest=job, result_manifest=root / "result.json", staging_root=root
    )


def _edit_member(session: ContourKrakenSession, stem: str) -> None:
    # What dataset-mode persistence writes when the user edits one frame.
    (session.output_directory / "images" / f"{stem}.png").write_bytes(b"redrawn-" + stem.encode())
    (session.output_directory / "cif" / f"{stem}.cif").write_bytes(b"edited " + stem.encode() + b" cif\n")


def test_edit_session_load_unpacks_the_edited_version(tmp_path) -> None:
    _stage_three(tmp_path)
    session = _load_edit_session(tmp_path)

    for stem in THREE:
        assert (session.output_directory / "images" / f"{stem}.png").read_bytes() == IMAGE_BYTES[stem]
        assert (session.output_directory / "cif" / f"{stem}.cif").read_bytes() == CIF


def test_seed_keeps_files_written_by_an_interrupted_run(tmp_path) -> None:
    _stage_three(tmp_path)
    images = tmp_path / "outputs" / "images"
    images.mkdir(parents=True)
    (images / "a.png").write_bytes(b"earlier-redraw")

    session = _load_edit_session(tmp_path)

    assert (session.output_directory / "images" / "a.png").read_bytes() == b"earlier-redraw"
    assert (session.output_directory / "images" / "b.png").read_bytes() == IMAGE_BYTES["b"]


def test_republish_after_editing_one_of_three_keeps_every_untouched_member(tmp_path) -> None:
    _stage_three(tmp_path)
    session = _load_edit_session(tmp_path)
    _edit_member(session, "b")

    session._dataset_result()

    with ZipFile(session.output_directory / "dataset.zip") as archive:
        assert set(archive.namelist()) == {
            *(f"images/{stem}.png" for stem in THREE),
            *(f"cif/{stem}.cif" for stem in THREE),
            "manifest/frames.json",
        }
        # Untouched members are byte-identical to the edited version's files.
        assert archive.read("images/a.png") == IMAGE_BYTES["a"]
        assert archive.read("images/c.png") == IMAGE_BYTES["c"]
        assert archive.read("cif/a.cif") == CIF
        assert archive.read("cif/c.cif") == CIF
        assert archive.read("images/b.png") == b"redrawn-b"
        composition = _composition(archive)
    assert composition["items"] == [
        {"frame_id": f"frame-{stem}", "image": f"images/{stem}.png", "cif": f"cif/{stem}.cif"}
        for stem in THREE
    ]


def test_republish_after_removing_one_of_three_publishes_the_remaining_two(tmp_path) -> None:
    _stage_three(tmp_path)
    session = _load_edit_session(tmp_path)
    _edit_member(session, "b")
    session.drop_dataset_member("c")

    session._dataset_result()

    with ZipFile(session.output_directory / "dataset.zip") as archive:
        assert set(archive.namelist()) == {
            "images/a.png",
            "images/b.png",
            "cif/a.cif",
            "cif/b.cif",
            "manifest/frames.json",
        }
        composition = _composition(archive)
    assert composition["items"] == [
        {"frame_id": "frame-a", "image": "images/a.png", "cif": "cif/a.cif"},
        {"frame_id": "frame-b", "image": "images/b.png", "cif": "cif/b.cif"},
    ]


def test_edit_session_seeds_streamed_members_from_the_server(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("KRAKEN_ASSET_TOKEN", "secret")
    payloads = {
        "inputs/a.png": b"stream-a",
        "inputs/b.png": b"stream-b",
        "inputs/vectors/a.cif": CIF,
        "inputs/vectors/b.cif": CIF,
    }

    class _StubAssetSource:
        def __init__(self, *, base_url, job_id, inputs, token):
            self.inputs = inputs

        @contextmanager
        def open(self, relative_path, *, profile=None):
            yield io.BytesIO(payloads[relative_path])

    monkeypatch.setattr("contour.kraken_bridge.ServerAssetSource", _StubAssetSource)
    manifest = _manifest(edit_of=EDIT_OF)
    parameters = dict(manifest.parameters)
    parameters["input_transport"] = "server"
    parameters["server_url"] = "http://kraken.invalid"
    streamed = PluginJobManifest(
        job_id=manifest.job_id,
        operation=manifest.operation,
        project_id=manifest.project_id,
        layer_id=manifest.layer_id,
        actor_id=manifest.actor_id,
        target_representation_id=manifest.target_representation_id,
        inputs=manifest.inputs,
        parameters=parameters,
    )
    job = tmp_path / "job.json"
    job.write_text(streamed.to_json(), encoding="utf-8")

    session = ContourKrakenSession.load(
        job_manifest=job, result_manifest=tmp_path / "result.json", staging_root=tmp_path
    )

    # Nothing was staged on disk: the seeds came through the authenticated stream.
    assert (session.output_directory / "images" / "a.png").read_bytes() == b"stream-a"
    assert (session.output_directory / "images" / "b.png").read_bytes() == b"stream-b"
    assert (session.output_directory / "cif" / "a.cif").read_bytes() == CIF
    assert (session.output_directory / "cif" / "b.cif").read_bytes() == CIF


def test_closing_an_edit_session_without_returning_publishes_nothing(tmp_path) -> None:
    _stage_three(tmp_path)
    session = _load_edit_session(tmp_path)
    _edit_member(session, "b")

    assert session.publish_saved_results() is False
    assert not session.result_manifest_path.exists()
