"""Dataset exports carry a composition manifest so Kraken can record members."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from kraken_core.plugin_protocol import PluginFrameInput, PluginJobManifest

from contour.kraken_bridge import ContourKrakenSession

pytestmark = pytest.mark.fast

CIF = b"DS 1 1 1;\nL NM;\n( S 2 2 );\nP 0 0 1 0 1 1;\nDF;\nE\n"


def _session(tmp_path: Path) -> ContourKrakenSession:
    image_a = tmp_path / "a.png"
    image_b = tmp_path / "b.png"
    image_a.write_bytes(b"image-a")
    image_b.write_bytes(b"image-b")
    output = tmp_path / "outputs"
    output.mkdir()
    manifest = PluginJobManifest(
        job_id="composition-job",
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
                relative_path="a.png",
                sha256=hashlib.sha256(image_a.read_bytes()).hexdigest(),
            ),
            PluginFrameInput(
                frame_id="frame-b",
                x=2,
                y=1,
                artifact_version_id="version-b",
                media_type="image/png",
                relative_path="b.png",
                sha256=hashlib.sha256(image_b.read_bytes()).hexdigest(),
            ),
        ),
        parameters={
            "vector_inputs": [
                {
                    "frame_id": "frame-a",
                    "artifact_version_id": "cif-version-a",
                    "sha256": hashlib.sha256(CIF).hexdigest(),
                    "relative_path": "vectors/a.cif",
                },
                {
                    "frame_id": "frame-b",
                    "artifact_version_id": "cif-version-b",
                    "sha256": hashlib.sha256(CIF).hexdigest(),
                    "relative_path": "vectors/b.cif",
                },
            ]
        },
    )
    return ContourKrakenSession(
        manifest, tmp_path, tmp_path / "job.json", tmp_path / "result.json", (image_a, image_b), output
    )


def _export_samples(session: ContourKrakenSession, *stems: str) -> None:
    images = session.output_directory / "images"
    labels = session.output_directory / "cif"
    images.mkdir()
    labels.mkdir()
    for stem in stems:
        (images / f"{stem}.png").write_bytes(f"image-{stem}".encode())
        (labels / f"{stem}.cif").write_bytes(CIF)


def _composition(archive: ZipFile) -> dict:
    return json.loads(archive.read("manifest/frames.json").decode("utf-8"))


def test_dataset_zip_records_known_frames(tmp_path: Path) -> None:
    session = _session(tmp_path)
    _export_samples(session, "a", "b", "extra")

    session._dataset_result()

    with ZipFile(session.output_directory / "dataset.zip") as archive:
        assert set(archive.namelist()) == {
            "images/a.png",
            "images/b.png",
            "images/extra.png",
            "cif/a.cif",
            "cif/b.cif",
            "cif/extra.cif",
            "manifest/frames.json",
        }
        composition = _composition(archive)
    assert composition["schema_version"] == 1
    assert composition["items"] == [
        {"frame_id": "frame-a", "image": "images/a.png", "cif": "cif/a.cif"},
        {"frame_id": "frame-b", "image": "images/b.png", "cif": "cif/b.cif"},
    ]


def test_dataset_manifest_is_regenerated_with_the_archive(tmp_path: Path) -> None:
    session = _session(tmp_path)
    _export_samples(session, "a", "b")
    session._dataset_result()

    (session.output_directory / "images" / "b.png").unlink()
    (session.output_directory / "cif" / "b.cif").unlink()
    session._dataset_result()

    with ZipFile(session.output_directory / "dataset.zip") as archive:
        assert archive.namelist().count("manifest/frames.json") == 1
        composition = _composition(archive)
    assert composition["items"] == [{"frame_id": "frame-a", "image": "images/a.png", "cif": "cif/a.cif"}]


def test_reused_archive_snapshot_gains_no_manifest(tmp_path: Path) -> None:
    session = _session(tmp_path)
    archive_path = session.output_directory / "export.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("cif/a.cif", CIF)
    original_bytes = archive_path.read_bytes()

    session._dataset_result()

    assert archive_path.read_bytes() == original_bytes
    with ZipFile(archive_path) as archive:
        assert "manifest/frames.json" not in archive.namelist()
