"""Approved dataset/model/recognition outputs become usable, verified folders."""

import hashlib
import io
import json
import stat
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from kraken_manager.domain.workflows import PluginFrameOutcome
from kraken_manager.infrastructure.plugin.result_workspace import materialize_plugin_result, remove_plugin_result
from kraken_manager.infrastructure.review.package import ReviewPackageLimits
from kraken_manager.infrastructure.workspace_files import WorkspaceFileService, WorkspaceRegistry
from kraken_manager.workspace import LayerFileBinding, LayerSourceMode


def zip_bytes(members):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members:
            archive.writestr(name, data)
    return stream.getvalue()


@pytest.fixture
def result(tmp_path):
    source, derived = tmp_path / "source", tmp_path / "derived"
    source.mkdir()
    derived.mkdir()
    files = WorkspaceFileService(WorkspaceRegistry(tmp_path / "catalog"))
    binding = files.create_project(
        project_id="project", project_name="Project", source_root=source, derived_root=derived
    )
    job = SimpleNamespace(
        id=str(uuid4()),
        project_id="project",
        layer_id="layer",
        target_representation_id="representation",
        capability="frames.dataset.prepare.v1",
        created_at=datetime(2026, 12, 7, tzinfo=UTC),
    )

    def publish(data, *, name="dataset.zip", role="dataset", media="application/zip", limits=None):
        output = SimpleNamespace(
            output_id="output",
            frame_id="frame",
            outcome=PluginFrameOutcome.SUCCEEDED,
            relative_path=f"outputs/{name}",
            sha256=hashlib.sha256(data).hexdigest(),
            role=role,
            media_type=media,
        )
        manifest = SimpleNamespace(
            job_id=job.id,
            results=(output,),
            parameters_applied={"threshold": 0.5},
            plugin_name="neuralimage",
            plugin_version="1",
        )
        reader = SimpleNamespace(iter_output=lambda *_args: iter((data,)))
        arguments = dict(job=job, layer_name="M1", manifest=manifest, reader=reader, limits=limits)
        return materialize_plugin_result(files, **arguments), arguments

    return SimpleNamespace(files=files, job=job, publish=publish, root=Path(binding.derived_project_dir))


def test_dataset_expands_usable_samples_retains_zip_and_provenance(result):
    content = zip_bytes([("images/sample.png", b"image"), ("cif/sample.cif", b"L M1; E;")])
    path, arguments = result.publish(content)
    assert path.parent == result.root / "dataset" / "M1"
    assert (path / "images/sample.png").read_bytes() == b"image"
    assert (path / "cif/sample.cif").read_bytes() == b"L M1; E;"
    assert (path / "dataset.zip").read_bytes() == content
    receipt = json.loads((path / ".kraken-result.json").read_text(encoding="utf-8"))
    assert receipt["job_id"] == result.job.id
    assert receipt["target_representation_id"] == "representation"
    assert receipt["parameters_applied"] == {"threshold": 0.5}
    assert receipt["outputs"]["dataset.zip"]["sha256"] == hashlib.sha256(content).hexdigest()
    assert materialize_plugin_result(result.files, **arguments) == path


@pytest.mark.parametrize(
    "capability,role,filename",
    [
        ("dataset.model.train.v1", "model", "model.onnx"),
        ("frames.binary-segment.v1", "binary-image", "000001_1_1_0.png"),
        ("frames.binary-segment.v2", "binary", "000001_1_1_0.png"),
        ("frames.binary-segment.v1", "confidence", "000001_1_1_0.jpg"),
    ],
)
def test_model_and_recognition_files_keep_exact_bytes(result, capability, role, filename):
    result.job.capability = capability
    path, _ = result.publish(b"native output", name=filename, role=role, media="application/octet-stream")
    assert path.parent == result.root / "result" / "M1"
    assert (path / filename).read_bytes() == b"native output"


@pytest.mark.parametrize(
    "members",
    [
        [("../outside", b"bad")],
        [("images/X.png", b"one"), ("images/x.png", b"two")],
        [("images", b"file"), ("images/x.png", b"bad")],
        [(".kraken-result.json", b"forged")],
    ],
)
def test_unsafe_archives_never_publish_partial_folder(result, members):
    with pytest.raises((ValueError, OSError)):
        result.publish(zip_bytes(members))
    parent = result.root / "dataset" / "M1"
    assert not parent.exists() or list(parent.iterdir()) == []


def test_symlink_and_zip_bomb_limits_are_rejected(result):
    link = zipfile.ZipInfo("images/link")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with pytest.raises(ValueError):
        result.publish(zip_bytes([(link, b"../../outside")]))
    with pytest.raises(ValueError):
        result.publish(zip_bytes([("images/a.png", b"a" * 100)]), limits=ReviewPackageLimits(max_file_bytes=32))


def test_modified_extracted_file_is_not_overwritten_by_retry(result):
    data = zip_bytes([("images/a.png", b"image"), ("cif/a.cif", b"cif")])
    path, arguments = result.publish(data)
    (path / "cif/a.cif").write_bytes(b"manual edit")
    with pytest.raises(ValueError, match="changed"):
        materialize_plugin_result(result.files, **arguments)
    assert (path / "cif/a.cif").read_bytes() == b"manual edit"


def test_collision_numbering_and_remove_block_late_publication(result):
    data = zip_bytes([("images/a.png", b"image"), ("cif/a.cif", b"cif")])
    first, _ = result.publish(data)
    result.job.id = str(uuid4())
    second, arguments = result.publish(data)
    assert first != second and second.name.endswith(" (2)")
    remove_plugin_result(result.files, project_id="project", job_id=result.job.id)
    assert first.is_dir() and not second.exists()
    assert materialize_plugin_result(result.files, **arguments) is None


def test_native_pytorch_zip_is_not_unpacked_and_archive_caps_do_not_limit_models(result):
    result.job.capability = "dataset.model.train.v1"
    data = zip_bytes([("model/data.pkl", b"native pytorch checkpoint" * 100)])
    path, arguments = result.publish(
        data,
        name="model.pth",
        role="model",
        media="application/octet-stream",
        limits=ReviewPackageLimits(max_file_bytes=8, max_total_bytes=8),
    )
    assert (path / "model.pth").read_bytes() == data
    assert not (path / "model").exists()
    assert materialize_plugin_result(result.files, **arguments) == path


def test_successive_approved_partial_publications_replay_and_delete_together(result):
    result.job.capability = "frames.binary-segment.v1"
    first, first_arguments = result.publish(b"first partial", name="one.png", role="binary-image", media="image/png")
    second, second_arguments = result.publish(b"second partial", name="two.png", role="binary-image", media="image/png")
    third, third_arguments = result.publish(b"full replacement", name="one.png", role="binary-image", media="image/png")
    assert second.parent == first / "Публикации"
    assert second != third
    assert (first / "one.png").read_bytes() == b"first partial"
    assert (second / "two.png").read_bytes() == b"second partial"
    assert (third / "one.png").read_bytes() == b"full replacement"
    for expected, arguments in ((first, first_arguments), (second, second_arguments), (third, third_arguments)):
        assert materialize_plugin_result(result.files, **arguments) == expected
    remove_plugin_result(result.files, project_id="project", job_id=result.job.id)
    assert not first.exists()
    assert materialize_plugin_result(result.files, **third_arguments) is None


def test_forged_receipt_cannot_authorize_changed_expanded_bytes(result):
    path, arguments = result.publish(zip_bytes([("images/a.png", b"image"), ("cif/a.cif", b"cif")]))
    (path / "cif/a.cif").write_bytes(b"changed")
    receipt_path = path / ".kraken-result.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["files"]["cif/a.cif"] = hashlib.sha256(b"changed").hexdigest()
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        materialize_plugin_result(result.files, **arguments)


def test_second_publication_bad_digest_preserves_first(result):
    result.job.capability = "frames.binary-segment.v1"
    first, arguments = result.publish(b"first", name="one.png", role="binary-image", media="image/png")
    arguments["manifest"].results[0].sha256 = hashlib.sha256(b"second").hexdigest()
    with pytest.raises(ValueError, match="SHA-256"):
        materialize_plugin_result(result.files, **arguments)
    assert (first / "one.png").read_bytes() == b"first"
    assert list((first / "Публикации").iterdir()) == []


def test_unrequested_confidence_capability_is_not_materialized(result):
    result.job.capability = "frames.confidence.v1"
    path, _ = result.publish(b"confidence", name="one.jpg", role="confidence", media="image/jpeg")
    assert path is None


def test_registered_layer_name_is_read_inside_publication_lock(result):
    result.files.registry.save_layer(
        "project",
        LayerFileBinding(
            layer_id="layer", layer_name="Renamed", mode=LayerSourceMode.EXTERNAL, image_directory=str(result.root)
        ),
    )
    path, _ = result.publish(zip_bytes([("images/a.png", b"image"), ("cif/a.cif", b"cif")]))
    assert path.parent == result.root / "dataset" / "Renamed"
    assert not (result.root / "dataset" / "M1").exists()


def test_failed_removal_stays_tombstoned_and_can_be_retried(result, monkeypatch):
    from kraken_manager.infrastructure.plugin import result_workspace

    result.job.capability = "dataset.model.train.v1"
    path, arguments = result.publish(b"model", name="model.pth", role="model", media="application/octet-stream")
    original = result_workspace.shutil.rmtree

    def fail_once(directory):
        monkeypatch.setattr(result_workspace.shutil, "rmtree", original)
        raise OSError("busy file")

    monkeypatch.setattr(result_workspace.shutil, "rmtree", fail_once)
    with pytest.raises(OSError, match="busy"):
        remove_plugin_result(result.files, project_id="project", job_id=result.job.id)
    assert path.exists()
    assert materialize_plugin_result(result.files, **arguments) is None
    remove_plugin_result(result.files, project_id="project", job_id=result.job.id)
    assert not path.exists()


def test_delete_rejects_non_individual_registered_path(result):
    result.files.registry.save_plugin_result_directory("project", result.job.id, "result/M1")
    with pytest.raises(ValueError, match="individual"):
        remove_plugin_result(result.files, project_id="project", job_id=result.job.id)
    assert not result.files.registry.plugin_result_removed("project", result.job.id)
