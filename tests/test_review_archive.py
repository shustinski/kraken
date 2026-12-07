from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from test_review_workflow_usecases import Fixture, Reader, Writer

from kraken_manager.application.dto import AcceptReviewCommand, CommitReviewReturnCommand, ExportReviewPackageCommand
from kraken_manager.application.review_workflow import (
    AcceptReviewHandler,
    CommitReviewReturnHandler,
    ExportReviewPackageHandler,
)


def test_archive_keeps_exact_issue_and_each_partial_return(tmp_path):
    from kraken_server.review_archive import sync_review_archive

    fixture = Fixture()
    batch = fixture.create_batch(count=2)
    writer = Writer()
    ExportReviewPackageHandler(fixture.factory, fixture.profiles, fixture.clock, writer)(
        ExportReviewPackageCommand(fixture.context(fixture.manager, "issue"), fixture.project.id, batch.id, 0, "usb")
    )
    paths = tuple(writer.files)
    for revision, content in ((1, b"first correction"), (2, b"second correction")):
        CommitReviewReturnHandler(
            fixture.factory, fixture.profiles, fixture.clock, Reader(writer.manifest, {paths[0]: content})
        )(
            CommitReviewReturnCommand(
                fixture.context(fixture.reviewer, f"return-{revision}"), fixture.project.id, batch.id, revision, "usb"
            )
        )
    service = SimpleNamespace(
        projections=fixture.projections,
        events=fixture.events,
        performer_store=fixture.performers,
        uow_factory=fixture.factory,
    )
    with (
        patch("kraken_server.review_archive.vector_set_directory", return_value=tmp_path),
        patch("kraken_server.review_archive.synchronize_vector_layer"),
    ):
        result = sync_review_archive(service, str(fixture.project.id), str(batch.id))
        archive = Path(result["directory"])
        assert "Reviewer" in archive.name
        assert (archive / "Выдано" / "1_1.cif").read_bytes() == b"base-one"
        assert (archive / "Выдано" / "2_1.cif").read_bytes() == b"base-two"
        assert (archive / "Возврат 01" / "1_1.cif").read_bytes() == b"first correction"
        assert (archive / "Возврат 02" / "1_1.cif").read_bytes() == b"second correction"
        assert not (archive / "Возврат 01" / "2_1.cif").exists()
        assert sync_review_archive(service, str(fixture.project.id), str(batch.id)) == result


def test_unchanged_return_is_archived_and_replay_detects_tampering(tmp_path):
    from kraken_server.review_archive import sync_review_archive
    import pytest

    fixture = Fixture()
    batch = fixture.create_batch()
    writer = Writer()
    ExportReviewPackageHandler(fixture.factory, fixture.profiles, fixture.clock, writer)(
        ExportReviewPackageCommand(fixture.context(fixture.manager, "issue"), fixture.project.id, batch.id, 0, "usb")
    )
    returned_result = CommitReviewReturnHandler(
        fixture.factory, fixture.profiles, fixture.clock, Reader(writer.manifest, writer.files)
    )(CommitReviewReturnCommand(fixture.context(fixture.reviewer, "return"), fixture.project.id, batch.id, 1, "usb"))
    AcceptReviewHandler(fixture.factory, fixture.profiles, fixture.clock)(
        AcceptReviewCommand(
            fixture.context(fixture.manager, "accept"),
            fixture.project.id,
            batch.id,
            returned_result.batch.revision,
            (),
        )
    )
    service = SimpleNamespace(
        projections=fixture.projections,
        events=fixture.events,
        performer_store=fixture.performers,
        uow_factory=fixture.factory,
    )
    with (
        patch("kraken_server.review_archive.vector_set_directory", return_value=tmp_path),
        patch("kraken_server.review_archive.synchronize_vector_layer"),
    ):
        archive = Path(sync_review_archive(service, str(fixture.project.id), str(batch.id))["directory"])
        returned = archive / "Возврат 01" / "1_1.cif"
        assert returned.read_bytes() == b"base-one"
        assert "Manager" in (archive / "Решения.csv").read_text(encoding="utf-8-sig")
        assert fixture.items[0].vector_version_id in (archive / "Выдано.csv").read_text(encoding="utf-8-sig")
        fixture.projections.save_representation(replace(fixture.vector_representation, name="Renamed set"))
        assert Path(sync_review_archive(service, str(fixture.project.id), str(batch.id))["directory"]) == archive
        returned.write_bytes(b"tampered")
        with pytest.raises(ValueError, match="differs"):
            sync_review_archive(service, str(fixture.project.id), str(batch.id))
