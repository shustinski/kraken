"""Dataset publications record their frame membership in the catalog."""

from __future__ import annotations

import io
import json
import logging
import zipfile
from uuid import uuid4

import pytest
import sqlalchemy as sa

from kraken_server.dataset_members import dataset_member_table, record_dataset_members

LOGGER = "kraken_server.dataset_members"


def _engine():
    engine = sa.create_engine("sqlite://")
    table = dataset_member_table(sa.MetaData())
    table.create(engine)
    return engine, table


def _dataset_zip(manifest: str | None) -> io.BytesIO:
    """A dataset publication blob shaped like the Contour export (Task 1)."""
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        if manifest is not None:
            archive.writestr(
                "manifest/frames.json",
                manifest,
            )
        archive.writestr("images/a.png", b"pixels")
        archive.writestr("cif/a.cif", b"contour")
    stream.seek(0)
    return stream


def _manifest(*frame_ids: str) -> str:
    return json.dumps(
        {
            "schema_version": 1,
            "items": [
                {"frame_id": frame_id, "image": f"images/{index}.png", "cif": f"cif/{index}.cif"}
                for index, frame_id in enumerate(frame_ids)
            ],
        }
    )


def test_full_manifest_writes_one_row_per_member() -> None:
    engine, table = _engine()
    version_id, first, second = str(uuid4()), str(uuid4()), str(uuid4())
    recorded = record_dataset_members(
        engine, version_id, _dataset_zip(_manifest(first, second)),
        known_frame_ids={first, second},
    )
    assert recorded == 2
    with engine.connect() as connection:
        rows = connection.execute(sa.select(table).order_by(table.c.frame_id)).mappings().all()
    assert [str(row["dataset_artifact_version_id"]) for row in rows] == [version_id, version_id]
    assert sorted(str(row["frame_id"]) for row in rows) == sorted([first, second])
    assert all(row["created_at"] is not None for row in rows)


def test_zip_without_manifest_records_nothing_without_error() -> None:
    engine, table = _engine()
    recorded = record_dataset_members(
        engine, str(uuid4()), _dataset_zip(None), known_frame_ids={str(uuid4())}
    )
    assert recorded == 0
    with engine.connect() as connection:
        assert connection.execute(sa.select(sa.func.count()).select_from(table)).scalar_one() == 0


def test_unknown_frame_id_is_skipped_and_valid_members_are_kept(caplog) -> None:
    engine, table = _engine()
    known, stranger = str(uuid4()), str(uuid4())
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        recorded = record_dataset_members(
            engine, str(uuid4()), _dataset_zip(_manifest(known, stranger)),
            known_frame_ids={known},
        )
    assert recorded == 1
    with engine.connect() as connection:
        written = [
            str(row)
            for row in connection.execute(sa.select(table.c.frame_id)).scalars().all()
        ]
    assert written == [known]
    assert stranger in caplog.text


def test_malformed_manifest_records_nothing_with_warning(caplog) -> None:
    engine, table = _engine()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        recorded = record_dataset_members(
            engine, str(uuid4()), _dataset_zip("{not json"), known_frame_ids={str(uuid4())}
        )
    assert recorded == 0
    with engine.connect() as connection:
        assert connection.execute(sa.select(sa.func.count()).select_from(table)).scalar_one() == 0
    assert caplog.records


@pytest.mark.parametrize("broken", [json.dumps([]), json.dumps({"schema_version": 1})])
def test_manifest_with_unusable_shape_records_nothing_with_warning(caplog, broken: str) -> None:
    engine, table = _engine()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        recorded = record_dataset_members(
            engine, str(uuid4()), _dataset_zip(broken), known_frame_ids={str(uuid4())}
        )
    assert recorded == 0
    with engine.connect() as connection:
        assert connection.execute(sa.select(sa.func.count()).select_from(table)).scalar_one() == 0
    assert caplog.records


def test_repeated_import_does_not_duplicate_rows() -> None:
    engine, table = _engine()
    version_id, first, second = str(uuid4()), str(uuid4()), str(uuid4())
    known = {first, second}
    assert record_dataset_members(
        engine, version_id, _dataset_zip(_manifest(first, second)), known_frame_ids=known
    ) == 2
    # A retried import re-records the same publication; membership must not duplicate.
    record_dataset_members(
        engine, version_id, _dataset_zip(_manifest(first, second)), known_frame_ids=known
    )
    with engine.connect() as connection:
        rows = connection.execute(
            sa.select(table.c.dataset_artifact_version_id, table.c.frame_id)
        ).all()
    assert sorted(rows) == sorted([(version_id, first), (version_id, second)])


def test_same_frame_in_two_publications_is_recorded_separately() -> None:
    engine, table = _engine()
    frame = str(uuid4())
    first_version, second_version = str(uuid4()), str(uuid4())
    record_dataset_members(
        engine, first_version, _dataset_zip(_manifest(frame)), known_frame_ids={frame}
    )
    record_dataset_members(
        engine, second_version, _dataset_zip(_manifest(frame)), known_frame_ids={frame}
    )
    with engine.connect() as connection:
        assert connection.execute(sa.select(sa.func.count()).select_from(table)).scalar_one() == 2


def test_dataset_publication_import_records_membership(tmp_path, monkeypatch) -> None:
    """The full publication application path records membership and is retry-safe."""
    import hashlib
    from types import SimpleNamespace

    from kraken_core.plugin_protocol import PluginFrameOutput, PluginResultManifest
    from test_server_workspace_inputs_parts.desktop_job import _desktop_job

    server, local, _session, project, _layer, _target, _gateway, job = _desktop_job(
        tmp_path, "frames.dataset.prepare.v1"
    )
    # Membership recording is under test; workspace materialization is covered elsewhere.
    monkeypatch.setattr(
        "kraken_server.persistent_services_parts.import_agent_result.materialize_plugin_result",
        lambda *_args, **_kwargs: tmp_path,
    )
    frame_ids = [
        str(coordinate.frame_id(project.id))
        for coordinate in local.plugin_jobs()[0].selection.iter_coordinates()
    ]
    assert frame_ids
    content = _dataset_zip(_manifest(*frame_ids)).getvalue()
    stored = server.uow_factory.blobs.put((content,)).blob
    manifest = PluginResultManifest(
        job_id=str(job["id"]),
        outcome="succeeded",
        plugin_id="Contour",
        plugin_version="1",
        outputs=(
            PluginFrameOutput(
                output_id=str(uuid4()),
                frame_id=frame_ids[0],
                relative_path="outputs/dataset.zip",
                sha256=hashlib.sha256(content).hexdigest(),
                media_type="application/zip",
                role="dataset",
            ),
        ),
    )
    server.agent_gateway = SimpleNamespace(
        publications_for=lambda *_: [manifest.to_dict()],
        output_blob=lambda *_: stored,
        completed_publications_for=lambda *_: [manifest.to_dict()],
    )
    engine = sa.create_engine("sqlite://")
    table = dataset_member_table(sa.MetaData())
    table.create(engine)
    server.engine = engine

    imported = server.import_agent_result(str(job["id"]), object())
    assert imported["versions"]
    with engine.connect() as connection:
        written = connection.execute(sa.select(table.c.frame_id)).scalars().all()
    assert sorted(written) == sorted(frame_ids)

    # A retried import re-applies the same publication; membership must not duplicate.
    server.import_agent_result(str(job["id"]), object())
    with engine.connect() as connection:
        assert connection.execute(sa.select(sa.func.count()).select_from(table)).scalar_one() == len(frame_ids)


def test_publication_without_manifest_leaves_membership_empty(tmp_path, monkeypatch) -> None:
    """Datasets from older plugins have no composition manifest; the import still succeeds."""
    import hashlib
    from types import SimpleNamespace

    from kraken_core.plugin_protocol import PluginFrameOutput, PluginResultManifest
    from test_server_workspace_inputs_parts.desktop_job import _desktop_job

    server, local, _session, project, _layer, _target, _gateway, job = _desktop_job(
        tmp_path, "frames.dataset.prepare.v1"
    )
    monkeypatch.setattr(
        "kraken_server.persistent_services_parts.import_agent_result.materialize_plugin_result",
        lambda *_args, **_kwargs: tmp_path,
    )
    frame_ids = [
        str(coordinate.frame_id(project.id))
        for coordinate in local.plugin_jobs()[0].selection.iter_coordinates()
    ]
    content = _dataset_zip(None).getvalue()
    stored = server.uow_factory.blobs.put((content,)).blob
    manifest = PluginResultManifest(
        job_id=str(job["id"]),
        outcome="succeeded",
        plugin_id="Contour",
        plugin_version="1",
        outputs=(
            PluginFrameOutput(
                output_id=str(uuid4()),
                frame_id=frame_ids[0],
                relative_path="outputs/dataset.zip",
                sha256=hashlib.sha256(content).hexdigest(),
                media_type="application/zip",
                role="dataset",
            ),
        ),
    )
    server.agent_gateway = SimpleNamespace(
        publications_for=lambda *_: [manifest.to_dict()],
        output_blob=lambda *_: stored,
        completed_publications_for=lambda *_: [manifest.to_dict()],
    )
    engine = sa.create_engine("sqlite://")
    table = dataset_member_table(sa.MetaData())
    table.create(engine)
    server.engine = engine

    imported = server.import_agent_result(str(job["id"]), object())
    assert imported["versions"]
    with engine.connect() as connection:
        assert connection.execute(sa.select(sa.func.count()).select_from(table)).scalar_one() == 0
