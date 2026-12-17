"""Catalog membership of frames inside a published dataset (выборка).

A dataset publication (``frames.dataset.prepare.v1``) carries its composition
in ``manifest/frames.json`` inside the published ZIP blob.  When the server
applies such a publication it records one row per member frame so the matrix
catalog can answer "which frames are in which выборка" without reopening
archives.  The table is portable SQLAlchemy Core (PostgreSQL in production,
sqlite in unit tests); the matching Alembic revision owns the real schema.
"""

from __future__ import annotations

import json
import logging
import zipfile
from datetime import UTC, datetime
from typing import Any, BinaryIO

import sqlalchemy as sa

LOGGER = logging.getLogger(__name__)

MANIFEST_MEMBER = "manifest/frames.json"
# The composition manifest lists frame ids only; anything this large is corrupt.
_MANIFEST_LIMIT_BYTES = 8 * 1024 * 1024


def dataset_member_table(metadata: sa.MetaData) -> sa.Table:
    return sa.Table(
        "dataset_member",
        metadata,
        sa.Column("dataset_artifact_version_id", sa.Text, primary_key=True),
        sa.Column("frame_id", sa.Text, primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


_TABLE = dataset_member_table(sa.MetaData())


def _insert_ignoring_duplicates(dialect_name: str) -> Any:
    if dialect_name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    elif dialect_name == "sqlite":
        from sqlalchemy.dialects.sqlite import insert
    else:
        raise ValueError(f"Unsupported dialect for dataset membership: {dialect_name!r}")
    return insert(_TABLE).on_conflict_do_nothing(
        index_elements=[_TABLE.c.dataset_artifact_version_id, _TABLE.c.frame_id]
    )


def _read_manifest_items(archive: zipfile.ZipFile, version_id: str) -> list[object] | None:
    """Return the manifest items, or None when nothing can be recorded."""
    try:
        info = archive.getinfo(MANIFEST_MEMBER)
    except KeyError:
        # Datasets published by older plugins have no composition manifest.
        LOGGER.debug("Dataset publication %s has no %s member", version_id, MANIFEST_MEMBER)
        return None
    if info.file_size > _MANIFEST_LIMIT_BYTES:
        LOGGER.warning(
            "Dataset manifest of %s exceeds %d bytes", version_id, _MANIFEST_LIMIT_BYTES
        )
        return None
    try:
        with archive.open(info) as source:
            raw = source.read(_MANIFEST_LIMIT_BYTES + 1)
        if len(raw) > _MANIFEST_LIMIT_BYTES:
            raise ValueError("manifest exceeds the size limit")
        payload = json.loads(raw)
    except (OSError, ValueError) as exc:
        LOGGER.warning("Dataset manifest of %s is unreadable: %s", version_id, exc)
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        LOGGER.warning("Dataset manifest of %s has an unexpected shape", version_id)
        return None
    return payload["items"]


def record_dataset_members(
    engine: Any,
    dataset_artifact_version_id: str,
    zip_source: BinaryIO,
    *,
    known_frame_ids: set[str],
) -> int:
    """Insert one ``dataset_member`` row per frame listed in the publication manifest.

    ``zip_source`` is a seekable stream over the published dataset ZIP blob
    (``FilesystemBlobStore.open`` gives exactly that for the version's blob).
    A missing manifest records nothing and is not an error; a malformed
    manifest or a frame id outside ``known_frame_ids`` logs a warning and is
    skipped.  Rows already present for the version are left untouched
    (composite primary key, ON CONFLICT DO NOTHING), so a re-import is safe.
    Returns the number of newly inserted rows.
    """
    try:
        with zipfile.ZipFile(zip_source) as archive:
            items = _read_manifest_items(archive, dataset_artifact_version_id)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        LOGGER.warning(
            "Dataset publication %s is not a readable archive: %s",
            dataset_artifact_version_id, exc,
        )
        return 0
    if items is None:
        return 0
    now = datetime.now(UTC)
    rows: list[dict[str, object]] = []
    for item in items:
        frame_id = item.get("frame_id") if isinstance(item, dict) else None
        if not isinstance(frame_id, str) or not frame_id:
            LOGGER.warning("Dataset manifest of %s contains a member without frame_id",
                           dataset_artifact_version_id)
            continue
        if frame_id not in known_frame_ids:
            LOGGER.warning(
                "Dataset publication %s lists frame %s that is not a job input",
                dataset_artifact_version_id, frame_id,
            )
            continue
        rows.append(
            {
                "dataset_artifact_version_id": dataset_artifact_version_id,
                "frame_id": frame_id,
                "created_at": now,
            }
        )
    if not rows:
        return 0
    with engine.begin() as connection:
        result = connection.execute(_insert_ignoring_duplicates(connection.dialect.name), rows)
    recorded = result.rowcount
    return len(rows) if recorded is None or recorded < 0 else int(recorded)


__all__ = ["MANIFEST_MEMBER", "dataset_member_table", "record_dataset_members"]
