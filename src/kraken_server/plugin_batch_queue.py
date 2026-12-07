"""Transactional queue operations for a project job with independently leased batches."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from itertools import batched

import sqlalchemy as sa

from kraken_core.plugin_protocol import PluginResultManifest
from kraken_manager.domain.workflows import PluginJobManifestV1
from kraken_manager.infrastructure.filesystem._codec import decode_model, encode_model
from .outbox import enqueue_notice
from .plugin_batches import combine_results, ordered_batch_outputs

BATCH_STATES = ("batch_wait", "batch_ready", "batch_import")


def enqueue_batches(gateway, parent, children):
    payload = {
        "kind": "compute_batch_group",
        "job_id": parent.job_id,
        "project_id": parent.project_id,
        "capability": parent.capability,
        "actor_principal_id": parent.actor_principal_id,
        "parameters": {"compute_host_ids": list(parent.parameters["compute_host_ids"])},
        "children": [child.job_id for child in children],
        "manifest_sha256": sha256(
            json.dumps(encode_model(parent), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    with gateway.engine.begin() as connection:
        created = gateway._insert_queue_payload(
            connection,
            parent.job_id,
            parent.project_id,
            payload,
            state="batch_wait",
            execution_state={"progress": {"completed": 0, "total": len(parent.inputs)}},
        )
        if not created:
            return
        # One transaction exposes the complete set. Stable creation order makes
        # the first lease take the first frames even on coarse system clocks.
        created_at = datetime.now(UTC)
        for group in batched(children, 256):
            rows = []
            for child in group:
                rows.append(
                    dict(
                        job_id=child.job_id,
                        project_id=parent.project_id,
                        state="queued",
                        payload={**encode_model(child), "batch_parent_id": parent.job_id},
                        lease_attempts=0,
                        created_at=created_at,
                        updated_at=created_at,
                    )
                )
                created_at += timedelta(microseconds=1)
            connection.execute(gateway.jobs.insert(), rows)


def cancel_batches(connection, gateway, row):
    ids = [row.job_id, *row.payload["children"]]
    for group in batched(ids, 512):
        connection.execute(
            gateway.jobs.update()
            .where(gateway.jobs.c.job_id.in_(group), gateway.jobs.c.state.in_((*BATCH_STATES, "queued", "leased")))
            .values(
                state="cancelled", lease_owner=None, lease_claim=None, lease_until=None, updated_at=datetime.now(UTC)
            )
        )
    enqueue_notice(connection, str(row.project_id), "job.state_changed", "job", str(row.job_id))


def finish_batch(connection, gateway, payload, parent, *, failed):
    if parent.state != "batch_wait":
        raise PermissionError("Compute job is no longer active")
    if not failed:
        publications = (
            connection.execute(
                sa.select(gateway.publications.c.payload).where(gateway.publications.c.job_id == payload["job_id"])
            )
            .scalars()
            .all()
        )
        if len(publications) != 1:
            raise ValueError("Compute batch requires one final publication")
        result = PluginResultManifest.from_dict(publications[0])
        outputs = ordered_batch_outputs(decode_model(PluginJobManifestV1, payload), result)
        stored = dict(
            connection.execute(
                sa.select(gateway.outputs.c.output_id, gateway.outputs.c.sha256).where(
                    gateway.outputs.c.job_id == payload["job_id"]
                )
            )
            .tuples()
            .all()
        )
        if any(stored.get(output.output_id) != output.sha256 for output in outputs):
            raise ValueError("Compute batch output is absent or has a different hash")
    progress = (parent.execution_state or {}).get("progress", {})
    completed = int(progress.get("completed", 0)) + len(payload["inputs"])
    total = int(progress["total"])
    state = "batch_ready" if completed == total else "batch_wait"
    connection.execute(
        gateway.jobs.update()
        .where(gateway.jobs.c.job_id == parent.job_id)
        .values(
            state=state,
            execution_state={"progress": {"completed": completed, "total": total}},
            updated_at=datetime.now(UTC),
        )
    )
    enqueue_notice(connection, str(parent.project_id), "job.state_changed", "job", str(parent.job_id))
    return {"batch_completed": not failed, "parent_job_id": str(parent.job_id)}


def _prepare_import(gateway, connection, parent):
    ids = parent.payload["children"]
    children = {
        row.job_id: row
        for group in batched(ids, 512)
        for row in connection.execute(sa.select(gateway.jobs).where(gateway.jobs.c.job_id.in_(group))).mappings()
    }
    publications = {
        row.job_id: row
        for group in batched(ids, 512)
        for row in connection.execute(
            sa.select(
                gateway.publications.c.job_id, gateway.publications.c.payload, gateway.publications.c.compute_host_id
            ).where(gateway.publications.c.job_id.in_(group))
        )
    }
    results = []
    for identifier in ids:
        row = children[identifier]
        child = decode_model(PluginJobManifestV1, row.payload)
        if row.state == "failed":
            result = PluginResultManifest(
                job_id=identifier,
                outcome="failed",
                plugin_id="kraken-agent",
                plugin_version="1",
                errors=(row.last_error or "Batch execution failed",),
                completed_at=row.updated_at.isoformat(),
            )
        elif row.state == "completed":
            publication = publications[identifier]
            result = PluginResultManifest.from_dict(publication.payload)
            result = replace(
                result,
                applied_parameters={
                    **result.applied_parameters,
                    "compute_host_id": publication.compute_host_id,
                },
            )
        else:
            raise RuntimeError("An unfinished batch cannot be imported")
        results.append((child, result))
    try:
        combined = combine_results(parent.job_id, results)
    except ValueError as error:
        combined = PluginResultManifest(
            job_id=parent.job_id, outcome="failed", plugin_id="kraken-agent", plugin_version="1", errors=(str(error),)
        )
    now = datetime.now(UTC)
    uploaded = {
        (row.job_id, row.output_id): row
        for group in batched(ids, 512)
        for row in connection.execute(sa.select(gateway.outputs).where(gateway.outputs.c.job_id.in_(group))).mappings()
    }
    output_rows = []
    for item in combined.outputs:
        reference = uploaded[tuple(item.output_id.split(":", 1))]
        output_rows.append(
            dict(
                job_id=parent.job_id,
                output_id=item.output_id,
                sha256=reference.sha256,
                size_bytes=reference.size_bytes,
                created_at=now,
            )
        )
    if output_rows:
        connection.execute(gateway.outputs.insert(), output_rows)
    connection.execute(
        gateway.publications.insert().values(
            job_id=parent.job_id,
            publication_id=sha256(combined.to_json().encode()).hexdigest(),
            payload=combined.to_dict(),
            created_at=now,
        )
    )
    connection.execute(
        gateway.jobs.update().where(gateway.jobs.c.job_id == parent.job_id).values(state="batch_import", updated_at=now)
    )


def reconcile_batches(gateway, importer):
    """The final import is idempotent across process death between the two database commits."""
    with gateway.engine.connect() as connection:
        ids = (
            connection.execute(
                sa.select(gateway.jobs.c.job_id).where(gateway.jobs.c.state.in_(("batch_ready", "batch_import")))
            )
            .scalars()
            .all()
        )
    for identifier in ids:
        try:
            with gateway.engine.begin() as connection:
                parent = (
                    connection.execute(
                        sa.select(gateway.jobs)
                        .where(gateway.jobs.c.job_id == identifier)
                        .with_for_update(skip_locked=True)
                    )
                    .mappings()
                    .one_or_none()
                )
                if parent is not None and parent.state == "batch_ready":
                    _prepare_import(gateway, connection, parent)
            with gateway.engine.begin() as connection:
                parent = connection.execute(
                    sa.select(gateway.jobs.c.state, gateway.jobs.c.project_id)
                    .where(gateway.jobs.c.job_id == identifier)
                    .with_for_update(skip_locked=True)
                ).one_or_none()
                if parent is None or parent.state != "batch_import":
                    continue
                publications = gateway._stored_publications(identifier)
                importer(identifier, publications)
                state = "failed" if publications[0]["outcome"] == "failed" else "completed"
                connection.execute(
                    gateway.jobs.update()
                    .where(gateway.jobs.c.job_id == identifier)
                    .values(state=state, updated_at=datetime.now(UTC))
                )
                enqueue_notice(connection, str(parent.project_id), "job.state_changed", "job", str(identifier))
        except Exception:
            logging.getLogger(__name__).exception("Compute job %s awaits result import", identifier)
