"""PostgreSQL-backed gateway and lease protocol for remote Kraken agents."""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from kraken_manager.domain.workflows import PluginJobManifestV1
from kraken_manager.domain.artifacts import BlobRef
from kraken_manager.application.dto import StoredContent
from kraken_manager.infrastructure.filesystem._codec import decode_model, encode_model

from .agent_auth import AgentIdentity, PostgresAgentTokenStore
from . import compute_hosts
from .agent_resources import QueueAdmission, QueueResourceBudget, requested_resources, validate_telemetry
from .outbox import enqueue_notice

DESKTOP_CAPABILITIES = frozenset(
    {
        "frames.vectorize.v1",
        "frames.dataset.prepare.v1",
        "dataset.model.train.v1",
        "frames.binary-segment.v2",
        "frames.confidence.v1",
    }
)


class PostgresAgentGateway:
    def __init__(
        self,
        engine: Any,
        tokens: PostgresAgentTokenStore,
        blobs: Any,
        *,
        resource_budget: QueueResourceBudget | None = None,
    ) -> None:
        import sqlalchemy as sa

        self.engine = engine
        self.tokens = tokens
        self.blobs = blobs
        self.metadata = sa.MetaData()
        self.jobs = sa.Table(
            "background_jobs",
            self.metadata,
            sa.Column("job_id", sa.Uuid(as_uuid=False), primary_key=True),
            sa.Column("project_id", sa.Uuid(as_uuid=False), nullable=False),
            sa.Column("state", sa.Text, nullable=False),
            sa.Column("payload", sa.JSON, nullable=False),
            sa.Column("lease_owner", sa.Text),
            sa.Column("lease_host_id", sa.Text),
            sa.Column("lease_resources", sa.JSON(none_as_null=True)),
            sa.Column("lease_claim", sa.Text),
            sa.Column("telemetry", sa.JSON),
            sa.Column("execution_state", sa.JSON),
            sa.Column("lease_until", sa.DateTime(timezone=True)),
            sa.Column("lease_attempts", sa.Integer, nullable=False),
            sa.Column("last_error", sa.Text),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        self.admission = QueueAdmission(self.jobs, resource_budget or QueueResourceBudget.from_environment())
        self.profiles = compute_hosts.profile_table(self.metadata)
        # Job payloads are immutable after enqueue and can list every frame.
        # Download of one frame must not reload and revalidate that document.
        self._job_manifest_cache: dict[str, tuple[str, str, Any]] = {}
        self._job_manifest_lock = threading.Lock()
        self.publications = sa.Table(
            "agent_job_publications",
            self.metadata,
            sa.Column("publication_id", sa.Text, primary_key=True),
            sa.Column("job_id", sa.Uuid(as_uuid=False), primary_key=True),
            sa.Column("compute_host_id", sa.Text),
            sa.Column("payload", sa.JSON, nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        self.outputs = sa.Table(
            "agent_job_outputs",
            self.metadata,
            sa.Column("job_id", sa.Uuid(as_uuid=False), primary_key=True),
            sa.Column("output_id", sa.Text, primary_key=True),
            sa.Column("sha256", sa.Text, nullable=False),
            sa.Column("size_bytes", sa.BigInteger, nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )

    def is_available(self, capability: str, protocol_version: str) -> bool:
        return protocol_version == "1.0" and (
            capability in DESKTOP_CAPABILITIES or self.tokens.has_capability(capability)
        )

    def desktop_identity(self, job_id: str, principal_id: str) -> tuple[AgentIdentity, str]:
        import sqlalchemy as sa

        with self.engine.connect() as connection:
            payload = connection.execute(
                sa.select(self.jobs.c.payload).where(self.jobs.c.job_id == job_id)
            ).scalar_one_or_none()
        if (
            payload is None
            or str(payload.get("actor_principal_id", "")) != principal_id
            or payload.get("parameters", {}).get("execution_host") != "desktop"
            or payload.get("capability") not in DESKTOP_CAPABILITIES
        ):
            raise PermissionError("Only the initiating user can run this interactive desktop job")
        return (
            AgentIdentity(f"desktop:{principal_id}", "Kraken desktop", frozenset({payload["capability"]})),
            str(payload["project_id"]),
        )

    @staticmethod
    def validate_compute_request(capability, parameters):
        from .plugin_batches import compute_batch_size
        return compute_batch_size(capability, parameters)

    def submit(self, manifest: PluginJobManifestV1) -> None:
        from .plugin_batches import build_batches, unique_input_stems
        from .plugin_batch_queue import enqueue_batches

        size = self.validate_compute_request(manifest.capability, manifest.parameters)
        if size is not None:
            manifest = unique_input_stems(manifest)
            if len(manifest.inputs) > size:
                enqueue_batches(self, manifest, build_batches(manifest, size))
                return
        self._submit_payload(str(manifest.job_id), str(manifest.project_id), encode_model(manifest))

    def submit_analysis(self, partition, *, actor_id, resources=None) -> None:
        from kraken_core.analysis_run_protocol import AnalysisPartitionJobManifest
        from kraken_manager.domain.common import validate_uuid

        if not isinstance(partition, AnalysisPartitionJobManifest):
            raise TypeError("Analysis queue requires the native partition manifest")
        parameters = {}
        if resources is not None:
            parameters["execution_resources"] = (
                resources.to_dict() if hasattr(resources, "to_dict") else dict(resources)
            )
        payload = dict(
            kind="analysis",
            capability="karakal.analyze.v1",
            project_id=partition.project_id,
            actor_principal_id=validate_uuid(str(actor_id)),
            parameters=parameters,
            native_manifest=partition.to_payload(),
        )
        self._submit_payload(str(partition.job_id), str(partition.project_id), payload)

    def submit_stitch(self, manifest) -> None:
        from kraken_core.plugin_protocol import PluginJobManifestV2
        if not isinstance(manifest, PluginJobManifestV2) or manifest.operation != "layer.stitch.v1":
            raise ValueError("Stitch queue requires a native layer.stitch.v1 manifest")
        owner = manifest.parameters.get("_pipeline")
        resources = {"cpu": 1, "gpu": 0, "memory_mb": 512} if owner is None else owner["resources"]
        self._submit_payload(manifest.job_id, manifest.project_id, {
            "kind": "stitch", "capability": manifest.operation, "project_id": manifest.project_id,
            "actor_principal_id": manifest.actor_id,
            "parameters": {"execution_resources": resources},
            "native_manifest": manifest.to_dict(),
        })

    def reconcile_imported_stitch(self, request) -> None:
        """Canonical accepted receipt wins after a lost queue completion commit."""
        import sqlalchemy as sa
        from kraken_core.plugin_protocol import PluginJobManifestV2
        if request.state != "imported" or request.output is None or request.receipt_sha256 is None:
            raise ValueError("Queue settlement requires an accepted canonical mosaic receipt")
        with self.engine.begin() as connection:
            self.admission.lock(connection)
            row = connection.execute(sa.select(self.jobs).where(self.jobs.c.job_id == request.job_id).with_for_update()).mappings().one_or_none()
            if row is None:
                return
            payload = row["payload"]
            if payload.get("kind") != "stitch" or PluginJobManifestV2.from_dict(payload["native_manifest"]).to_json() != request.manifest_json:
                raise ValueError("Queue job differs from the canonical accepted stitch request")
            if row["state"] != "completed":
                connection.execute(sa.update(self.jobs).where(self.jobs.c.job_id == request.job_id).values(
                    state="completed", lease_owner=None, lease_claim=None, lease_until=None, last_error=None, updated_at=datetime.now(UTC)))
                enqueue_notice(connection, str(row["project_id"]), "job.state_changed", "job", request.job_id)

    def _submit_payload(self, job_id, project_id, payload) -> None:
        with self.engine.begin() as connection:
            self._insert_queue_payload(connection, job_id, project_id, payload)

    def _insert_queue_payload(self, connection, job_id, project_id, payload, *, state="queued", execution_state=None):
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        requested_resources(payload.get("parameters", {}))
        now = datetime.now(UTC)
        inserted = connection.execute(
            pg_insert(self.jobs)
            .values(
                job_id=job_id,
                project_id=project_id,
                state=state,
                execution_state=execution_state,
                payload=payload,
                lease_owner=None,
                lease_until=None,
                lease_attempts=0,
                last_error=None,
                created_at=now,
                updated_at=now,
            )
            .on_conflict_do_nothing(index_elements=[self.jobs.c.job_id])
            .returning(self.jobs.c.job_id)
        )
        import sqlalchemy as sa

        stored = connection.execute(sa.select(self.jobs.c.payload).where(self.jobs.c.job_id == job_id)).scalar_one()
        if json.dumps(stored, sort_keys=True, separators=(",", ":")) != json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ):
            raise ValueError("Job ID was already enqueued with a different immutable manifest")
        is_new = inserted.scalar_one_or_none() is not None
        if is_new:
            enqueue_notice(connection, project_id, "job.state_changed", "job", job_id)
        return is_new

    def cancel(self, job_id: object) -> None:
        """Stop a queued or leased agent, and ignore a queue row that is already finished.

        Domain jobs can stay open after the worker publishes a partial result and
        the queue row moves to completed, failed, or cancelled. Cancelling that
        domain job must not fail just because there is nothing left to stop.
        """
        import sqlalchemy as sa

        terminal = {"cancelled", "completed", "failed"}
        with self.engine.begin() as connection:
            row = connection.execute(
                sa.select(self.jobs.c.job_id, self.jobs.c.state, self.jobs.c.project_id, self.jobs.c.payload)
                .where(self.jobs.c.job_id == str(job_id)).with_for_update()
            ).one_or_none()
            if row is None or row.state in terminal:
                return
            if row.payload.get("kind") == "compute_batch_group":
                from .plugin_batch_queue import cancel_batches
                cancel_batches(connection, self, row)
                return
            result = connection.execute(
                sa.update(self.jobs)
                .where(
                    self.jobs.c.job_id == str(job_id),
                    self.jobs.c.state.in_(("queued", "leased")),
                )
                .values(
                    state="cancelled",
                    lease_owner=None,
                    lease_until=None,
                    updated_at=datetime.now(UTC),
                )
            )
            if result.rowcount == 1:
                enqueue_notice(connection, str(row.project_id), "job.state_changed", "job", str(job_id))
                return
            state = connection.execute(
                sa.select(self.jobs.c.state).where(self.jobs.c.job_id == str(job_id))
            ).scalar_one_or_none()
        if state is None or state in terminal:
            return
        raise RuntimeError("Agent job is not cancellable")

    def record_presence(self, agent: AgentIdentity, payload: dict[str, Any]) -> list[str]:
        with self.engine.begin() as connection:
            return compute_hosts.register_profile(connection, self.profiles, agent, payload,
                                                  tokens=getattr(self.tokens, "tokens", None))

    def _busy_hosts(self, now: datetime):
        import sqlalchemy as sa

        return sa.select(self.jobs.c.lease_host_id).where(
            self.jobs.c.state == "leased", self.jobs.c.lease_until > now, self.jobs.c.lease_host_id.is_not(None),
        )

    def compute_hosts(self) -> list[dict[str, Any]]:
        import sqlalchemy as sa

        now = datetime.now(UTC)
        profiles = self.profiles.c
        with self.engine.connect() as connection:
            busy = profiles.host_id.in_(self._busy_hosts(now)).label("busy")
            rows = connection.execute(sa.select(
                profiles.host_id, profiles.plugin_id, profiles.hostname, profiles.hardware,
                profiles.resources, profiles.capabilities, profiles.last_seen, profiles.token_id, busy,
            ).order_by(profiles.hostname, profiles.host_id, profiles.plugin_id)).mappings().all()
            tokens = getattr(self.tokens, "tokens", None)
            revoked = set() if tokens is None else set(connection.scalars(
                sa.select(tokens.c.token_id).where(tokens.c.revoked_at.is_not(None))
            ))
        hosts = []
        for record in rows:
            host = dict(record)
            last_seen = compute_hosts.utc_timestamp(host["last_seen"])
            occupied = host.pop("busy")
            if host.pop("token_id") in revoked or now - last_seen > compute_hosts.PROFILE_TTL:
                host["state"] = "offline"
            else:
                host["state"] = "busy" if occupied else "ready"
            host["last_seen"] = last_seen.isoformat()
            hosts.append(host)
        return hosts

    def lease(self, agent: AgentIdentity, *, seconds: int = 60, job_id: str | None = None,
              host_id: str | None = None, plugin_id: str | None = None) -> dict[str, Any] | None:
        import sqlalchemy as sa

        pooled = host_id is not None or plugin_id is not None
        capabilities = agent.capabilities
        if pooled:
            host_id, plugin_id = compute_hosts.profile_identity(host_id, plugin_id, agent)
            capabilities = capabilities.intersection(compute_hosts.PLUGIN_OPERATIONS[plugin_id])
        with self.engine.begin() as connection:
            self.admission.lock(connection)
            if pooled:
                compute_hosts.lock_host(connection, host_id)
            now = datetime.now(UTC)
            reservation = None
            if pooled:
                profiles = self.profiles.c
                profile = connection.execute(sa.select(profiles.token_id, profiles.resources, profiles.last_seen,
                                                       profiles.capabilities).where(
                    profiles.host_id == host_id, profiles.plugin_id == plugin_id,
                )).one_or_none()
                if profile is None or profile.token_id != agent.token_id:
                    raise PermissionError("Register this machine profile before requesting work")
                if now - compute_hosts.utc_timestamp(profile.last_seen) > compute_hosts.PROFILE_TTL:
                    return None
                if connection.scalar(self._busy_hosts(now).where(self.jobs.c.lease_host_id == host_id).limit(1)):
                    return None
                reservation = compute_hosts.capacity(profile.resources)
                capabilities = capabilities.intersection(profile.capabilities)
            lease_until = now + timedelta(seconds=max(15, min(int(seconds), 300)))
            active, used = 0, {}
            usage_loaded = self.admission.budget is None
            host = self.jobs.c.payload["parameters"]["execution_host"].as_string()
            actor = self.jobs.c.payload["actor_principal_id"].as_string()
            statement = sa.select(self.jobs).where(
                self.jobs.c.payload["capability"].as_string().in_(capabilities),
                sa.or_(
                    host.is_(None),
                    host != "desktop",
                    actor == agent.token_id.removeprefix("desktop:")
                    if agent.token_id.startswith("desktop:")
                    else sa.false(),
                ),
                sa.or_(
                    sa.and_(
                        self.jobs.c.state == "queued",
                        sa.or_(self.jobs.c.lease_until.is_(None), self.jobs.c.lease_until < now),
                    ),
                    sa.and_(self.jobs.c.state == "leased", self.jobs.c.lease_until < now),
                ),
            )
            selected = self.jobs.c.payload["parameters"]["compute_host_ids"].as_string()
            if not pooled:
                statement = statement.where(selected.is_(None))
            elif connection.dialect.name == "postgresql":
                from sqlalchemy.dialects.postgresql import JSONB

                statement = statement.where(sa.cast(selected, JSONB).contains([host_id]))
            else:
                hosts = sa.func.json_each(selected).table_valued("value")
                statement = statement.where(sa.exists(sa.select(1).select_from(hosts).where(hosts.c.value == host_id)))
            if job_id is not None:
                statement = statement.where(self.jobs.c.job_id == job_id)
            cursor = None
            row = None
            # A fast worker may immediately ask for another small batch. Only
            # lock its candidate so simultaneous hosts can take the next ones.
            page_size = 1 if pooled else 100
            while row is None:
                page = statement
                if cursor is not None:
                    page = page.where(sa.tuple_(self.jobs.c.created_at, self.jobs.c.job_id) > cursor)
                candidates = (
                    connection.execute(
                        page.order_by(self.jobs.c.created_at, self.jobs.c.job_id)
                        .with_for_update(skip_locked=True)
                        .limit(page_size)
                    )
                    .mappings()
                    .all()
                )
                if not candidates:
                    break
                if not usage_loaded:
                    active, used, _legacy = self.admission.usage(connection, now)
                    usage_loaded = True
                for candidate in candidates:
                    try:
                        if reservation is not None:
                            required = requested_resources(candidate["payload"].get("parameters", {}))
                            if required is not None and not required.fits(reservation):
                                continue
                        reason = self.admission.decision(candidate["payload"], active, used, reservation=reservation)
                    except ValueError:
                        reason = "admission:invalid_resource_request"
                    if reason is None:
                        row = candidate
                        break
                    if candidate["last_error"] != reason:
                        connection.execute(
                            sa.update(self.jobs)
                            .where(self.jobs.c.job_id == candidate["job_id"])
                            .values(last_error=reason, updated_at=now)
                        )
                cursor = (candidates[-1]["created_at"], candidates[-1]["job_id"])
                if len(candidates) < page_size or job_id is not None:
                    break
            if row is None:
                return None
            connection.execute(
                sa.update(self.jobs)
                .where(self.jobs.c.job_id == row["job_id"])
                .values(
                    state="leased",
                    lease_owner=agent.token_id,
                    lease_host_id=host_id,
                    lease_resources=reservation.to_dict() if reservation is not None else None,
                    lease_claim=(claim := secrets.token_urlsafe(32)),
                    lease_until=lease_until,
                    lease_attempts=self.jobs.c.lease_attempts + 1,
                    last_error=None,
                    updated_at=now,
                )
            )
            enqueue_notice(connection, str(row["project_id"]), "job.state_changed", "job", str(row["job_id"]))
            result_ready = self._has_final_publication(connection, row["job_id"])
            if pooled and row["state"] == "leased" and not result_ready:
                # A different machine can produce different valid bytes for
                # the same output ID. Only acknowledged checkpoints belong to
                # the next attempt. Content-addressed blobs remain immutable.
                checkpoint = (row["execution_state"] or {}).get("checkpoint") or {}
                keep = ["checkpoint-" + file["sha256"] for file in checkpoint.get("files", [])]
                stale = self.outputs.delete().where(self.outputs.c.job_id == row["job_id"])
                if keep:
                    stale = stale.where(self.outputs.c.output_id.not_in(keep))
                connection.execute(stale)
                connection.execute(self.publications.delete().where(self.publications.c.job_id == row["job_id"]))
        return {
            "job_id": str(row["job_id"]),
            "lease_until": lease_until.isoformat(),
            "lease_claim": claim,
            "manifest": dict(row["payload"].get("native_manifest", row["payload"])),
            "execution_state": dict(row["execution_state"] or {}),
            "result_ready": result_ready,
        }

    def resume_partial(self, agent: AgentIdentity, *, job_id: str, seconds: int = 60) -> dict[str, Any] | None:
        """Lease a finished desktop attempt again so the user can keep working.

        The previous publication is dropped. Contour republishes whatever is
        complete after this attempt, and a still-live lease is left alone.
        """
        import sqlalchemy as sa

        with self.engine.begin() as connection:
            self.admission.lock(connection)
            now = datetime.now(UTC)
            row = connection.execute(
                sa.select(self.jobs).where(self.jobs.c.job_id == job_id).with_for_update()
            ).mappings().one_or_none()
            if row is None or row["state"] not in {"completed", "failed", "queued", "leased"}:
                return None
            until = row["lease_until"]
            if until is not None and until.tzinfo is None:
                until = until.replace(tzinfo=UTC)
            if row["state"] == "leased" and until is not None and until > now:
                return None
            lease_until = now + timedelta(seconds=max(15, min(int(seconds), 300)))
            claim = secrets.token_urlsafe(32)
            connection.execute(sa.delete(self.publications).where(self.publications.c.job_id == job_id))
            connection.execute(
                sa.update(self.jobs)
                .where(self.jobs.c.job_id == job_id)
                .values(
                    state="leased",
                    lease_owner=agent.token_id,
                    lease_claim=claim,
                    lease_until=lease_until,
                    lease_attempts=self.jobs.c.lease_attempts + 1,
                    last_error=None,
                    updated_at=now,
                )
            )
            enqueue_notice(connection, str(row["project_id"]), "job.state_changed", "job", job_id)
            payload = row["payload"]
            execution_state = row["execution_state"]
        return {
            "job_id": str(job_id),
            "lease_until": lease_until.isoformat(),
            "lease_claim": claim,
            "manifest": dict(payload.get("native_manifest", payload)),
            "execution_state": dict(execution_state or {}),
            "result_ready": False,
        }

    def save_execution_state(self, job_id: str, agent: AgentIdentity, payload: dict) -> None:
        import sqlalchemy as sa
        from kraken_core.job_recovery import execution_state

        snapshot = execution_state(payload)
        if (snapshot.get("checkpoint") or {}).get("job_id", job_id) != job_id:
            raise ValueError("Checkpoint belongs to another job")
        with self.engine.begin() as connection:
            self._require_lease(connection, job_id, agent)
            previous = connection.execute(sa.select(self.jobs.c.execution_state).where(
                self.jobs.c.job_id == job_id)).scalar_one() or {}
            for item in (snapshot.get("checkpoint") or {}).get("files", []):
                stored = connection.execute(sa.select(self.outputs.c.size_bytes).where(
                    self.outputs.c.job_id == job_id,
                    self.outputs.c.output_id == "checkpoint-" + item["sha256"],
                    self.outputs.c.sha256 == item["sha256"],
                )).scalar_one_or_none()
                if stored != item["size_bytes"]:
                    raise ValueError("Checkpoint file has not been uploaded")
            connection.execute(sa.update(self.jobs).where(self.jobs.c.job_id == job_id).values(
                execution_state={**previous, **snapshot}, updated_at=datetime.now(UTC)))
            self._enqueue_job_notice(connection, job_id)

    def checkpoint_blob(self, job_id: str, digest: str, agent: AgentIdentity) -> BlobRef:
        import sqlalchemy as sa

        with self.engine.begin() as connection:
            self._require_lease(connection, job_id, agent)
            snapshot = connection.execute(sa.select(self.jobs.c.execution_state).where(
                self.jobs.c.job_id == job_id)).scalar_one() or {}
            for item in (snapshot.get("checkpoint") or {}).get("files", []):
                if item["sha256"] == digest:
                    return BlobRef(digest, item["size_bytes"])
        raise PermissionError("File is not part of this job's saved checkpoint")

    def project_execution_states(self, project_id: str) -> dict[str, dict]:
        import sqlalchemy as sa

        with self.engine.connect() as connection:
            rows = connection.execute(sa.select(self.jobs.c.job_id, self.jobs.c.execution_state).where(
                self.jobs.c.project_id == project_id))
            return {str(row[0]): dict(row[1] or {}) for row in rows}

    def job_execution_state(self, project_id: str, job_id: str) -> dict[str, Any]:
        import sqlalchemy as sa

        with self.engine.connect() as connection:
            snapshot = connection.execute(sa.select(self.jobs.c.execution_state).where(
                self.jobs.c.project_id == project_id, self.jobs.c.job_id == job_id,
            )).scalar_one_or_none()
        return dict(snapshot or {})

    def heartbeat(self, job_id: str, agent: AgentIdentity, *, seconds: int = 60, telemetry: Any = None) -> str:
        import sqlalchemy as sa

        with self.engine.begin() as connection:
            self.admission.lock(connection)
            self._require_lease(connection, job_id, agent)
            now = datetime.now(UTC)
            lease_until = now + timedelta(seconds=max(15, min(int(seconds), 300)))
            values = {"lease_until": lease_until, "updated_at": now}
            notify_telemetry = False
            if telemetry is not None:
                sample = validate_telemetry(telemetry)
                previous = connection.execute(sa.select(self.jobs.c.telemetry).where(
                    self.jobs.c.job_id == job_id)).scalar_one_or_none() or {}
                notified_at = previous.get("notified_at") or previous.get("received_at")
                last_notice = datetime.fromisoformat(notified_at) if notified_at else None
                if last_notice is not None and last_notice.tzinfo is None:
                    last_notice = last_notice.replace(tzinfo=UTC)
                notify_telemetry = last_notice is None or now - last_notice >= timedelta(seconds=5)
                values["telemetry"] = {
                    "received_at": now.isoformat(), "sample": sample,
                    "notified_at": now.isoformat() if notify_telemetry else notified_at,
                }
            result = connection.execute(
                sa.update(self.jobs)
                .where(
                    self.jobs.c.job_id == job_id,
                    self.jobs.c.lease_owner == agent.token_id,
                    self.jobs.c.lease_claim == agent.lease_claim,
                    self.jobs.c.state == "leased",
                    self.jobs.c.lease_until > now,
                )
                .values(**values)
            )
            if result.rowcount == 1 and notify_telemetry:
                self._enqueue_job_notice(connection, job_id)
        if result.rowcount != 1:
            raise PermissionError("Agent does not own an active lease for this job")
        return lease_until.isoformat()

    def resource_status(self) -> dict[str, Any]:
        with self.engine.begin() as connection:
            self.admission.lock(connection)
            return self.admission.status(connection, datetime.now(UTC))

    def host_observations(self) -> tuple[dict[str, Any], ...]:
        """Latest report per anonymous host, with receipt age and explicit scope.

        Retained on the existing queue row; this is a latest observation API,
        not a utilization time series or per-job billing record.
        """
        import sqlalchemy as sa

        now = datetime.now(UTC)
        host_id = self.jobs.c.telemetry["sample"]["host_id"].as_string()
        received_at = sa.cast(self.jobs.c.telemetry["received_at"].as_string(), sa.DateTime(timezone=True))
        with self.engine.connect() as connection:
            packets = (
                connection.execute(
                    sa.select(self.jobs.c.telemetry)
                    .where(self.jobs.c.telemetry.is_not(None), host_id.is_not(None))
                    .distinct(host_id)
                    .order_by(host_id, received_at.desc(), self.jobs.c.job_id)
                )
                .scalars()
                .all()
            )
        hosts = {}
        for packet in packets:
            if not packet:
                continue
            received = datetime.fromisoformat(packet["received_at"])
            identifier = packet["sample"]["host_id"]
            age = max(0, (now - received).total_seconds())
            hosts[identifier] = {
                **packet,
                "age_seconds": age,
                "stale": age > 120,
                "attribution": "authenticated_agent_report_whole_host",
            }
        return tuple(hosts[key] for key in sorted(hosts))

    def admission_reason(self, job_id: str) -> str | None:
        import sqlalchemy as sa

        with self.engine.connect() as connection:
            value = connection.execute(
                sa.select(self.jobs.c.last_error).where(self.jobs.c.job_id == job_id)
            ).scalar_one_or_none()
        return str(value) if value and str(value).startswith("admission:") else None

    def job_summary(self, job_id: str) -> dict[str, Any] | None:
        """Project and kind of a queued job, for the human-readable request journal."""
        import sqlalchemy as sa

        try:
            with self.engine.connect() as connection:
                row = connection.execute(
                    sa.select(self.jobs.c.project_id, self.jobs.c.payload).where(self.jobs.c.job_id == job_id)
                ).mappings().one_or_none()
        except (sa.exc.DataError, sa.exc.StatementError):
            return None
        if row is None:
            return None
        payload = row["payload"] or {}
        native = payload.get("native_manifest") or {}
        return {
            "project_id": str(row["project_id"]),
            "kind": payload.get("kind"),
            "capability": payload.get("capability"),
            "partition_index": native.get("partition_index"),
            "partition_count": native.get("partition_count"),
        }

    def manifest(self, job_id: str, agent: AgentIdentity):
        cached = self._cached_manifest(job_id, agent)
        if cached is not None and self._lease_is_current(job_id, agent):
            return cached
        with self.engine.connect() as connection:
            payload = self._require_lease(connection, job_id, agent, lock=False)
        decoded = self._decode_job_payload(payload)
        with self._job_manifest_lock:
            self._job_manifest_cache[job_id] = (agent.token_id, agent.lease_claim or "", decoded)
        return decoded

    def _cached_manifest(self, job_id: str, agent: AgentIdentity) -> Any | None:
        with self._job_manifest_lock:
            cached = self._job_manifest_cache.get(job_id)
        if cached is None:
            return None
        owner, claim, decoded = cached
        if owner != agent.token_id or claim != agent.lease_claim:
            return None
        return decoded

    def _lease_is_current(self, job_id: str, agent: AgentIdentity) -> bool:
        import sqlalchemy as sa

        self._require_lease_claim(agent)
        with self.engine.connect() as connection:
            row = connection.execute(
                sa.select(
                    self.jobs.c.state,
                    self.jobs.c.lease_owner,
                    self.jobs.c.lease_claim,
                    self.jobs.c.lease_until,
                ).where(self.jobs.c.job_id == job_id)
            ).mappings().one_or_none()
        self._reject_stale_lease(row, agent)
        return True

    @staticmethod
    def _decode_job_payload(payload: Mapping[str, Any]) -> Any:
        if payload.get("kind") == "analysis":
            from kraken_core.analysis_run_protocol import AnalysisPartitionJobManifest

            return AnalysisPartitionJobManifest.from_payload(payload["native_manifest"])
        if payload.get("kind") == "stitch":
            from kraken_core.plugin_protocol import PluginJobManifestV2

            return PluginJobManifestV2.from_dict(payload["native_manifest"])
        return decode_model(PluginJobManifestV1, payload)

    @staticmethod
    def _require_lease_claim(agent: AgentIdentity) -> None:
        if not agent.lease_claim:
            raise PermissionError("Lease claim required: update the Agent/Hub client and acquire a new lease")

    @staticmethod
    def _reject_stale_lease(row: Mapping[str, Any] | None, agent: AgentIdentity) -> None:
        expiry = None if row is None else row["lease_until"]
        if expiry is not None and expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=UTC)
        # Capture time after acquiring the row lock; a blocked caller must not
        # extend or publish through a lease which expired while it was waiting.
        if (
            row is None
            or row["state"] != "leased"
            or row["lease_owner"] != agent.token_id
            or row["lease_claim"] != agent.lease_claim
            or expiry is None
            or expiry <= datetime.now(UTC)
        ):
            raise PermissionError("Agent lease expired or claim superseded; acquire a new lease")

    def _require_lease(
        self, connection: Any, job_id: str, agent: AgentIdentity, *, lock: bool = True
    ) -> dict[str, Any]:
        import sqlalchemy as sa

        self._require_lease_claim(agent)
        statement = sa.select(self.jobs).where(self.jobs.c.job_id == job_id)
        if lock:
            statement = statement.with_for_update()
        row = connection.execute(statement).mappings().one_or_none()
        self._reject_stale_lease(row, agent)
        return dict(row["payload"])

    def _enqueue_job_notice(self, connection: Any, job_id: str) -> None:
        import sqlalchemy as sa

        project_id = connection.execute(
            sa.select(self.jobs.c.project_id).where(self.jobs.c.job_id == job_id)
        ).scalar_one()
        enqueue_notice(connection, str(project_id), "job.state_changed", "job", job_id)

    def publish(self, job_id: str, agent: AgentIdentity, payload: Mapping[str, Any]) -> bool:
        manifest = self.manifest(job_id, agent)
        del manifest
        canonical = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), default=str)
        publication_id = str(payload.get("publication_id") or hashlib.sha256(canonical.encode()).hexdigest())
        import sqlalchemy as sa
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        with self.engine.begin() as connection:
            self._require_lease(connection, job_id, agent)
            result = connection.execute(
                pg_insert(self.publications)
                .values(
                    publication_id=publication_id,
                    job_id=job_id,
                    compute_host_id=sa.select(self.jobs.c.lease_host_id).where(
                        self.jobs.c.job_id == job_id
                    ).scalar_subquery(),
                    payload=dict(payload),
                    created_at=datetime.now(UTC),
                )
                .on_conflict_do_nothing(
                    index_elements=[
                        self.publications.c.job_id,
                        self.publications.c.publication_id,
                    ]
                )
                .returning(self.publications.c.publication_id)
            ).scalar_one_or_none()
            stored_payload = connection.execute(
                sa.select(self.publications.c.payload).where(
                    self.publications.c.job_id == job_id,
                    self.publications.c.publication_id == publication_id,
                )
            ).scalar_one()
            if json.dumps(stored_payload, sort_keys=True, separators=(",", ":"), default=str) != canonical:
                raise RuntimeError("A publication ID was already used with a different payload")
        return result is not None

    def upload_output(
        self,
        job_id: str,
        output_id: str,
        agent: AgentIdentity,
        chunks: Any,
        *,
        expected_sha256: str,
    ) -> dict[str, Any]:
        self.manifest(job_id, agent)
        stored = self.blobs.put(chunks, expected_sha256=expected_sha256)
        return self._record_output(job_id, output_id, stored, agent)

    def register_output(
        self,
        job_id: str,
        output_id: str,
        agent: AgentIdentity,
        *,
        expected_sha256: str,
        expected_size: int,
    ) -> dict[str, Any]:
        self.manifest(job_id, agent)
        reference = self.blobs.stat(BlobRef(expected_sha256, expected_size))
        if reference.size_bytes != expected_size:
            raise RuntimeError("Stored Agent output size does not match the completed upload")
        return self._record_output(job_id, output_id, StoredContent(reference, already_existed=True), agent)

    def register_outputs(
        self,
        job_id: str,
        agent: AgentIdentity,
        items: list[tuple[str, str, int]],
    ) -> dict[str, Any]:
        """Register a batch of blobs already stored by the gateway, in one lease check."""
        if not items:
            raise RuntimeError("An output batch is empty")
        self.manifest(job_id, agent)
        staged: list[tuple[str, BlobRef]] = []
        for output_id, digest, size_bytes in items:
            reference = self.blobs.stat(BlobRef(digest, int(size_bytes)))
            if reference.sha256 != digest or reference.size_bytes != int(size_bytes):
                raise RuntimeError("Stored Agent output size does not match the completed upload")
            staged.append((output_id, reference))
        with self.engine.begin() as connection:
            self._require_lease(connection, job_id, agent)
            for output_id, reference in staged:
                self._write_output(connection, job_id, output_id, reference.sha256, reference.size_bytes)
        return {"registered": len(staged)}

    def _record_output(
        self, job_id: str, output_id: str, stored: StoredContent, agent: AgentIdentity
    ) -> dict[str, Any]:
        with self.engine.begin() as connection:
            self._require_lease(connection, job_id, agent)
            return self._write_output(
                connection, job_id, output_id, stored.blob.sha256, stored.blob.size_bytes
            )

    def _write_output(
        self, connection: Any, job_id: str, output_id: str, sha256: str, size_bytes: int
    ) -> dict[str, Any]:
        import sqlalchemy as sa
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        existing = (
            connection.execute(
                sa.select(self.outputs.c.sha256, self.outputs.c.size_bytes).where(
                    self.outputs.c.job_id == job_id,
                    self.outputs.c.output_id == output_id,
                )
            )
            .mappings()
            .one_or_none()
        )
        if existing is not None:
            if str(existing["sha256"]) != sha256 or int(existing["size_bytes"]) != size_bytes:
                raise RuntimeError("An output ID was already published with different content")
            return {"sha256": str(existing["sha256"]), "size_bytes": int(existing["size_bytes"])}
        values = {
            "job_id": job_id,
            "output_id": output_id,
            "sha256": sha256,
            "size_bytes": size_bytes,
            "created_at": datetime.now(UTC),
        }
        if connection.dialect.name == "postgresql":
            connection.execute(
                pg_insert(self.outputs)
                .values(**values)
                .on_conflict_do_nothing(index_elements=[self.outputs.c.job_id, self.outputs.c.output_id])
            )
        else:
            connection.execute(sa.insert(self.outputs).values(**values))
        persisted = (
            connection.execute(
                sa.select(self.outputs.c.sha256, self.outputs.c.size_bytes).where(
                    self.outputs.c.job_id == job_id,
                    self.outputs.c.output_id == output_id,
                )
            )
            .mappings()
            .one()
        )
        if str(persisted["sha256"]) != sha256 or int(persisted["size_bytes"]) != size_bytes:
            raise RuntimeError("An output ID was already published with different content")
        return {"sha256": sha256, "size_bytes": size_bytes}

    def _has_final_publication(self, connection, job_id: str) -> bool:
        import sqlalchemy as sa

        rows = connection.execute(sa.select(self.publications.c.payload).where(
            self.publications.c.job_id == job_id)).scalars()
        return any(value.get("outcome") is not None and value.get("final", True) for value in rows)

    def finish(
        self, job_id: str, agent: AgentIdentity, *, failed: bool, error: str = "", import_result: Any = None,
        only_if_unpublished: bool = False,
    ) -> Any:
        import sqlalchemy as sa

        with self.engine.begin() as connection:
            self.admission.lock(connection)
            parent_id = connection.execute(sa.select(self.jobs.c.payload["batch_parent_id"].as_string())
                .where(self.jobs.c.job_id == job_id)).scalar_one_or_none()
            if parent_id:
                from .plugin_batch_queue import finish_batch
                # Both cancellation and completion lock the parent before any child.
                parent = connection.execute(sa.select(self.jobs.c.job_id, self.jobs.c.state,
                    self.jobs.c.project_id, self.jobs.c.execution_state)
                    .where(self.jobs.c.job_id == parent_id).with_for_update()).one()
            payload = self._require_lease(connection, job_id, agent)
            if failed and only_if_unpublished and self._has_final_publication(connection, job_id):
                from .services_parts.command_context import ConflictError
                raise ConflictError("Final publication already exists for this job")
            if parent_id:
                imported = finish_batch(connection, self, payload, parent, failed=failed)
            else:
                imported = import_result() if import_result is not None else None
            now = datetime.now(UTC)
            result = connection.execute(
                sa.update(self.jobs)
                .where(self.jobs.c.job_id == job_id, self.jobs.c.lease_owner == agent.token_id)
                .values(
                    state="failed" if failed else "completed",
                    lease_owner=None,
                    lease_claim=None,
                    lease_until=None,
                    last_error=error or None,
                    updated_at=now,
                )
            )
            if result.rowcount == 1:
                self._enqueue_job_notice(connection, job_id)
        if result.rowcount != 1:
            raise PermissionError("Agent does not own this job")
        return imported

    def publications_for(self, job_id: str, agent: AgentIdentity) -> tuple[dict[str, Any], ...]:
        self.manifest(job_id, agent)
        return self._stored_publications(job_id)

    def completed_publications_for(self, job_id: str) -> tuple[dict[str, Any], ...]:
        """Internal lookup after project and initiating-user authorization."""
        import sqlalchemy as sa

        with self.engine.connect() as connection:
            state = connection.execute(
                sa.select(self.jobs.c.state).where(self.jobs.c.job_id == job_id)
            ).scalar_one_or_none()
        if state != "completed":
            raise RuntimeError("The Agent job has not completed")
        return self._stored_publications(job_id)

    def _stored_publications(self, job_id: str) -> tuple[dict[str, Any], ...]:
        import sqlalchemy as sa

        with self.engine.connect() as connection:
            rows = (
                connection.execute(
                    sa.select(self.publications.c.payload)
                    .where(self.publications.c.job_id == job_id)
                    .order_by(self.publications.c.created_at)
                )
                .scalars()
                .all()
            )
        return tuple(dict(item) for item in rows)

    def analysis_job_manifest(self, job_id: str):
        """Internal lookup after the calling Agent route has checked its claim."""
        import sqlalchemy as sa
        from kraken_core.analysis_run_protocol import AnalysisPartitionJobManifest

        with self.engine.connect() as connection:
            payload = connection.execute(sa.select(self.jobs.c.payload).where(self.jobs.c.job_id == job_id)).scalar_one_or_none()
        if not payload or payload.get("kind") != "analysis":
            return None
        return AnalysisPartitionJobManifest.from_payload(payload["native_manifest"])

    def output_blobs(self, job_id: str) -> dict[str, BlobRef]:
        """Fetch the complete batch group's output references in one query."""
        import sqlalchemy as sa

        with self.engine.connect() as connection:
            rows = connection.execute(sa.select(self.outputs.c.output_id, self.outputs.c.sha256,
                self.outputs.c.size_bytes).where(self.outputs.c.job_id == job_id))
            return {row.output_id: BlobRef(row.sha256, row.size_bytes) for row in rows}

    def output_blob(self, job_id: str, output_id: str) -> BlobRef:
        import sqlalchemy as sa

        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    sa.select(self.outputs.c.sha256, self.outputs.c.size_bytes).where(
                        self.outputs.c.job_id == job_id,
                        self.outputs.c.output_id == output_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
        if row is None:
            raise FileNotFoundError(f"Agent output {output_id} was not uploaded")
        return BlobRef(str(row["sha256"]), int(row["size_bytes"]))

    def stitch_job_manifest(self, job_id):
        """Internal recovery lookup; external Agent routes first require a lease."""
        import sqlalchemy as sa
        from kraken_core.plugin_protocol import PluginJobManifestV2
        with self.engine.connect() as connection:
            payload = connection.execute(sa.select(self.jobs.c.payload).where(self.jobs.c.job_id == job_id)).scalar_one_or_none()
        if not payload or payload.get("kind") != "stitch":
            return None
        return PluginJobManifestV2.from_dict(payload["native_manifest"])


__all__ = ["PostgresAgentGateway"]
