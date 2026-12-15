"""Current and recorded-time temporal PostgreSQL projections."""

from __future__ import annotations

from kraken_manager.domain.artifacts import select_catalog_versions

import functools
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Iterator
from uuid import UUID

from kraken_manager.infrastructure.filesystem._codec import decode_model, encode_model

from .catalog import CatalogProjection
from .event_store import _sqlalchemy


def _projection_tables() -> tuple[Any, Any, Any]:
    sa, _ = _sqlalchemy()
    metadata = sa.MetaData()
    columns = (
        sa.Column("kind", sa.Text, primary_key=True),
        sa.Column("entity_id", sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column("project_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("layer_id", sa.Uuid(as_uuid=False)),
        sa.Column("frame_id", sa.Uuid(as_uuid=False)),
        sa.Column("parent_id", sa.Uuid(as_uuid=False)),
        sa.Column("revision", sa.BigInteger, nullable=False),
        sa.Column("active", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("archived", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("sort_order", sa.Integer, nullable=False, server_default="0"),
        sa.Column("payload", sa.JSON, nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    current = sa.Table("projections_current", metadata, *columns)
    temporal = sa.Table(
        "projections_temporal",
        metadata,
        sa.Column("sequence", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("entity_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("revision", sa.BigInteger, nullable=False),
        sa.Column("valid_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("valid_to", sa.DateTime(timezone=True)),
        sa.Column("project_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("layer_id", sa.Uuid(as_uuid=False)),
        sa.Column("frame_id", sa.Uuid(as_uuid=False)),
        sa.Column("parent_id", sa.Uuid(as_uuid=False)),
        sa.Column("active", sa.Boolean, nullable=False),
        sa.Column("archived", sa.Boolean, nullable=False),
        sa.Column("sort_order", sa.Integer, nullable=False),
        sa.Column("payload", sa.JSON, nullable=False),
    )
    return metadata, current, temporal


@functools.cache
def _shared_projection_tables() -> Any:
    """Table objects are immutable; build them once per process, not per unit of work."""
    return _projection_tables()


class PostgresProjectionStore:
    def __init__(self, engine: Any, *, connection: Any | None = None, create_schema_for_tests: bool = False) -> None:
        self.engine = engine
        self.connection = connection
        self.metadata, self.current, self.temporal = _shared_projection_tables()
        self.catalog = CatalogProjection()
        if create_schema_for_tests:
            self.metadata.create_all(engine)
            for table in self.catalog.tables.values():
                table.create(engine, checkfirst=True)

    @contextmanager
    def _scope(self, *, write: bool = False) -> Iterator[Any]:
        if self.connection is not None:
            yield self.connection
            return
        context = self.engine.begin() if write else self.engine.connect()
        with context as connection:
            yield connection

    @staticmethod
    def _class(kind: str) -> type[Any]:
        from kraken_manager.domain.artifacts import ArtifactSeries, ArtifactVersion, NoteRevision
        from kraken_manager.domain.project import Layer, Project, Representation
        from kraken_manager.domain.workflows import PluginJob, ReviewBatch
        from kraken_manager.domain.work_orders import WorkOrder

        return {
            "project": Project,
            "layer": Layer,
            "representation": Representation,
            "artifact_series": ArtifactSeries,
            "artifact_version": ArtifactVersion,
            "plugin_job": PluginJob,
            "review_batch": ReviewBatch,
            "work_order": WorkOrder,
            "note": NoteRevision,
        }[kind]

    @staticmethod
    def _archived(model: Any) -> bool:
        if bool(getattr(model, "archived", False)):
            return True
        state = getattr(model, "state", None)
        return getattr(state, "value", state) == "archived"

    def _metadata(self, kind: str, model: Any, *, active: bool | None, recorded_at: datetime) -> dict[str, Any]:
        project_id = getattr(model, "project_id", None)
        if kind == "project":
            project_id = model.id
        if project_id is None and kind == "artifact_version":
            series = self.get_artifact_series(model.series_id)
            if series is None:
                raise ValueError("Artifact series projection must exist before its versions")
            project_id = series.project_id
            layer_id = series.layer_id
        else:
            layer_id = getattr(model, "layer_id", None)
        if project_id is None:
            raise ValueError(f"{kind} projection has no project identity")
        return {
            "kind": kind,
            "entity_id": str(getattr(model, "id", getattr(model, "note_id", ""))),
            "project_id": str(project_id),
            "layer_id": None if layer_id is None else str(layer_id),
            "frame_id": None if getattr(model, "frame_id", None) is None else str(model.frame_id),
            "parent_id": None if getattr(model, "series_id", None) is None else str(model.series_id),
            "revision": int(getattr(model, "revision", 0)),
            "active": bool(getattr(model, "active", False) if active is None else active),
            "archived": self._archived(model),
            "sort_order": int(getattr(model, "order", 0)),
            "payload": encode_model(model),
            "updated_at": recorded_at,
        }

    def _save(self, kind: str, model: Any, *, active: bool | None = None, recorded_at: datetime | None = None) -> None:
        sa, pg_insert = _sqlalchemy()
        timestamp = recorded_at or datetime.now(UTC)
        values = self._metadata(kind, model, active=active, recorded_at=timestamp)
        with self._scope(write=True) as connection:
            if kind == "artifact_version" and values["active"]:
                previous_ids = connection.execute(
                    sa.select(self.current.c.entity_id).where(
                        self.current.c.kind == kind,
                        self.current.c.parent_id == values["parent_id"],
                        self.current.c.active.is_(True),
                        self.current.c.entity_id != values["entity_id"],
                    )
                ).scalars().all()
                if previous_ids:
                    connection.execute(
                        sa.update(self.temporal)
                        .where(
                            self.temporal.c.kind == kind,
                            self.temporal.c.entity_id.in_(previous_ids),
                            self.temporal.c.valid_to.is_(None),
                        )
                        .values(valid_to=timestamp)
                    )
                connection.execute(
                    sa.update(self.current)
                    .where(self.current.c.kind == kind, self.current.c.parent_id == values["parent_id"])
                    .values(active=False)
                )
            connection.execute(
                sa.update(self.temporal)
                .where(
                    self.temporal.c.kind == kind,
                    self.temporal.c.entity_id == values["entity_id"],
                    self.temporal.c.valid_to.is_(None),
                )
                .values(valid_to=timestamp)
            )
            temporal_values = {key: value for key, value in values.items() if key != "updated_at"}
            temporal_values["valid_from"] = timestamp
            temporal_values["valid_to"] = None
            connection.execute(sa.insert(self.temporal), temporal_values)
            update_values = {key: value for key, value in values.items() if key not in {"kind", "entity_id"}}
            connection.execute(
                pg_insert(self.current)
                .values(**values)
                .on_conflict_do_update(
                    index_elements=[self.current.c.kind, self.current.c.entity_id],
                    set_=update_values,
                    where=self.current.c.revision <= values["revision"],
                )
            )
            self.catalog.sync(connection, kind, model, values)

    def _get(self, kind: str, entity_id: Any, *, as_of: datetime | None = None) -> Any | None:
        sa, _ = _sqlalchemy()
        if as_of is None:
            statement = sa.select(self.current.c.payload).where(
                self.current.c.kind == kind, self.current.c.entity_id == str(entity_id)
            )
        else:
            statement = (
                sa.select(self.temporal.c.payload)
                .where(
                    self.temporal.c.kind == kind,
                    self.temporal.c.entity_id == str(entity_id),
                    self.temporal.c.valid_from <= as_of,
                    sa.or_(self.temporal.c.valid_to.is_(None), self.temporal.c.valid_to > as_of),
                )
                .order_by(self.temporal.c.revision.desc())
                .limit(1)
            )
        with self._scope() as connection:
            payload = connection.execute(statement).scalar_one_or_none()
        return None if payload is None else decode_model(self._class(kind), payload)

    def _list(
        self,
        kind: str,
        field: str,
        value: Any,
        *,
        include_archived: bool = False,
        frame_id: Any | None = None,
        layer_id: Any | None = None,
        representation_id: Any | None = None,
        scopes: tuple[str, ...] | None = None,
        series_ids: tuple[str, ...] | None = None,
        assignee_ids: tuple[str, ...] | None = None,
        created_by_ids: tuple[str, ...] | None = None,
        review_frame_ids: tuple[str, ...] | None = None,
        idempotency_key: str | None = None,
        excluded_states: tuple[str, ...] = (),
        representation_kind: str | None = None,
        source_image_representation_id: str | None = None,
        purpose: str | None = None,
        as_of: datetime | None = None,
    ) -> tuple[Any, ...]:
        if field not in {"project_id", "layer_id", "parent_id"}:
            raise ValueError("Unsupported projection list field")
        sa, _ = _sqlalchemy()
        table = self.current if as_of is None else self.temporal
        statement = sa.select(table.c.payload).where(
            table.c.kind == kind,
            getattr(table.c, field) == str(value),
        )
        if frame_id is not None:
            try:
                UUID(str(frame_id))
            except ValueError:
                return ()
            statement = statement.where(table.c.frame_id == str(frame_id))
        if layer_id is not None:
            try:
                UUID(str(layer_id))
            except ValueError:
                return ()
            statement = statement.where(table.c.layer_id == str(layer_id))
        if representation_id is not None:
            statement = statement.where(table.c.payload["representation_id"].as_string() == str(representation_id))
        if scopes is not None:
            statement = statement.where(table.c.payload["scope"].as_string().in_(scopes))
        if series_ids is not None:
            statement = statement.where(table.c.entity_id.in_(series_ids))
        participants = [
            table.c.payload[field_name].as_string().in_(identifiers)
            for field_name, identifiers in (("assignee_id", assignee_ids), ("created_by", created_by_ids))
            if identifiers is not None
        ]
        if participants:
            statement = statement.where(sa.or_(*participants))
        if review_frame_ids is not None:
            if self.engine.dialect.name == "postgresql":
                from sqlalchemy.dialects.postgresql import ARRAY, JSONB
                items = sa.func.jsonb_array_elements(sa.cast(table.c.payload["items"], JSONB)).table_valued("value")
                frame = sa.cast(items.c.value, JSONB)["frame_id"].as_string()
                matches = frame == sa.any_(sa.cast(list(review_frame_ids), ARRAY(sa.Text)))
            else:
                import json
                items = sa.func.json_each(table.c.payload["items"]).table_valued("value")
                frame = sa.func.json_extract(items.c.value, "$.frame_id")
                requested = sa.func.json_each(json.dumps(review_frame_ids)).table_valued("value")
                matches = frame.in_(sa.select(requested.c.value))
            statement = statement.where(sa.select(1).select_from(items).where(matches).exists())
        if idempotency_key is not None:
            statement = statement.where(table.c.payload["idempotency_key"].as_string() == idempotency_key)
        if excluded_states:
            statement = statement.where(table.c.payload["state"].as_string().not_in(excluded_states))
        if representation_kind is not None:
            statement = statement.where(table.c.payload["kind"].as_string() == str(representation_kind))
        if source_image_representation_id is not None:
            statement = statement.where(
                table.c.payload["source_image_representation_id"].as_string() == str(source_image_representation_id)
            )
        if purpose is not None:
            effective_purpose = sa.case(
                (table.c.payload["kind"].as_string() == "vector", "vector"),
                else_=sa.func.coalesce(table.c.payload["purpose"].as_string(), "source"),
            )
            statement = statement.where(effective_purpose == str(purpose))
        if as_of is not None:
            statement = statement.where(
                table.c.valid_from <= as_of,
                sa.or_(table.c.valid_to.is_(None), table.c.valid_to > as_of),
            )
        if not include_archived:
            statement = statement.where(table.c.archived.is_(False))
        statement = statement.order_by(table.c.sort_order, table.c.entity_id)
        with self._scope() as connection:
            payloads = connection.execute(statement).scalars().all()
        model_class = self._class(kind)
        return tuple(decode_model(model_class, payload) for payload in payloads)

    def get_project(self, project_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get("project", project_id, as_of=as_of)

    def list_projects(
        self, *, include_archived: bool = False, principal_id: str | None = None
    ) -> tuple[Any, ...]:
        sa, _ = _sqlalchemy()
        statement = sa.select(self.current.c.payload).where(self.current.c.kind == "project")
        if not include_archived:
            statement = statement.where(self.current.c.archived.is_(False))
        if principal_id is not None:
            from .identity_store import _shared_identity_tables

            _, _, acl = _shared_identity_tables()
            statement = statement.where(self.current.c.project_id.in_(
                sa.select(acl.c.project_id).where(
                    acl.c.principal_id == principal_id, acl.c.revoked_at.is_(None)
                )
            ))
        statement = statement.order_by(self.current.c.entity_id)
        with self._scope() as connection:
            payloads = connection.execute(statement).scalars().all()
        model_class = self._class("project")
        projects = [decode_model(model_class, payload) for payload in payloads]
        return tuple(sorted(projects, key=lambda project: (project.name.casefold(), str(project.id))))

    def save_project(self, project: Any) -> None:
        self._save("project", project)

    def record_project_directories(
        self, project_id: str, *, source_directory: str, derived_directory: str
    ) -> None:
        with self._scope(write=True) as connection:
            self.catalog.record_directories(
                connection,
                project_id,
                source_directory=source_directory,
                derived_directory=derived_directory,
            )

    def get_layer(self, layer_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get("layer", layer_id, as_of=as_of)

    def list_layers(
        self, project_id: Any, *, include_archived: bool = False, as_of: datetime | None = None
    ) -> tuple[Any, ...]:
        return self._list(
            "layer", "project_id", project_id, include_archived=include_archived, as_of=as_of
        )

    def layer_names(self, project_id: Any, layer_ids: tuple[str, ...]) -> dict[str, str]:
        if not layer_ids:
            return {}
        sa, _ = _sqlalchemy()
        statement = sa.select(self.current.c.entity_id, self.current.c.payload["name"].as_string()).where(
            self.current.c.kind == "layer", self.current.c.project_id == str(project_id),
            self.current.c.entity_id.in_(layer_ids),
        )
        with self._scope() as connection:
            rows = connection.execute(statement).all()
        return {str(identifier): str(name) for identifier, name in rows}

    def save_layer(self, layer: Any) -> None:
        self._save("layer", layer)

    def get_representation(self, representation_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get("representation", representation_id, as_of=as_of)

    def list_representations(
        self, layer_id: Any, *, include_archived: bool = False, as_of: datetime | None = None,
        kind: str | None = None, source_image_representation_id: str | None = None, purpose: str | None = None,
    ) -> tuple[Any, ...]:
        return self._list(
            "representation", "layer_id", layer_id, include_archived=include_archived, as_of=as_of,
            representation_kind=kind, source_image_representation_id=source_image_representation_id, purpose=purpose,
        )

    def save_representation(self, representation: Any) -> None:
        self._save("representation", representation)

    def get_artifact_series(self, series_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get("artifact_series", series_id, as_of=as_of)

    def list_artifact_series(
        self,
        project_id: Any,
        *,
        layer_id: Any | None = None,
        representation_id: Any | None = None,
        frame_id: Any | None = None,
        scopes: tuple[str, ...] | None = None,
        series_ids: tuple[str, ...] | None = None,
        include_archived: bool = False,
        as_of: datetime | None = None,
    ) -> tuple[Any, ...]:
        return self._list(
            "artifact_series", "project_id", project_id, layer_id=layer_id,
            representation_id=representation_id, frame_id=frame_id,
            scopes=scopes, series_ids=series_ids, include_archived=include_archived, as_of=as_of,
        )

    def artifact_version_by_digest(self, project_id, digest):
        sa, _ = _sqlalchemy()
        table = self.current
        query = sa.select(table.c.payload).where(
            table.c.kind == "artifact_version", table.c.project_id == str(project_id),
            table.c.payload[("blob", "sha256")].as_string() == digest,
        ).limit(1)
        with self._scope() as connection:
            raw = connection.execute(query).scalar_one_or_none()
        return None if raw is None else decode_model(self._class("artifact_version"), raw)

    def artifact_version_catalog(self, project_id, category, *, layer_id=None):
        sa, _ = _sqlalchemy()
        series, version = self.current.alias("series"), self.current.alias("version")
        query = sa.select(series.c.payload["name"].as_string(), series.c.layer_id, version.c.payload).select_from(
            series.join(version, version.c.parent_id == series.c.entity_id)
        ).where(
            series.c.kind == "artifact_series", series.c.project_id == str(project_id), series.c.archived.is_(False),
            version.c.kind == "artifact_version", version.c.project_id == str(project_id),
        )
        if layer_id is not None:
            query = query.where(series.c.layer_id == str(layer_id))
        if category in {"model", "managed_attachment"}:
            query = query.where(series.c.payload["scope"].as_string() == "layer_attachment",
                                version.c.payload[("blob", "sha256")].as_string().is_not(None))
        if category in {"dataset", "model"}:
            role = version.c.payload[("parameters", "artifact_role")]
            legacy = version.c.payload[("parameters", "plugin_output_role")].as_string()
            missing = (sa.func.json_type(version.c.payload, "$.parameters.artifact_role").is_(None)
                       if self.engine.dialect.name == "sqlite" else sa.cast(role, sa.Text).is_(None))
            query = query.where(sa.case((missing, legacy), else_=role.as_string()) == category,
                                sa.or_(legacy.is_(None), legacy == category))
        if category == "dataset":
            query = query.where(version.c.payload["media_type"].as_string() == "application/zip")
            query = query.order_by(version.c.payload["created_at"].as_string().desc()).limit(1)
        query = query.order_by(series.c.sort_order, series.c.entity_id, version.c.sort_order, version.c.entity_id)
        with self._scope() as connection:
            return select_catalog_versions(category, (
                (name, None if layer is None else str(layer), decode_model(self._class("artifact_version"), raw))
                for name, layer, raw in connection.execute(query)
            ))

    def _matrix_artifact_query(self, project_id, layer_id, representation_ids):
        sa, _ = _sqlalchemy()
        series = self.current.alias("series")
        version = self.current.alias("version")
        statement = (
            sa.select(series.c.payload, version.c.payload)
            .select_from(series.join(version, version.c.parent_id == series.c.entity_id))
            .where(
                series.c.kind == "artifact_series",
                series.c.project_id == str(project_id),
                series.c.layer_id == str(layer_id),
                series.c.frame_id.is_not(None),
                series.c.archived.is_(False),
                series.c.payload["representation_id"].as_string().in_(tuple(map(str, representation_ids))),
                version.c.kind == "artifact_version",
                version.c.project_id == str(project_id),
                version.c.layer_id == str(layer_id),
                version.c.active.is_(True),
            )
            .order_by(series.c.sort_order, series.c.entity_id)
        )
        return statement, series, version

    def matrix_tile_index(self, project_id, layer_id, representations, width, height):
        """Only pixels and their revision are required by the background pyramid."""
        statement, series, version = self._matrix_artifact_query(project_id, layer_id, representations)
        statement = statement.with_only_columns(
            series.c.payload["representation_id"].as_string(),
            version.c.payload[("parameters", "x")], version.c.payload[("parameters", "y")],
            version.c.payload["parent_version_id"].as_string(), version.c.payload["created_at"].as_string(),
            version.c.payload[("blob", "sha256")].as_string(),
        )
        ranks = {str(key): i for i, key in enumerate(representations) if representations[key].kind.value == "image"}
        images = {}
        newest = ""
        with self._scope() as connection:
            for rep, x, y, parent, stamp, digest in connection.execute(statement):
                if type(x) is not int or type(y) is not int:
                    if parent is not None:
                        # Legacy derived versions can inherit their position.
                        # Use the viewport's cycle-safe ancestry resolver.
                        return None
                    continue
                if not (1 <= x <= width and 1 <= y <= height):
                    continue
                newest = max(newest, stamp)
                rank = ranks.get(rep)
                if rank is not None and digest and ((x, y) not in images or images[x, y][0] <= rank):
                    images[x, y] = (rank, digest)
        cells = tuple({"x": x, "y": y, "asset_sha256": digest} for (x, y), (_, digest) in images.items())
        return newest, cells

    def matrix_artifacts(self, project_id, layer_id, representation_ids, bounds):
        """Current frame series and active versions needed for one matrix viewport."""
        sa, _ = _sqlalchemy()
        statement, _, version = self._matrix_artifact_query(project_id, layer_id, representation_ids)
        if bounds is not None:
            x1, y1, x2, y2 = bounds
            if self.engine.dialect.name == "postgresql":
                # Matches the two viewport expression indexes. JSON strings,
                # floats and booleans must retain the legacy parent lookup.
                x, y = (
                    sa.literal_column(
                        f"substring((version.payload #> '{{parameters,{axis}}}')::text from '^-?[0-9]{{1,18}}$')::bigint"
                    )
                    for axis in ("x", "y")
                )
                statement = statement.where(sa.or_(
                    sa.and_(x.between(x1, x2), y.between(y1, y2)),
                    sa.and_(sa.or_(x.is_(None), y.is_(None)), version.c.payload["parent_version_id"].as_string().is_not(None)),
                ))
            # Other test dialects leave exact bounds and ancestry to the caller.
        series_type = self._class("artifact_series")
        version_type = self._class("artifact_version")
        with self._scope() as connection:
            return tuple(
                (decode_model(series_type, series_data), decode_model(version_type, version_data))
                for series_data, version_data in connection.execute(statement)
            )

    def matrix_read_snapshot(self) -> str:
        with self._scope() as connection:
            return connection.exec_driver_sql("SELECT pg_current_snapshot()::text").scalar_one()

    def matrix_raster_revision(self, project_id, layer_id):
        stamp = self.matrix_raster_stamp(project_id, layer_id)
        return stamp[-1] if isinstance(stamp, tuple) else stamp

    def matrix_raster_stamp(self, project_id, layer_id, *, representations=None):
        if self.engine.dialect.name != "postgresql":
            return NotImplemented if representations is not None else object()
        with self._scope() as connection:
            sql = ("SELECT to_regclass('matrix_raster_revisions')::oid, current_database(), "
                   "extract(epoch from pg_postmaster_start_time())::text, pg_relation_filenode('projections_current')")
            parameters = ()
            if representations is not None:
                sql += """ WHERE EXISTS (SELECT 1 FROM projections_current
                    WHERE kind='layer' AND project_id=%s AND entity_id=%s)
                    AND (SELECT count(*) FROM projections_current WHERE kind='representation'
                         AND project_id=%s AND layer_id=%s AND entity_id=ANY(%s::uuid[]))=%s"""
                parameters = (project_id, layer_id, project_id, layer_id, list(representations), len(representations))
            epoch = connection.exec_driver_sql(sql, parameters).one_or_none()
            if epoch is None:
                return None
            if epoch[0] is None:
                return connection.exec_driver_sql("SELECT pg_current_snapshot()::text").scalar_one()
            rows = connection.exec_driver_sql(
                "SELECT scope_id::text, revision FROM matrix_raster_revisions "
                "WHERE project_id = %s AND scope_id IN (%s, %s) ORDER BY scope_id",
                (str(project_id), str(project_id), str(layer_id)),
            )
            return "raster-db-v1", tuple(epoch), tuple((scope, revision) for scope, revision in rows)

    def representation_frame_count(self, project_id, layer_id, representation_id):
        project = self.get_project(project_id)
        if project is None:
            return 0
        sa, _ = _sqlalchemy()
        if self.engine.dialect.name == "postgresql":
            # Resolve coordinates inherited by older CIF versions in the same query.
            sql = sa.text("""
                WITH RECURSIVE positioned AS MATERIALIZED (
                    SELECT entity_id FROM projections_current
                    WHERE project_id=CAST(:project AS uuid) AND layer_id=CAST(:layer AS uuid)
                      AND active IS TRUE AND kind='artifact_version'
                      AND CAST(substring(CAST(payload #> '{parameters,y}' AS text) from '^-?[0-9]{1,18}$') AS bigint)
                            BETWEEN 1 AND :height
                      AND CAST(substring(CAST(payload #> '{parameters,x}' AS text) from '^-?[0-9]{1,18}$') AS bigint)
                            BETWEEN 1 AND :width
                ), files AS MATERIALIZED (
                    SELECT s.frame_id, v.entity_id, pos.entity_id IS NOT NULL AS positioned
                    FROM projections_current AS s
                    JOIN projections_current AS v ON v.kind='artifact_version'
                        AND v.parent_id=s.entity_id AND v.active
                    LEFT JOIN positioned AS pos ON pos.entity_id=v.entity_id
                    WHERE s.kind='artifact_series' AND s.project_id=CAST(:project AS uuid)
                        AND s.layer_id=CAST(:layer AS uuid) AND NOT s.archived AND s.frame_id IS NOT NULL
                        AND s.payload->>'representation_id'=:representation
                ), ancestors(frame, parent_id, placed, visited) AS (
                    SELECT f.frame_id, v.payload->>'parent_version_id',
                           CAST(substring(CAST(v.payload #> '{parameters,x}' AS text) from '^-?[0-9]{1,18}$') AS bigint)
                               BETWEEN 1 AND :width AND
                           CAST(substring(CAST(v.payload #> '{parameters,y}' AS text) from '^-?[0-9]{1,18}$') AS bigint)
                               BETWEEN 1 AND :height, ARRAY[v.entity_id]
                    FROM files f JOIN projections_current v ON v.kind='artifact_version' AND v.entity_id=f.entity_id
                    WHERE NOT f.positioned
                    UNION ALL
                    SELECT a.frame, p.payload->>'parent_version_id',
                           CAST(substring(CAST(p.payload #> '{parameters,x}' AS text) from '^-?[0-9]{1,18}$') AS bigint)
                               BETWEEN 1 AND :width AND
                           CAST(substring(CAST(p.payload #> '{parameters,y}' AS text) from '^-?[0-9]{1,18}$') AS bigint)
                               BETWEEN 1 AND :height,
                           a.visited || p.entity_id
                    FROM ancestors a JOIN projections_current p ON p.kind='artifact_version'
                        AND p.entity_id=CAST(a.parent_id AS uuid)
                    WHERE NOT p.entity_id=ANY(a.visited) AND a.placed IS NOT TRUE
                )
                SELECT count(*) FROM (
                    SELECT frame_id FROM files WHERE positioned
                    UNION SELECT frame FROM ancestors WHERE placed
                ) AS counted
            """)
            with self._scope() as connection:
                return connection.execute(sql, dict(project=str(project_id), layer=str(layer_id),
                    representation=str(representation_id), width=project.width, height=project.height)).scalar_one()
        series, version = self.current.alias("s"), self.current.alias("v")
        query = sa.select(
            series.c.frame_id, version.c.payload[("parameters", "x")], version.c.payload[("parameters", "y")],
            version.c.payload["parent_version_id"].as_string(),
        ).select_from(series.join(version, version.c.parent_id == series.c.entity_id)).where(
            series.c.kind == "artifact_series", series.c.project_id == str(project_id),
            series.c.layer_id == str(layer_id), series.c.frame_id.is_not(None), series.c.archived.is_(False),
            series.c.payload["representation_id"].as_string() == str(representation_id),
            version.c.kind == "artifact_version", version.c.active.is_(True),
        )
        frames = set()
        with self._scope() as connection:
            rows = connection.execute(query).all()
        for frame, x, y, parent_id in rows:
            visited = set()
            while not (type(x) is int and type(y) is int and 1 <= x <= project.width and 1 <= y <= project.height):
                if not parent_id or parent_id in visited:
                    break
                visited.add(parent_id)
                parent = self.get_artifact_version(parent_id)
                if parent is None:
                    break
                x, y = parent.parameters.get("x"), parent.parameters.get("y")
                parent_id = parent.parent_version_id
            else:
                frames.add(frame)
        return len(frames)

    def frame_series_ids(self, project_id, frame_ids) -> dict[str, str]:
        sa, _ = _sqlalchemy()
        table = self.current
        query = sa.select(table.c.entity_id, table.c.frame_id).where(
            table.c.kind == "artifact_series", table.c.project_id == str(project_id),
            table.c.archived.is_(False), table.c.frame_id.in_(tuple(frame_ids)),
        )
        with self._scope() as connection:
            return {str(series): str(frame) for series, frame in connection.execute(query)}

    def save_artifact_series(self, series: Any) -> None:
        self._save("artifact_series", series)

    def get_artifact_version(self, version_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get("artifact_version", version_id, as_of=as_of)

    def get_active_artifact_version(self, series_id: Any, *, as_of: datetime | None = None) -> Any | None:
        sa, _ = _sqlalchemy()
        table = self.current if as_of is None else self.temporal
        statement = sa.select(table.c.payload).where(
            table.c.kind == "artifact_version",
            table.c.parent_id == str(series_id),
            table.c.active.is_(True),
        )
        if as_of is not None:
            statement = (
                statement.where(
                    table.c.valid_from <= as_of,
                    sa.or_(table.c.valid_to.is_(None), table.c.valid_to > as_of),
                )
                .order_by(table.c.valid_from.desc())
                .limit(1)
            )
        with self._scope() as connection:
            payload = connection.execute(statement).scalar_one_or_none()
        return None if payload is None else decode_model(self._class("artifact_version"), payload)

    def list_active_artifact_versions(self, series_ids: Any) -> dict[str, Any]:
        identifiers = [str(series_id) for series_id in series_ids]
        if not identifiers:
            return {}
        sa, _ = _sqlalchemy()
        statement = sa.select(self.current.c.parent_id, self.current.c.payload).where(
            self.current.c.kind == "artifact_version",
            self.current.c.parent_id.in_(identifiers),
            self.current.c.active.is_(True),
        )
        with self._scope() as connection:
            rows = connection.execute(statement).all()
        versions: dict[str, Any] = {}
        model = self._class("artifact_version")
        for parent_id, payload in rows:
            versions[str(parent_id)] = decode_model(model, payload)
        return versions

    def list_artifact_versions_by_ids(self, version_ids: Any) -> dict[str, Any]:
        identifiers = list(dict.fromkeys(str(version_id) for version_id in version_ids))
        if not identifiers:
            return {}
        sa, _ = _sqlalchemy()
        model = self._class("artifact_version")
        versions: dict[str, Any] = {}
        # Bound SQL parameters and decoded rows the way the sibling batch
        # lookups do, so a full-layer job stays one round trip per chunk.
        with self._scope() as connection:
            for offset in range(0, len(identifiers), 1000):
                statement = sa.select(self.current.c.entity_id, self.current.c.payload).where(
                    self.current.c.kind == "artifact_version",
                    self.current.c.entity_id.in_(identifiers[offset:offset + 1000]),
                )
                for entity_id, payload in connection.execute(statement).all():
                    versions[str(entity_id)] = decode_model(model, payload)
        return versions

    def list_artifact_versions_for_series(self, series_ids: Iterable[str]) -> dict[str, tuple[Any, ...]]:
        identifiers = tuple(dict.fromkeys(map(str, series_ids)))
        columns = self.current.c
        sa, _ = _sqlalchemy()
        model = self._class("artifact_version")
        versions: dict[str, list[Any]] = {}
        with self._scope() as connection:
            for offset in range(0, len(identifiers), 1000):
                statement = sa.select(columns.parent_id, columns.payload).where(
                    columns.kind == "artifact_version",
                    columns.parent_id.in_(identifiers[offset:offset + 1000]),
                ).order_by(columns.payload["created_at"].as_string(), columns.entity_id)
                for series_id, payload in connection.execute(statement):
                    versions.setdefault(str(series_id), []).append(decode_model(model, payload))
        return {key: tuple(items) for key, items in versions.items()}

    def list_artifact_versions(
        self, series_id: Any, *, as_of: datetime | None = None
    ) -> tuple[Any, ...]:
        return self._list(
            "artifact_version",
            "parent_id",
            series_id,
            include_archived=True,
            as_of=as_of,
        )

    def save_artifact_version(self, version: Any, *, activate: bool) -> None:
        self._save("artifact_version", version, active=activate)

    def save_plugin_job(self, job: Any) -> None:
        self._save("plugin_job", job)

    def get_plugin_job(self, job_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get("plugin_job", job_id, as_of=as_of)

    def has_unfinished_plugin_jobs(self, project_id, layer_id=None) -> bool:
        sa, _ = _sqlalchemy()
        table = self.current
        query = sa.select(1).select_from(table).where(
            table.c.kind == "plugin_job", table.c.project_id == str(project_id),
            table.c.payload["state"].as_string().not_in(("succeeded", "failed", "cancelled")),
        )
        if layer_id is not None:
            query = query.where(table.c.layer_id == str(layer_id))
        with self._scope() as connection:
            return connection.execute(query.limit(1)).first() is not None

    def list_plugin_jobs(
        self, project_id: Any, *, as_of: datetime | None = None
    ) -> tuple[Any, ...]:
        return self._list(
            "plugin_job",
            "project_id",
            project_id,
            include_archived=True,
            as_of=as_of,
        )

    def get_review_batch(self, batch_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get("review_batch", batch_id, as_of=as_of)

    def save_review_batch(self, batch: Any) -> None:
        self._save("review_batch", batch)
        from kraken_manager.infrastructure.projections.review_work_orders import synchronize_review_work_orders
        synchronize_review_work_orders(self, batch)

    def list_project_active_review_batches(self, project_id, *, include_archived_layers):
        sa, _ = _sqlalchemy()
        batch = self.current.alias("batch")
        layer = self.current.alias("layer")
        query = sa.select(batch.c.payload).select_from(batch.join(layer, sa.and_(
            layer.c.entity_id == batch.c.layer_id, layer.c.project_id == batch.c.project_id,
        ))).where(
            batch.c.kind == "review_batch", layer.c.kind == "layer", batch.c.project_id == str(project_id),
            batch.c.payload["state"].as_string().not_in(("completed", "cancelled")),
        )
        if not include_archived_layers:
            query = query.where(layer.c.archived.is_(False))
        with self._scope() as connection:
            rows = connection.execute(query.order_by(batch.c.sort_order, batch.c.entity_id)).scalars()
            return tuple(decode_model(self._class("review_batch"), raw) for raw in rows)

    def list_active_review_batches(
        self, project_id: Any, layer_id: Any, *, as_of: datetime | None = None
    ) -> tuple[Any, ...]:
        return self._list(
            "review_batch", "project_id", project_id, layer_id=layer_id,
            excluded_states=("completed", "cancelled"),
            include_archived=True, as_of=as_of,
        )

    def list_review_batches(
        self,
        project_id: Any,
        *,
        layer_id: Any | None = None,
        frame_ids: tuple[str, ...] | None = None,
        as_of: datetime | None = None,
    ) -> tuple[Any, ...]:
        return self._list(
            "review_batch", "project_id", project_id, layer_id=layer_id,
            review_frame_ids=frame_ids,
            include_archived=True, as_of=as_of,
        )

    def get_work_order(self, order_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get("work_order", order_id, as_of=as_of)

    def save_work_order(self, order: Any) -> None:
        self._save("work_order", order)

    def list_work_order_observations(self, project_id, order_id):
        sa, _ = _sqlalchemy()
        statement = sa.select(self.temporal).where(
            self.temporal.c.kind == "work_order", self.temporal.c.project_id == str(project_id),
            self.temporal.c.entity_id == str(order_id),
        ).order_by(self.temporal.c.valid_from, self.temporal.c.sequence).limit(10001)
        with self._scope() as connection:
            rows = connection.execute(statement).mappings().all()
        if len(rows) > 10000:
            raise ValueError("Legacy work order has more than 10000 cached observations")
        return tuple(dict(recorded_at=row["valid_from"].isoformat(),
            valid_to=None if row["valid_to"] is None else row["valid_to"].isoformat(),
            snapshot=row["payload"]) for row in rows)

    def file_work_job_ids(self, project_id, job_ids):
        sa, _ = _sqlalchemy()
        t = self.current
        related = t.c.payload["related_job_id"].as_string()
        query = sa.select(related).distinct().where(t.c.kind == "work_order", t.c.project_id == str(project_id),
            t.c.payload["transport"].as_string() == "files", related.in_(tuple(job_ids)))
        with self._scope() as connection:
            return frozenset(connection.execute(query).scalars())

    def list_work_orders(
        self, project_id: Any, *, as_of: datetime | None = None,
        assignee_ids: tuple[str, ...] | None = None, idempotency_key: str | None = None,
        created_by_ids: tuple[str, ...] | None = None,
    ) -> tuple[Any, ...]:
        return self._list(
            "work_order", "project_id", project_id, include_archived=True, as_of=as_of,
            assignee_ids=assignee_ids, created_by_ids=created_by_ids, idempotency_key=idempotency_key,
        )

    def get_note(self, note_id: str, *, as_of: datetime | None = None) -> Any | None:
        return self._get("note", note_id, as_of=as_of)

    def list_notes(
        self,
        project_id: Any,
        *,
        layer_id: Any | None = None,
        frame_id: str | None = None,
        as_of: datetime | None = None,
    ) -> tuple[Any, ...]:
        return self._list(
            "note", "project_id", project_id, layer_id=layer_id,
            frame_id=frame_id,
            include_archived=True, as_of=as_of,
        )

    def save_note(self, note: Any) -> None:
        self._save("note", note)


__all__ = ["PostgresProjectionStore"]
