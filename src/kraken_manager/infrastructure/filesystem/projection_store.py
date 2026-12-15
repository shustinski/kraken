from __future__ import annotations

from kraken_manager.domain.artifacts import select_catalog_versions

import json
import os
import sqlite3
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._atomic import fsync_directory
from ._codec import decode_model, encode_model
from .event_store import StoredEvent, _json_compatible
from .layout import FileProjectLayout
from . import matrix_coordinates


class _ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> bool:
        try:
            return bool(super().__exit__(exc_type, exc_value, traceback))
        finally:
            self.close()


@dataclass(frozen=True, slots=True)
class ProjectionMutation:
    namespace: str
    key: str
    value: Mapping[str, Any] | None

    @classmethod
    def delete(cls, namespace: str, key: str) -> ProjectionMutation:
        return cls(namespace=namespace, key=key, value=None)


class SQLiteProjectionStore:
    """Disposable current/temporal projection cache for a file project."""

    SCHEMA_VERSION = 1

    def __init__(self, catalog_root: str | Path, project_id: str) -> None:
        self.layout = FileProjectLayout(Path(catalog_root), project_id)
        self.layout.ensure_directories()
        self.path = self.layout.index_path
        self._ensure_schema()

    @staticmethod
    def _connect_path(path: Path) -> sqlite3.Connection:
        connection = sqlite3.connect(path, timeout=30.0, factory=_ClosingConnection)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _connect(self) -> sqlite3.Connection:
        return self._connect_path(self.path)

    @classmethod
    def _create_schema(cls, connection: sqlite3.Connection) -> None:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS index_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            ) WITHOUT ROWID;

            CREATE TABLE IF NOT EXISTS indexed_events (
                global_position INTEGER PRIMARY KEY,
                event_id TEXT NOT NULL UNIQUE,
                stream_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                event_type TEXT,
                recorded_at TEXT,
                event_json TEXT NOT NULL,
                UNIQUE(stream_id, revision)
            );
            CREATE INDEX IF NOT EXISTS ix_indexed_events_stream
                ON indexed_events(stream_id, revision);
            CREATE INDEX IF NOT EXISTS ix_indexed_events_time
                ON indexed_events(recorded_at, global_position);
            CREATE INDEX IF NOT EXISTS ix_indexed_events_type
                ON indexed_events(event_type, global_position);

            CREATE TABLE IF NOT EXISTS projection_history (
                namespace TEXT NOT NULL,
                entity_key TEXT NOT NULL,
                event_position INTEGER NOT NULL,
                recorded_at TEXT,
                value_json TEXT,
                is_deleted INTEGER NOT NULL CHECK(is_deleted IN (0, 1)),
                PRIMARY KEY(namespace, entity_key, event_position),
                FOREIGN KEY(event_position) REFERENCES indexed_events(global_position)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS ix_projection_history_position
                ON projection_history(namespace, event_position);
            CREATE INDEX IF NOT EXISTS ix_projection_history_time
                ON projection_history(namespace, recorded_at, entity_key);

            CREATE TABLE IF NOT EXISTS current_projections (
                namespace TEXT NOT NULL,
                entity_key TEXT NOT NULL,
                event_position INTEGER NOT NULL,
                recorded_at TEXT,
                value_json TEXT NOT NULL,
                PRIMARY KEY(namespace, entity_key),
                FOREIGN KEY(event_position) REFERENCES indexed_events(global_position)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS ix_current_projections_position
                ON current_projections(namespace, event_position);

            CREATE TABLE IF NOT EXISTS typed_model_history (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                model_type TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                project_id TEXT,
                layer_id TEXT,
                parent_id TEXT,
                archived INTEGER NOT NULL DEFAULT 0,
                active INTEGER NOT NULL DEFAULT 0,
                sort_order INTEGER NOT NULL DEFAULT 0,
                recorded_at TEXT NOT NULL,
                value_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_typed_model_history_temporal
                ON typed_model_history(model_type, entity_id, recorded_at, sequence);

            CREATE TABLE IF NOT EXISTS typed_current_models (
                model_type TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                project_id TEXT,
                layer_id TEXT,
                parent_id TEXT,
                archived INTEGER NOT NULL DEFAULT 0,
                active INTEGER NOT NULL DEFAULT 0,
                sort_order INTEGER NOT NULL DEFAULT 0,
                recorded_at TEXT NOT NULL,
                value_json TEXT NOT NULL,
                PRIMARY KEY(model_type, entity_id)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS ix_typed_current_project
                ON typed_current_models(model_type, project_id, archived, sort_order, entity_id);
            CREATE INDEX IF NOT EXISTS ix_typed_current_layer
                ON typed_current_models(model_type, layer_id, archived, sort_order, entity_id);
            CREATE INDEX IF NOT EXISTS ix_typed_current_parent
                ON typed_current_models(model_type, parent_id, active, entity_id);
            CREATE INDEX IF NOT EXISTS ix_typed_current_frame
                ON typed_current_models(model_type, json_extract(value_json, '$.frame_id'))
                WHERE json_extract(value_json, '$.frame_id') IS NOT NULL;
            CREATE INDEX IF NOT EXISTS ix_typed_blob_digest
                ON typed_current_models(json_extract(value_json, '$.blob.sha256'), parent_id)
                WHERE model_type = 'artifact_version';
            CREATE INDEX IF NOT EXISTS ix_typed_work_assignee
                ON typed_current_models(project_id, json_extract(value_json, '$.assignee_id'))
                WHERE model_type = 'work_order';
            CREATE INDEX IF NOT EXISTS ix_typed_work_key
                ON typed_current_models(project_id, json_extract(value_json, '$.idempotency_key'))
                WHERE model_type = 'work_order';
            CREATE INDEX IF NOT EXISTS ix_typed_history_frame
                ON typed_model_history(model_type, project_id, json_extract(value_json, '$.frame_id'), recorded_at)
                WHERE json_extract(value_json, '$.frame_id') IS NOT NULL;
            """
        )
        matrix_coordinates.create_schema(connection)
        connection.execute(
            "INSERT OR REPLACE INTO index_metadata(key, value) VALUES ('schema_version', ?)",
            (str(cls.SCHEMA_VERSION),),
        )

    def _ensure_schema(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            self._create_schema(connection)

    @staticmethod
    def _event_parts(event: StoredEvent | Mapping[str, Any]) -> tuple[dict[str, Any], int]:
        if isinstance(event, StoredEvent):
            return event.to_dict(), event.global_position
        value = dict(event)
        try:
            position = int(value.pop("global_position"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("indexed event requires a positive global_position") from exc
        if position <= 0:
            raise ValueError("global_position must be positive")
        return value, position

    @staticmethod
    def _canonical_json(value: Any) -> str:
        return json.dumps(_json_compatible(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def _apply(
        cls,
        connection: sqlite3.Connection,
        event: StoredEvent | Mapping[str, Any],
        mutations: Iterable[ProjectionMutation],
    ) -> None:
        value, position = cls._event_parts(event)
        try:
            event_id = str(value["event_id"])
            stream_id = str(value["stream_id"])
            revision = int(value["revision"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("indexed event has an incomplete envelope") from exc
        event_type = value.get("event_type", value.get("type"))
        recorded_at = value.get("recorded_at")
        if isinstance(recorded_at, datetime):
            recorded_at = recorded_at.isoformat()
        event_json = cls._canonical_json(value)

        existing = connection.execute(
            "SELECT event_json FROM indexed_events WHERE global_position = ? OR event_id = ?",
            (position, event_id),
        ).fetchone()
        if existing is not None:
            if existing["event_json"] != event_json:
                raise ValueError(f"event index conflict at position {position}")
            return

        connection.execute(
            """
            INSERT INTO indexed_events(
                global_position, event_id, stream_id, revision, event_type, recorded_at, event_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (position, event_id, stream_id, revision, event_type, recorded_at, event_json),
        )

        for mutation in mutations:
            if not mutation.namespace or not mutation.key:
                raise ValueError("projection namespace and key must be non-empty")
            encoded = None if mutation.value is None else cls._canonical_json(mutation.value)
            connection.execute(
                """
                INSERT INTO projection_history(
                    namespace, entity_key, event_position, recorded_at, value_json, is_deleted
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    mutation.namespace,
                    mutation.key,
                    position,
                    recorded_at,
                    encoded,
                    int(mutation.value is None),
                ),
            )
            if mutation.value is None:
                connection.execute(
                    "DELETE FROM current_projections WHERE namespace = ? AND entity_key = ?",
                    (mutation.namespace, mutation.key),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO current_projections(
                        namespace, entity_key, event_position, recorded_at, value_json
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(namespace, entity_key) DO UPDATE SET
                        event_position = excluded.event_position,
                        recorded_at = excluded.recorded_at,
                        value_json = excluded.value_json
                    WHERE excluded.event_position >= current_projections.event_position
                    """,
                    (mutation.namespace, mutation.key, position, recorded_at, encoded),
                )
        connection.execute(
            "INSERT OR REPLACE INTO index_metadata(key, value) VALUES ('checkpoint', ?)",
            (str(position),),
        )

    def apply(
        self,
        event: StoredEvent | Mapping[str, Any],
        mutations: Iterable[ProjectionMutation] = (),
    ) -> None:
        with self._connect() as connection:
            self._apply(connection, event, mutations)

    def get(
        self,
        namespace: str,
        key: str,
        *,
        as_of_position: int | None = None,
        as_of: datetime | str | None = None,
    ) -> Mapping[str, Any] | None:
        if as_of_position is not None and as_of is not None:
            raise ValueError("choose either as_of_position or as_of")
        with self._connect() as connection:
            if as_of_position is None and as_of is None:
                row = connection.execute(
                    "SELECT value_json FROM current_projections WHERE namespace = ? AND entity_key = ?",
                    (namespace, key),
                ).fetchone()
                return None if row is None else json.loads(row["value_json"])

            if as_of_position is not None:
                row = connection.execute(
                    """
                    SELECT value_json, is_deleted FROM projection_history
                    WHERE namespace = ? AND entity_key = ? AND event_position <= ?
                    ORDER BY event_position DESC LIMIT 1
                    """,
                    (namespace, key, as_of_position),
                ).fetchone()
            else:
                timestamp = as_of.isoformat() if isinstance(as_of, datetime) else str(as_of)
                row = connection.execute(
                    """
                    SELECT value_json, is_deleted FROM projection_history
                    WHERE namespace = ? AND entity_key = ? AND recorded_at <= ?
                    ORDER BY recorded_at DESC, event_position DESC LIMIT 1
                    """,
                    (namespace, key, timestamp),
                ).fetchone()
            if row is None or row["is_deleted"]:
                return None
            return json.loads(row["value_json"])

    def scan(
        self,
        namespace: str,
        *,
        prefix: str = "",
        after_key: str | None = None,
        limit: int = 1000,
    ) -> list[tuple[str, Mapping[str, Any]]]:
        if limit <= 0:
            return []
        lower = max(prefix, after_key or "")
        upper = prefix + "\U0010ffff"
        operator = ">" if after_key is not None else ">="
        query = f"""
            SELECT entity_key, value_json FROM current_projections
            WHERE namespace = ? AND entity_key {operator} ? AND entity_key < ?
            ORDER BY entity_key LIMIT ?
        """
        with self._connect() as connection:
            rows = connection.execute(query, (namespace, lower, upper, limit)).fetchall()
        return [(row["entity_key"], json.loads(row["value_json"])) for row in rows]

    def history(
        self,
        *,
        after_position: int = 0,
        limit: int = 1000,
        stream_id: str | None = None,
    ) -> list[StoredEvent]:
        clauses = ["global_position > ?"]
        parameters: list[Any] = [after_position]
        if stream_id is not None:
            clauses.append("stream_id = ?")
            parameters.append(stream_id)
        parameters.append(limit)
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT global_position, event_json FROM indexed_events
                WHERE {' AND '.join(clauses)}
                ORDER BY global_position LIMIT ?
                """,
                parameters,
            ).fetchall()
        return [StoredEvent(json.loads(row["event_json"]), row["global_position"]) for row in rows]

    @staticmethod
    def _model_class(model_type: str) -> type[Any]:
        from kraken_manager.domain.artifacts import ArtifactSeries, ArtifactVersion, NoteRevision
        from kraken_manager.domain.project import Layer, Project, Representation
        from kraken_manager.domain.workflows import PluginJob, ReviewBatch
        from kraken_manager.domain.work_orders import WorkOrder

        classes = {
            "project": Project,
            "layer": Layer,
            "representation": Representation,
            "artifact_series": ArtifactSeries,
            "artifact_version": ArtifactVersion,
            "plugin_job": PluginJob,
            "review_batch": ReviewBatch,
            "work_order": WorkOrder,
            "note": NoteRevision,
        }
        return classes[model_type]

    @staticmethod
    def _is_archived(model: Any) -> bool:
        if bool(getattr(model, "archived", False)):
            return True
        state = getattr(model, "state", None)
        return getattr(state, "value", state) == "archived"

    def _save_typed(
        self,
        model_type: str,
        model: Any,
        *,
        active: bool | None = None,
        recorded_at: datetime | None = None,
    ) -> None:
        entity_id = str(getattr(model, "id", getattr(model, "note_id", "")))
        if not entity_id:
            raise ValueError(f"{model_type} projection has no identity")
        project_id = getattr(model, "project_id", None)
        layer_id = getattr(model, "layer_id", None)
        parent_id = getattr(model, "series_id", None)
        archived = self._is_archived(model)
        active_value = bool(getattr(model, "active", False) if active is None else active)
        sort_order = int(getattr(model, "order", 0))
        recorded_at_text = (recorded_at or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
        value_json = self._canonical_json(encode_model(model))
        parameters = (
            model_type,
            entity_id,
            None if project_id is None else str(project_id),
            None if layer_id is None else str(layer_id),
            None if parent_id is None else str(parent_id),
            int(archived),
            int(active_value),
            sort_order,
            recorded_at_text,
            value_json,
        )
        with self._connect() as connection:
            if model_type in {"project", "artifact_series", "artifact_version"}:
                matrix_coordinates.invalidate(connection)
            if model_type == "artifact_version" and active_value:
                connection.execute(
                    "UPDATE typed_current_models SET active = 0 WHERE model_type = ? AND parent_id = ?",
                    (model_type, str(parent_id)),
                )
            connection.execute(
                """
                INSERT INTO typed_model_history(
                    model_type, entity_id, project_id, layer_id, parent_id,
                    archived, active, sort_order, recorded_at, value_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                parameters,
            )
            connection.execute(
                """
                INSERT INTO typed_current_models(
                    model_type, entity_id, project_id, layer_id, parent_id,
                    archived, active, sort_order, recorded_at, value_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_type, entity_id) DO UPDATE SET
                    project_id = excluded.project_id,
                    layer_id = excluded.layer_id,
                    parent_id = excluded.parent_id,
                    archived = excluded.archived,
                    active = excluded.active,
                    sort_order = excluded.sort_order,
                    recorded_at = excluded.recorded_at,
                    value_json = excluded.value_json
                """,
                parameters,
            )

    def _get_typed(
        self,
        model_type: str,
        entity_id: Any,
        *,
        as_of: datetime | None = None,
    ) -> Any | None:
        with self._connect() as connection:
            if as_of is None:
                row = connection.execute(
                    "SELECT value_json FROM typed_current_models WHERE model_type = ? AND entity_id = ?",
                    (model_type, str(entity_id)),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    SELECT value_json FROM typed_model_history
                    WHERE model_type = ? AND entity_id = ? AND recorded_at <= ?
                    ORDER BY recorded_at DESC, sequence DESC LIMIT 1
                    """,
                    (model_type, str(entity_id), as_of.isoformat()),
                ).fetchone()
        if row is None:
            return None
        return decode_model(self._model_class(model_type), json.loads(row["value_json"]))

    def _list_typed(
        self,
        model_type: str,
        field: str,
        value: Any,
        *,
        include_archived: bool,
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
            raise ValueError("unsupported typed projection filter")
        archived_clause = "" if include_archived else "AND archived = 0"
        filters = []
        parameters = []
        for column, identifier in (
            ("layer_id", layer_id),
            ("json_extract(value_json, '$.frame_id')", frame_id),
            ("json_extract(value_json, '$.representation_id')", representation_id),
        ):
            if identifier is not None:
                filters.append(f"AND {column} = ?")
                parameters.append(str(identifier))
        for column, values in (("entity_id", series_ids), ("json_extract(value_json, '$.scope')", scopes)):
            if values is not None:
                filters.append(f"AND {column} IN (SELECT value FROM json_each(?))")
                parameters.append(json.dumps(values))
        scope_clause = " ".join(filters)
        latest_filters = []
        for expression, expected in (
            ("json_extract(value_json, '$.kind')", representation_kind),
            ("json_extract(value_json, '$.source_image_representation_id')", source_image_representation_id),
            ("CASE WHEN json_extract(value_json, '$.kind') = 'vector' THEN 'vector' "
             "ELSE COALESCE(json_extract(value_json, '$.purpose'), 'source') END", purpose),
        ):
            if expected is not None:
                latest_filters.append(f"AND {expression} = ?")
                parameters.append(str(expected))
        if review_frame_ids is not None:
            latest_filters.append("AND EXISTS (SELECT 1 FROM json_each(value_json, '$.items') AS item "
                                  "WHERE json_extract(item.value, '$.frame_id') IN (SELECT value FROM json_each(?)))")
            parameters.append(json.dumps(review_frame_ids))
        participants = []
        for field_name, identifiers in (("assignee_id", assignee_ids), ("created_by", created_by_ids)):
            if identifiers is not None:
                participants.append(f"json_extract(value_json, '$.{field_name}') IN (SELECT value FROM json_each(?))")
                parameters.append(json.dumps(identifiers))
        if participants:
            latest_filters.append("AND (" + " OR ".join(participants) + ")")
        if idempotency_key is not None:
            latest_filters.append("AND json_extract(value_json, '$.idempotency_key') = ?")
            parameters.append(idempotency_key)
        if excluded_states:
            placeholders = ", ".join("?" for _ in excluded_states)
            latest_filters.append(f"AND json_extract(value_json, '$.state') NOT IN ({placeholders})")
            parameters.extend(excluded_states)
        latest_clause = " ".join(latest_filters)
        with self._connect() as connection:
            if as_of is None:
                rows = connection.execute(
                    f"""
                    SELECT value_json FROM typed_current_models
                    WHERE model_type = ? AND {field} = ? {scope_clause} {archived_clause} {latest_clause}
                    ORDER BY sort_order, entity_id
                    """,
                    (model_type, str(value), *parameters),
                ).fetchall()
            else:
                rows = connection.execute(
                    f"""
                    WITH ranked AS (
                        SELECT value_json, archived, sort_order, entity_id, layer_id,
                               ROW_NUMBER() OVER (
                                   PARTITION BY entity_id
                                   ORDER BY recorded_at DESC, sequence DESC
                               ) AS rank
                        FROM typed_model_history
                        WHERE model_type = ? AND {field} = ? AND recorded_at <= ? {scope_clause}
                    )
                    SELECT value_json FROM ranked
                    WHERE rank = 1 {archived_clause} {latest_clause}
                    ORDER BY sort_order, entity_id
                    """,
                    (model_type, str(value), as_of.isoformat(), *parameters),
                ).fetchall()
        model_class = self._model_class(model_type)
        return tuple(decode_model(model_class, json.loads(row["value_json"])) for row in rows)

    # Typed ProjectionStore port -------------------------------------------------
    def get_project(self, project_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get_typed("project", project_id, as_of=as_of)

    def save_project(self, project: Any) -> None:
        self._save_typed("project", project)

    def get_layer(self, layer_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get_typed("layer", layer_id, as_of=as_of)

    def list_layers(
        self, project_id: Any, *, include_archived: bool = False, as_of: datetime | None = None
    ) -> tuple[Any, ...]:
        return self._list_typed(
            "layer", "project_id", project_id, include_archived=include_archived, as_of=as_of
        )

    def layer_names(self, project_id: Any, layer_ids: tuple[str, ...]) -> dict[str, str]:
        if not layer_ids:
            return {}
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT entity_id, json_extract(value_json, '$.name') AS name FROM typed_current_models "
                "WHERE model_type = 'layer' AND project_id = ? "
                "AND entity_id IN (SELECT value FROM json_each(?))",
                (str(project_id), json.dumps(layer_ids)),
            ).fetchall()
        return {str(row["entity_id"]): str(row["name"]) for row in rows}

    def save_layer(self, layer: Any) -> None:
        self._save_typed("layer", layer)

    def get_representation(self, representation_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get_typed("representation", representation_id, as_of=as_of)

    def list_representations(
        self, layer_id: Any, *, include_archived: bool = False, as_of: datetime | None = None,
        kind: str | None = None, source_image_representation_id: str | None = None, purpose: str | None = None,
    ) -> tuple[Any, ...]:
        return self._list_typed(
            "representation", "layer_id", layer_id, include_archived=include_archived, as_of=as_of,
            representation_kind=kind, source_image_representation_id=source_image_representation_id, purpose=purpose,
        )

    def save_representation(self, representation: Any) -> None:
        self._save_typed("representation", representation)

    def get_artifact_series(self, series_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get_typed("artifact_series", series_id, as_of=as_of)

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
        return self._list_typed(
            "artifact_series", "project_id", project_id, layer_id=layer_id,
            representation_id=representation_id, frame_id=frame_id,
            scopes=scopes, series_ids=series_ids, include_archived=include_archived, as_of=as_of,
        )

    def frame_series_ids(self, project_id, frame_ids) -> dict[str, str]:
        with self._connect() as connection:
            return dict(connection.execute(
                """
                SELECT entity_id, json_extract(value_json, '$.frame_id') FROM typed_current_models
                WHERE model_type = 'artifact_series' AND project_id = ? AND archived = 0
                  AND json_extract(value_json, '$.frame_id') IN (SELECT value FROM json_each(?))
                """, (str(project_id), json.dumps(tuple(frame_ids))),
            ))

    def save_artifact_series(self, series: Any) -> None:
        self._save_typed("artifact_series", series)

    def artifact_version_by_digest(self, project_id, digest):
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT v.value_json FROM typed_current_models AS s JOIN typed_current_models AS v
                  ON v.model_type = 'artifact_version' AND v.parent_id = s.entity_id
                WHERE s.model_type = 'artifact_series' AND s.project_id = ?
                  AND json_extract(v.value_json, '$.blob.sha256') = ?
                LIMIT 1
                """, (str(project_id), digest),
            ).fetchone()
        return None if row is None else decode_model(self._model_class("artifact_version"), json.loads(row[0]))

    def artifact_version_catalog(self, project_id, category, *, layer_id=None):
        conditions = ["s.project_id = ?", "s.archived = 0"]
        args = [str(project_id)]
        if layer_id is not None:
            conditions.append("s.layer_id = ?")
            args.append(str(layer_id))
        if category in {"model", "managed_attachment"}:
            conditions.extend((
                "json_extract(s.value_json, '$.scope') = 'layer_attachment'",
                "json_extract(v.value_json, '$.blob.sha256') IS NOT NULL",
            ))
        if category in {"dataset", "model"}:
            conditions.append("""
                (CASE WHEN json_type(v.value_json, '$.parameters.artifact_role') IS NULL
                      THEN json_extract(v.value_json, '$.parameters.plugin_output_role')
                      ELSE json_extract(v.value_json, '$.parameters.artifact_role') END) = ?
                AND COALESCE(json_extract(v.value_json, '$.parameters.plugin_output_role'), ?) = ?
            """)
            args.extend((category, category, category))
        order = "s.sort_order, s.entity_id, v.sort_order, v.entity_id"
        if category == "dataset":
            conditions.append("json_extract(v.value_json, '$.media_type') = 'application/zip'")
            order = "json_extract(v.value_json, '$.created_at') DESC, " + order + " LIMIT 1"
        with self._connect() as connection:
            rows = connection.execute(f"""
                SELECT json_extract(s.value_json, '$.name'), s.layer_id, v.value_json
                FROM typed_current_models AS s JOIN typed_current_models AS v
                  ON v.model_type = 'artifact_version' AND v.parent_id = s.entity_id
                WHERE s.model_type = 'artifact_series' AND {" AND ".join(conditions)}
                ORDER BY {order}
                """, args)
            return select_catalog_versions(category, (
                (name, layer, decode_model(self._model_class("artifact_version"), json.loads(raw)))
                for name, layer, raw in rows
            ))

    def source_version_preview(self, project_id, layer_id, representation_id):
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT COUNT(*) OVER (), json_extract(v.value_json, '$.filename'), v.entity_id,
                       json_extract(v.value_json, '$.sha256')
                FROM typed_current_models AS s JOIN typed_current_models AS v
                  ON v.model_type = 'artifact_version' AND v.parent_id = s.entity_id AND v.active = 1
                WHERE s.model_type = 'artifact_series' AND s.project_id = ? AND s.layer_id = ?
                  AND s.archived = 0 AND json_extract(s.value_json, '$.representation_id') = ?
                ORDER BY s.sort_order, s.entity_id LIMIT 100
                """, (str(project_id), str(layer_id), str(representation_id))).fetchall()
        return (rows[0][0] if rows else 0), tuple((name, identifier, digest) for _, name, identifier, digest in rows)

    def representation_frame_count(self, project_id, layer_id, representation_id):
        with self._connect() as connection:
            matrix_coordinates.ensure_snapshot(connection)
            return connection.execute(
                "SELECT count(*) FROM matrix_coordinates WHERE project_id=? AND layer_id=? AND representation_id=?",
                (str(project_id), str(layer_id), str(representation_id)),
            ).fetchone()[0]

    def selected_frame_versions(self, project_id, layer_id, representation_id, coordinates):
        with self._connect() as connection:
            matrix_coordinates.ensure_snapshot(connection)
            rows = connection.execute(
                """
                SELECT c.x, c.y, c.frame_id, v.value_json
                FROM json_each(?) AS selected
                CROSS JOIN matrix_coordinates AS c
                JOIN typed_current_models AS v ON v.model_type = 'artifact_version' AND v.entity_id = c.version_id
                WHERE c.project_id = ? AND c.layer_id = ? AND c.representation_id = ?
                  AND c.y = json_extract(selected.value, '$[1]')
                  AND c.x = json_extract(selected.value, '$[0]')
                ORDER BY c.series_id
                """,
                (json.dumps(coordinates), str(project_id), str(layer_id), str(representation_id)),
            ).fetchall()
        model = self._model_class("artifact_version")
        return {(x, y): (frame_id, decode_model(model, json.loads(payload))) for x, y, frame_id, payload in rows}

    def matrix_frame_rows(self, project_id: Any, layer_id: Any, representation_id: Any, bounds):
        with self._connect() as connection:
            values = matrix_coordinates.rows(connection, project_id, layer_id, representation_id, bounds)
        series_model = self._model_class("artifact_series")
        version_model = self._model_class("artifact_version")
        return tuple(
            (decode_model(series_model, json.loads(row["series_json"])),
             decode_model(version_model, json.loads(row["version_json"])), (row["x"], row["y"]))
            for row in values
        )

    def has_matrix_frames(self, project_id: Any, layer_id: Any, representation_id: Any) -> bool:
        with self._connect() as connection:
            return matrix_coordinates.has_frames(connection, project_id, layer_id, representation_id)

    def get_artifact_version(self, version_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get_typed("artifact_version", version_id, as_of=as_of)

    def get_active_artifact_version(self, series_id: Any, *, as_of: datetime | None = None) -> Any | None:
        with self._connect() as connection:
            table = "typed_current_models" if as_of is None else "typed_model_history"
            time_clause = "" if as_of is None else "AND recorded_at <= ?"
            parameters = (str(series_id),) if as_of is None else (str(series_id), as_of.isoformat())
            row = connection.execute(
                f"""
                SELECT value_json FROM {table}
                WHERE model_type = 'artifact_version' AND parent_id = ? AND active = 1 {time_clause}
                ORDER BY recorded_at DESC{', sequence DESC' if as_of is not None else ''} LIMIT 1
                """,
                parameters,
            ).fetchone()
        if row is None:
            return None
        return decode_model(self._model_class("artifact_version"), json.loads(row["value_json"]))

    def list_active_artifact_versions(self, series_ids: Any) -> dict[str, Any]:
        identifiers = tuple(dict.fromkeys(str(series_id) for series_id in series_ids))
        if not identifiers:
            return {}
        versions: dict[str, Any] = {}
        model = self._model_class("artifact_version")
        with self._connect() as connection:
            # Bound SQL parameters and decoded rows for large projects. Without
            # statistics SQLite can prefer scanning every version for each
            # request; this schema-owned index selects only requested series.
            for offset in range(0, len(identifiers), 500):
                batch = identifiers[offset:offset + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    f"""
                    SELECT parent_id, value_json
                    FROM typed_current_models INDEXED BY ix_typed_current_parent
                    WHERE model_type = 'artifact_version' AND active = 1
                      AND parent_id IN ({placeholders})
                    """,
                    batch,
                )
                for row in rows:
                    versions[str(row["parent_id"])] = decode_model(model, json.loads(row["value_json"]))
        return versions

    def list_artifact_versions_by_ids(self, version_ids: Iterable[Any]) -> dict[str, Any]:
        identifiers = tuple(dict.fromkeys(str(version_id) for version_id in version_ids))
        if not identifiers:
            return {}
        versions: dict[str, Any] = {}
        model = self._model_class("artifact_version")
        with self._connect() as connection:
            # The (model_type, entity_id) primary key makes each chunk a cheap
            # index seek, mirroring list_active_artifact_versions below.
            for offset in range(0, len(identifiers), 500):
                batch = identifiers[offset:offset + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    f"""
                    SELECT entity_id, value_json
                    FROM typed_current_models
                    WHERE model_type = 'artifact_version' AND entity_id IN ({placeholders})
                    """,
                    batch,
                )
                for entity_id, payload in rows:
                    versions[str(entity_id)] = decode_model(model, json.loads(payload))
        return versions

    def list_artifact_versions_for_series(self, series_ids: Iterable[str]) -> dict[str, tuple[Any, ...]]:
        identifiers = tuple(dict.fromkeys(map(str, series_ids)))
        versions: dict[str, list[Any]] = {}
        model = self._model_class("artifact_version")
        with self._connect() as connection:
            for offset in range(0, len(identifiers), 500):
                batch = identifiers[offset:offset + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    f"SELECT parent_id, value_json FROM typed_current_models INDEXED BY ix_typed_current_parent "
                    f"WHERE model_type = 'artifact_version' AND parent_id IN ({placeholders}) "
                    "ORDER BY json_extract(value_json, '$.created_at'), entity_id",
                    batch,
                )
                for series_id, payload in rows:
                    versions.setdefault(series_id, []).append(decode_model(model, json.loads(payload)))
        return {key: tuple(items) for key, items in versions.items()}

    def list_artifact_versions(
        self, series_id: Any, *, as_of: datetime | None = None
    ) -> tuple[Any, ...]:
        return self._list_typed(
            "artifact_version",
            "parent_id",
            series_id,
            include_archived=True,
            as_of=as_of,
        )

    def save_artifact_version(self, version: Any, *, activate: bool) -> None:
        self._save_typed("artifact_version", version, active=activate)

    def save_plugin_job(self, job: Any) -> None:
        self._save_typed("plugin_job", job)

    def get_plugin_job(self, job_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get_typed("plugin_job", job_id, as_of=as_of)

    def has_unfinished_plugin_jobs(self, project_id, layer_id=None, *, exclude_ids=()) -> bool:
        filters = ["model_type = 'plugin_job'", "project_id = ?",
                   "json_extract(value_json, '$.state') NOT IN ('succeeded', 'failed', 'cancelled')"]
        args = [str(project_id)]
        if layer_id is not None:
            filters.append("layer_id = ?")
            args.append(str(layer_id))
        if exclude_ids:
            filters.append("entity_id NOT IN (SELECT value FROM json_each(?))")
            args.append(json.dumps(tuple(exclude_ids)))
        with self._connect() as connection:
            return connection.execute(
                f"SELECT 1 FROM typed_current_models WHERE {' AND '.join(filters)} LIMIT 1", args,
            ).fetchone() is not None

    def list_plugin_jobs(
        self, project_id: Any, *, as_of: datetime | None = None
    ) -> tuple[Any, ...]:
        return self._list_typed(
            "plugin_job",
            "project_id",
            project_id,
            include_archived=True,
            as_of=as_of,
        )

    def get_review_batch(self, batch_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get_typed("review_batch", batch_id, as_of=as_of)

    def save_review_batch(self, batch: Any) -> None:
        self._save_typed("review_batch", batch)
        from kraken_manager.infrastructure.projections.review_work_orders import synchronize_review_work_orders
        synchronize_review_work_orders(self, batch)

    def list_project_active_review_batches(self, project_id, *, include_archived_layers):
        layer_state = "" if include_archived_layers else "AND l.archived = 0"
        with self._connect() as connection:
            rows = connection.execute(f"""
                SELECT b.value_json FROM typed_current_models AS b JOIN typed_current_models AS l
                  ON l.model_type = 'layer' AND l.entity_id = b.layer_id AND l.project_id = b.project_id
                WHERE b.model_type = 'review_batch' AND b.project_id = ? {layer_state}
                  AND json_extract(b.value_json, '$.state') NOT IN ('completed', 'cancelled')
                ORDER BY b.sort_order, b.entity_id
                """, (str(project_id),))
            return tuple(decode_model(self._model_class("review_batch"), json.loads(row[0])) for row in rows)

    def list_active_review_batches(
        self, project_id: Any, layer_id: Any, *, as_of: datetime | None = None
    ) -> tuple[Any, ...]:
        return self._list_typed(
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
        return self._list_typed(
            "review_batch", "project_id", project_id, layer_id=layer_id,
            review_frame_ids=frame_ids,
            include_archived=True, as_of=as_of,
        )

    def get_work_order(self, order_id: Any, *, as_of: datetime | None = None) -> Any | None:
        return self._get_typed("work_order", order_id, as_of=as_of)

    def save_work_order(self, order: Any) -> None:
        self._save_typed("work_order", order)

    def list_work_order_observations(self, project_id, order_id):
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT recorded_at, value_json FROM typed_model_history "
                "WHERE model_type = 'work_order' AND project_id = ? AND entity_id = ? "
                "ORDER BY recorded_at, sequence LIMIT 10001", (str(project_id), str(order_id)),
            ).fetchall()
        if len(rows) > 10000:
            raise ValueError("Legacy work order has more than 10000 cached observations")
        return tuple(dict(recorded_at=row["recorded_at"], valid_to=None,
                          snapshot=json.loads(row["value_json"])) for row in rows)

    def file_work_job_ids(self, project_id, job_ids):
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT DISTINCT json_extract(value_json, '$.related_job_id') FROM typed_current_models
                WHERE model_type = 'work_order' AND project_id = ? AND json_extract(value_json, '$.transport') = 'files'
                  AND json_extract(value_json, '$.related_job_id') IN (SELECT value FROM json_each(?))
                """, (str(project_id), json.dumps(tuple(job_ids))))
            return frozenset(row[0] for row in rows)

    def list_work_orders(
        self, project_id: Any, *, as_of: datetime | None = None,
        assignee_ids: tuple[str, ...] | None = None, idempotency_key: str | None = None,
        created_by_ids: tuple[str, ...] | None = None,
    ) -> tuple[Any, ...]:
        return self._list_typed(
            "work_order", "project_id", project_id, include_archived=True, as_of=as_of,
            assignee_ids=assignee_ids, created_by_ids=created_by_ids, idempotency_key=idempotency_key,
        )

    def get_note(self, note_id: str, *, as_of: datetime | None = None) -> Any | None:
        return self._get_typed("note", note_id, as_of=as_of)

    def list_notes(
        self,
        project_id: Any,
        *,
        layer_id: Any | None = None,
        frame_id: str | None = None,
        as_of: datetime | None = None,
    ) -> tuple[Any, ...]:
        return self._list_typed(
            "note", "project_id", project_id, layer_id=layer_id,
            frame_id=frame_id,
            include_archived=True, as_of=as_of,
        )

    def save_note(self, note: Any) -> None:
        self._save_typed("note", note)

    @property
    def checkpoint(self) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM index_metadata WHERE key = 'checkpoint'"
            ).fetchone()
        return 0 if row is None else int(row["value"])

    def is_at_checkpoint(self, position: int) -> bool:
        if not self.path.is_file():
            return False
        try:
            return self.checkpoint == position
        except sqlite3.OperationalError as exc:
            if str(exc) == "no such table: index_metadata":
                return False  # A legacy analysis-only index can replace the disposable cache.
            raise

    def rebuild(
        self,
        events: Iterable[StoredEvent | Mapping[str, Any]],
        projector: Callable[[StoredEvent | Mapping[str, Any]], Iterable[ProjectionMutation]] | None = None,
    ) -> int:
        """Build a new index beside the old one and atomically swap it in."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(prefix="read-rebuild-", suffix=".sqlite3", dir=self.path.parent)
        os.close(fd)
        temporary = Path(temporary_name)
        count = 0
        try:
            connection = self._connect_path(temporary)
            try:
                connection.execute("PRAGMA journal_mode = DELETE")
                self._create_schema(connection)
                connection.commit()
                connection.execute("BEGIN IMMEDIATE")
                for event in events:
                    mutations = () if projector is None else projector(event)
                    self._apply(connection, event, mutations)
                    count += 1
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
            finally:
                connection.close()

            with temporary.open("r+b") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            fsync_directory(self.path.parent)
            return count
        finally:
            temporary.unlink(missing_ok=True)
            Path(f"{temporary}-journal").unlink(missing_ok=True)

    def destroy_cache(self) -> None:
        """Delete only the rebuildable index; authoritative events are untouched."""
        from .event_store import FilesystemEventStore
        from kraken_manager.infrastructure.projections.legacy_work_orders import assert_work_orders_replayable

        events = FilesystemEventStore(self.layout.catalog_root, self.layout.project_id)
        with events.lock.hold(events.lock_timeout):
            assert_work_orders_replayable(events, self)
            for suffix in ("", "-wal", "-shm"):
                Path(f"{self.path}{suffix}").unlink(missing_ok=True)
