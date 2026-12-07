"""manager_app: show frame file properties."""

from __future__ import annotations
from collections.abc import Mapping
from dataclasses import replace
from kraken_manager.domain.artifacts import ArtifactSeries, ArtifactVersion
from kraken_manager.presentation.qt import (
    ObjectPropertiesSnapshot,
)

from kraken_hub.presentation.qt.parts.file_history import file_history_entries, review_performer_names


class ShowFrameFilePropertiesMixin:
    def _show_frame_file_properties(
        self,
        label: str,
        series: ArtifactSeries,
        active: ArtifactVersion,
    ) -> None:
        project_id = series.project_id
        versions = self.service.artifact_versions(project_id, series.id)
        authors = {str(version.author_principal_id) for version in versions}
        authors.add(str(active.author_principal_id))
        principals = self.service.principal_names(project_id, authors)
        history = self.service.history(project_id, scope_id=str(series.id))
        version_labels = {
            str(version.id): f"{version.filename} ({version.created_at.isoformat()})" for version in versions
        }

        def export_version(row: Mapping[str, object]) -> None:
            from PyQt6.QtWidgets import QFileDialog, QMessageBox

            version = row.get("_version")
            if not isinstance(version, ArtifactVersion):
                return
            destination, _selected_filter = QFileDialog.getSaveFileName(
                self.shell,
                "Выгрузить файл",
                version.filename,
            )
            if not destination:
                return
            try:
                self.service.export_artifact_version(
                    project_id,
                    version,
                    destination,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                QMessageBox.warning(
                    self.shell,
                    "Не удалось выгрузить файл",
                    str(exc),
                )

        version_rows = tuple(
            {
                "_version": version,
                "filename": version.filename,
                "size": f"{version.size_bytes:,}".replace(",", " ") + " байт",
                "sha256": version.sha256,
                "author": principals.get(
                    str(version.author_principal_id),
                    str(version.author_principal_id),
                ),
                "created_at": version.created_at.isoformat(),
                "parent": (
                    "—"
                    if version.parent_version_id is None
                    else version_labels.get(str(version.parent_version_id), f"Версия {version.parent_version_id}")
                ),
                "tool": " ".join(value for value in (version.tool_name, version.tool_version) if value) or "—",
                "provenance": dict(version.parameters),
                "active": version.id == active.id,
            }
            for version in versions
        )

        def linked_versions(entry):
            identifiers = set(entry.payload.get("_linked_version_ids", ()))
            rows = tuple(row for row in version_rows if str(row["_version"].id) in identifiers)
            if not rows:
                return None
            return replace(
                snapshot,
                title="Версии файла в событии",
                properties=(
                    ("Дата события", entry.recorded_at),
                    ("Файлы", "\n".join(version_labels[str(row["_version"].id)] for row in rows)),
                ),
                history=(),
                versions=rows,
                temporal_loader=None,
            )

        snapshot = ObjectPropertiesSnapshot(
            title=f"{label}: {active.filename}",
            object_kind="artifact-version",
            properties=(
                ("Логическое название", series.name),
                ("Идентификатор серии", str(series.id)),
                ("Область", series.scope.value),
                ("Имя файла", active.filename),
                ("Размер", active.size_bytes),
                ("SHA-256", active.sha256),
                (
                    "Хранение",
                    "В базе" if active.blob is not None else "Внешняя ссылка",
                ),
                (
                    "Внешний путь",
                    None if active.external is None else active.external.uri,
                ),
                ("Автор", principals.get(str(active.author_principal_id), str(active.author_principal_id))),
                ("Создан", active.created_at.isoformat()),
                (
                    "Родительская версия",
                    None
                    if active.parent_version_id is None
                    else version_labels.get(str(active.parent_version_id), f"Версия {active.parent_version_id}"),
                ),
                ("Инструмент", active.tool_name),
                ("Версия инструмента", active.tool_version),
                ("Параметры создания", dict(active.parameters)),
            ),
            history=file_history_entries(
                history,
                frame_id=str(getattr(series, "frame_id", "") or ""),
                versions=versions,
                performer_names=review_performer_names(self.service, history),
            ),
            versions=version_rows,
            version_actions=(("Выгрузить", export_version),),
            temporal_loader=linked_versions,
        )
        self._open_properties(snapshot)
