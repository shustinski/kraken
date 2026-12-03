"""manager_app: active frame files."""
from __future__ import annotations
from kraken_manager.domain.artifacts import ArtifactSeries, ArtifactVersion


class ActiveFrameFilesMixin:
    def _active_frame_files(
        self,
        x: int,
        y: int,
        *,
        representation_combo=None,
    ) -> tuple[tuple[str, ArtifactSeries, ArtifactVersion], ...]:
        workspace = self._workspace
        project_id = str(self._project_id or "")
        layer_id = str(
            getattr(workspace, "_selected_layer_id", "") if workspace else ""
        )
        if workspace is None or not project_id or not layer_id:
            return ()
        combos = ((workspace.image_representation_combo, workspace.vector_representation_combo)
                  if representation_combo is None else (representation_combo,))
        if not any(combo.currentData() for combo in combos):
            return ()
        project = self.service.get_project(project_id)
        if project is None:
            return ()
        frame_id = str(project.frame_id_at(int(x), int(y)))
        files: list[tuple[str, ArtifactSeries, ArtifactVersion]] = []
        for combo in combos:
            representation_id = str(combo.currentData() or "")
            if not representation_id:
                continue
            series = next(
                (
                    candidate
                    for candidate in self.service.list_artifact_series(
                        project.id,
                        layer_id=layer_id,
                        representation_id=representation_id,
                        frame_id=frame_id,
                    )
                    if str(candidate.frame_id or "") == frame_id
                    and not candidate.archived
                ),
                None,
            )
            if series is None:
                continue
            version = self.service.active_artifact_version(project.id, series.id)
            if version is not None:
                files.append(
                    (
                        combo.currentText() or series.name,
                        series,
                        version,
                    )
                )
        return tuple(files)
