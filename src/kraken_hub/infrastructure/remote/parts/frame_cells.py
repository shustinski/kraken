"""remote_client: frame cells."""
from __future__ import annotations
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from kraken_manager.application.results import FrameCellSnapshot, FrameManagementState


class FrameCellsMixin:
    def _frame_counts(self, project_id, layer_id, representation_id, **options):
        query = urllib.parse.urlencode({"layer_id": str(layer_id), "representation_id": str(representation_id),
                                        "count_only": "true", **options})
        result = self._call("GET", f"/api/v1/projects/{project_id}/frames?{query}")
        if "count" not in result:
            # Earlier servers return frame records on this route.
            result["count"] = len({item["frame_id"] for item in result["items"] if not item.get("missing")})
        return result

    def representation_frame_count(self, project_id, layer_id, representation_id):
        return int(self._frame_counts(project_id, layer_id, representation_id)["count"])

    def source_frame_counts(self, project_id, layer_id, representation_id) -> tuple[int, int | None]:
        result = self._frame_counts(project_id, layer_id, representation_id, include_registered_count="true")
        count = int(result["count"])
        if "registered_count" in result:
            return count, result["registered_count"]
        # Preserve partial-import detection when connected to an older server.
        binding = self.layer_file_binding(project_id, layer_id) if count else None
        return count, None if binding is None else len(binding.frame_positions)

    def frame_cells(
        self,
        project_id: object,
        layer_id: object,
        representation_id: object,
        *,
        as_of: datetime | None = None,
        bounds: tuple[int, int, int, int] | None = None,
        frame_id: str | None = None,
    ) -> tuple[FrameCellSnapshot, ...]:
        query = urllib.parse.urlencode(
            {
                **({} if frame_id is None else {"frame_id": frame_id}),
                "layer_id": str(layer_id),
                "representation_id": str(representation_id),
                **({} if as_of is None else {"as_of": as_of.isoformat()}),
                **({} if bounds is None else dict(zip(("x1", "y1", "x2", "y2"), bounds, strict=True))),
            }
        )
        payload = self._call("GET", f"/api/v1/projects/{project_id}/frames?{query}")
        return tuple(
            FrameCellSnapshot(
                x=int(item["x"]),
                y=int(item["y"]),
                status=str(item.get("status", "empty")),
                frame_id=str(item.get("frame_id", "")),
                artifact_version_id=str(item.get("artifact_version_id", "")),
                sha256=str(item.get("sha256", "")),
                modified_at=str(item.get("modified_at", "")),
                performer_color=str(item.get("performer_color", "")),
                performer_initials=str(item.get("performer_initials", "")),
                review_status=str(item.get("review_status", "not_checked")),
                quality=item.get("quality"),
            )
            for item in payload.get("items", ())
            if not item.get("missing") and (frame_id is None or str(item.get("frame_id")) == frame_id)
            and (bounds is None or bounds[0] <= int(item["x"]) <= bounds[2]
                 and bounds[1] <= int(item["y"]) <= bounds[3])
        )

    def frame_management_states(
        self,
        project_id: object,
        layer_id: object,
        representation_id: object,
        *,
        as_of: datetime | None = None,
    ) -> tuple[FrameManagementState, ...]:
        return tuple(
            FrameManagementState(
                frame_id=item.frame_id,
                artifact_version_id=item.artifact_version_id,
                modified_at=item.modified_at,
                performer_color=item.performer_color,
                performer_initials=item.performer_initials,
                review_status=item.review_status,
            )
            for item in self.frame_cells(
                project_id, layer_id, representation_id, as_of=as_of
            )
        )
