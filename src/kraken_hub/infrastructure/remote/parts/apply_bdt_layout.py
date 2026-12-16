"""remote_client: apply a BDT stitch-layout to a representation's frames."""
from __future__ import annotations
from typing import Any


class ApplyBdtLayoutMixin:
    def apply_stitching_layout(
        self,
        *,
        principal,
        project_id,
        layer_id,
        representation_id,
        stitching_version_id,
        dry_run: bool = False,
        idempotency_key: str,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        del principal
        payload = self._call(
            "POST",
            f"/api/v1/projects/{project_id}/layers/{layer_id}/representations/{representation_id}"
            "/apply-stitching-layout",
            payload={"stitching_version_id": str(stitching_version_id), "dry_run": bool(dry_run)},
            idempotency_key=idempotency_key,
            if_match=(
                expected_revision
                if expected_revision is not None
                else self._stream_revision(project_id, f"layer-pipeline:{layer_id}")
            ),
            timeout=600,
        )
        return dict(payload)
