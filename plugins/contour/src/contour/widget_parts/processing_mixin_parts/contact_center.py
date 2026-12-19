"""processing_mixin: contact center."""

from __future__ import annotations

from typing import Any

from contour.widget_parts._imports import (
    PolygonData,
)


class ContactCenterMixin:
    def _contact_feedback_text(self: Any, ru: str, en: str) -> str:
        return ru if getattr(self, "_ui_language", "en") == "ru" else en

    @staticmethod
    def _contact_center(polygon: PolygonData) -> tuple[float, float]:
        from contour._native.backend import via_contact_center

        return via_contact_center(polygon.bbox, polygon.points)
