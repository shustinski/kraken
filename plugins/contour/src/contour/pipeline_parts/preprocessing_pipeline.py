"""pipeline: preprocessing pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from contour._native.backend import apply_pipeline
from contour.i18n import operation_name, tr
from contour.pipeline_parts.operation_descriptor import get_operation_descriptor
from contour.utils import ensure_uint8 as ensure_uint8

from ..application.preview_cancellation import raise_if_preview_cancelled
from ..application.processing import PipelineStepConfig


def _step_failure(index: int, key: str, name: str, error: Exception) -> str:
    return tr("pipeline_step_failed", index=index, step=operation_name(key, default=name, language=None), error=error)


class PreprocessingPipeline:
    def __init__(self, steps: list[PipelineStepConfig] | None = None) -> None:
        self.steps = [step.clone() for step in (steps or [])]

    def apply(
        self,
        image: np.ndarray,
        *,
        timing_callback: OperationTimingCallback | None = None,
    ) -> np.ndarray:
        result, _ = apply_pipeline(image, self.steps, timing_callback, raise_if_preview_cancelled)
        return result

    def apply_with_timing(self, image: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        return apply_pipeline(image, self.steps, None, raise_if_preview_cancelled)

    def to_dict(self) -> dict[str, Any]:
        return {"steps": [step.to_dict() for step in self.steps]}

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> PreprocessingPipeline:
        payload = payload or {}
        steps = [PipelineStepConfig.from_dict(item) for item in payload.get("steps", [])]
        return cls(steps)

    @staticmethod
    def create_step(operation_name: str) -> PipelineStepConfig:
        descriptor = get_operation_descriptor(operation_name)
        return PipelineStepConfig(
            operation=descriptor.type_name,
            name=descriptor.display_name,
            enabled=True,
            parameters=descriptor.default_parameters(),
        )


if TYPE_CHECKING:
    from contour.pipeline_parts.module_state import OperationTimingCallback
