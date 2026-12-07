"""Resolve the SEM settings used by a run without changing the editable snapshot."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from neuralimage.configuration.sem_segmentation import SemSegmentationConfig, build_sem_segmentation_config
from neuralimage.model.NeuralNetwork.registrator import CONTEXT_MODEL_NAMES, AUXILIARY_PREDICTION_MODEL_NAMES

NEW_TRAINING_MODES = frozenset({"train_only", "train_and_recognition"})
TRAINING_MODES = NEW_TRAINING_MODES | {"further_training", "continue_training"}
RECOGNITION_MODES = frozenset({"train_and_recognition", "recognition_only", "further_training"})


def build_effective_sem_config(
    payload: Mapping[str, Any] | None,
    *,
    work_mode: str,
    model_name: str,
    validation_enabled: bool,
) -> SemSegmentationConfig:
    """Use defaults for inactive sections; validate only settings consumed by the run."""
    raw = deepcopy(dict(payload or {}))
    known_mode = work_mode in TRAINING_MODES | RECOGNITION_MODES
    training = work_mode in TRAINING_MODES or not known_mode
    recognition = work_mode in RECOGNITION_MODES or not known_mode
    new_model = work_mode in NEW_TRAINING_MODES or not known_mode
    defaults = SemSegmentationConfig().to_dict()
    if not training:
        for key in (
            "augmentation",
            "targets",
            "heads",
            "losses",
            "hard_mining",
            "confidence_training",
            "validation",
            "experiment",
        ):
            raw[key] = defaults[key]
    if not recognition:
        for key in ("inference_uncertainty", "active_learning"):
            raw[key] = defaults[key]
    # Loaded artifacts own architecture and context. A stale catalog selection
    # must never supply context parameters to recognition or resumed training.
    if not new_model or model_name not in CONTEXT_MODEL_NAMES:
        raw["context"] = defaults["context"]
    for key in ("context", "augmentation", "active_learning", "inference_uncertainty", "confidence_training"):
        section = raw.get(key)
        if isinstance(section, Mapping) and section.get("enabled") is False:
            raw[key] = defaults[key] | {"enabled": False}
    if not validation_enabled:
        raw["validation"] = defaults["validation"] | {"enabled": False}
    config = build_sem_segmentation_config(raw)
    if training and new_model and model_name and config.heads.enabled:
        if model_name not in AUXILIARY_PREDICTION_MODEL_NAMES:
            raise ValueError(
                f"Model {model_name!r} does not support auxiliary predictions: {', '.join(config.heads.enabled)}."
            )
    return config
