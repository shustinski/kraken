"""Quick recalculation of a layer after cells were added to its bank as normal.

Adding a cell to the bank can only change the verdict on pieces that were reported (a piece the
bank accepted before is accepted now, whatever was added), and through them the pairs of layers the
layer is in. So the frames of the layer that had findings are analysed again with the new bank, the
pairs are analysed again on the frames whose results changed and on the frames where the pair had
findings, and everything else keeps its results. ``apply_outcome`` merges the new results in and
returns what they replaced (the history keeps it, so taking the addition back needs no calculation).

Shapes follow the result stores of the window: a layer is ``{layer_key: {frame: result}}`` inside
``grid_inspection_payloads_by_model[model]``, a pair is ``{frame: result}`` inside
``grid_inspection_payloads_by_pair[pair key]``.

Why this is not always the same as a full recalculation (the screen says so, and a full
recalculation stays available): the sparse cells of a layer are marked from all its frames and are
carried over from the old results, and the sparse marks of the pairs' neighbour frames are not
looked at again.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from .domain import FrameRecord
from .grid_anomaly import GridCellReferenceProfile, GridDamageAnalysisConfig
from .pair_conflict import PAIR_CONFLICT_LAYER, parse_pair_key
from .performance import PerformanceConfig
from .sparse_cells import copy_sparse_marks
from .workers import MultiModelGridInspectionWorker, WorkerBase

_LOGGER = logging.getLogger(__name__)

LAYER_ORDER = ("binary", "confidence")


def _has_findings(result: Any) -> bool:
    """A frame result with a cell that is not normal: what the error list shows."""

    if result is None:
        return False
    return any(
        str(getattr(cell, "status", "") or "") != "normal" for cell in getattr(result, "per_cell_results", ()) or ()
    )


def frames_with_findings(frames: dict[str, Any]) -> set[str]:
    """Frames of ``{frame: result}`` with a cell the check flagged."""

    return {str(frame) for frame, result in frames.items() if _has_findings(result)}


def one_layer(layers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """``{frame: result}`` of the layer the analysis is read from (binary first, as every layer of a
    bank-checked run holds the same verdicts)."""

    for name in LAYER_ORDER:
        if layers.get(name):
            return layers[name]
    return next((value for value in layers.values() if value), {})


@dataclass(slots=True)
class RecomputeOutcome:
    """New results of the quick recalculation: ``layers`` is ``{layer_key: {frame: result}}`` of the
    layer, ``pairs`` is ``{pair key: {frame: result}}``."""

    model_id: str
    layers: dict[str, dict[str, Any]] = field(default_factory=dict)
    pairs: dict[str, dict[str, Any]] = field(default_factory=dict)
    layer_frames: int = 0
    pair_frames: int = 0
    seconds: float = 0.0


@dataclass(slots=True)
class SavedResults:
    """What ``apply_outcome`` replaced; ``None`` for a frame that had no result."""

    model_id: str
    layers: dict[str, dict[str, Any]] = field(default_factory=dict)
    pairs: dict[str, dict[str, Any]] = field(default_factory=dict)


def apply_outcome(
    by_model: dict[str, dict[str, dict[str, Any]]],
    by_pair: dict[str, dict[str, Any]],
    outcome: RecomputeOutcome,
) -> SavedResults:
    """Put the outcome into the result stores of the state; returns what it replaced."""

    saved = SavedResults(model_id=outcome.model_id)
    store = by_model.setdefault(outcome.model_id, {})
    for layer, frames in outcome.layers.items():
        layer_store = store.setdefault(layer, {})
        saved_layer = saved.layers.setdefault(layer, {})
        for frame, result in frames.items():
            saved_layer[frame] = layer_store.get(frame)
            layer_store[frame] = result
    for key, frames in outcome.pairs.items():
        pair_store = by_pair.setdefault(key, {})
        saved_pair = saved.pairs.setdefault(key, {})
        for frame, result in frames.items():
            saved_pair[frame] = pair_store.get(frame)
            if result is None:
                pair_store.pop(frame, None)
            else:
                pair_store[frame] = result
    return saved


def restore_saved(
    by_model: dict[str, dict[str, dict[str, Any]]],
    by_pair: dict[str, dict[str, Any]],
    saved: SavedResults,
    *,
    skip_pairs: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Put back what ``apply_outcome`` replaced (except pairs in ``skip_pairs``)."""

    store = by_model.setdefault(saved.model_id, {})
    for layer, frames in saved.layers.items():
        layer_store = store.setdefault(layer, {})
        for frame, result in frames.items():
            if result is None:
                layer_store.pop(frame, None)
            else:
                layer_store[frame] = result
    for key, frames in saved.pairs.items():
        if key in skip_pairs:
            continue
        pair_store = by_pair.setdefault(key, {})
        for frame, result in frames.items():
            if result is None:
                pair_store.pop(frame, None)
            else:
                pair_store[frame] = result


class _NoSettleWorker(MultiModelGridInspectionWorker):
    """The job worker without the sparse step: the sparse marks come from the old results."""

    def _settle_sparse(self, model_id, payloads, config) -> None:
        return


class BankRecomputeWorker(WorkerBase):
    """Recalculate the frames with findings of one layer and the pairs it is in, with its new bank.

    ``old_layers`` / ``old_pairs`` are the results the state holds now; ``other_results`` the
    finished results of the other layers of the pairs (``{model: {frame: result}}``); ``profiles``
    the reference profiles of every layer in play, the layer's own with its new bank. ``finished``
    gives a ``RecomputeOutcome``; the stores of the window are not touched here.
    """

    def __init__(
        self,
        records: tuple[FrameRecord, ...] | list[FrameRecord],
        model_id: str,
        config: GridDamageAnalysisConfig,
        *,
        profiles: dict[str, GridCellReferenceProfile | None],
        old_layers: dict[str, dict[str, Any]],
        old_pairs: dict[str, dict[str, Any]],
        other_results: dict[str, dict[str, Any]] | None = None,
        requested_layers: tuple[str, ...] | None = None,
        performance_config: PerformanceConfig | None = None,
        frames_per_row: dict[str, int] | int = 0,
        use_cache: bool = True,
    ) -> None:
        super().__init__(performance_config=performance_config, analysis_type="validation_grid")
        self._use_cache = bool(use_cache)
        self._records = {str(record.key): record for record in records}
        self._model_id = str(model_id)
        self._config = config
        self._profiles = dict(profiles)
        self._old_layers = old_layers
        self._old_pairs = old_pairs
        self._other_results = dict(other_results or {})
        self._requested_layers = requested_layers
        self._frames_per_row = frames_per_row
        self._inner: MultiModelGridInspectionWorker | None = None

    def request_cancel(self) -> None:
        super().request_cancel()
        inner = self._inner
        if inner is not None:
            inner.request_cancel()

    def _run_inner(self, records, model_ids, pairs, layer_results) -> dict | None:
        """One synchronous job of the ordinary worker; its results, None when it was cancelled."""

        inner = _NoSettleWorker(
            records,
            model_ids,
            self._config,
            reference_profiles=self._profiles,
            use_cache=self._use_cache,
            performance_config=self._performance_config,
            requested_layers=self._requested_layers,
            conflict_pairs=pairs,
            frames_per_row=self._frames_per_row,
            layer_results=layer_results,
        )
        self._inner = inner
        out: dict[str, Any] = {}
        failures: list[str] = []
        inner.finished.connect(lambda payload: out.update(payload))
        inner.failed.connect(failures.append)
        inner.progress.connect(lambda current, total, key: self.progress.emit(current, total, key))
        try:
            if self._is_cancelled():
                inner.request_cancel()
            inner.run()
        finally:
            self._inner = None
        if failures:
            raise RuntimeError(failures[0])
        if self._is_cancelled():
            return None
        return out

    def run(self) -> None:
        started = perf_counter()
        try:
            outcome = self.compute()
        except Exception as error:
            _LOGGER.exception("Quick recalculation after adding to the bank failed")
            self.failed.emit(str(error))
            return
        if outcome is None:
            self.cancelled.emit()
            return
        outcome.seconds = perf_counter() - started
        self.finished.emit(outcome)

    def compute(self) -> RecomputeOutcome | None:
        outcome = RecomputeOutcome(model_id=self._model_id)
        old_frames = one_layer(self._old_layers)
        flagged = [self._records[key] for key in sorted(frames_with_findings(old_frames)) if key in self._records]
        outcome.layer_frames = len(flagged)
        if flagged:
            payload = self._run_inner(flagged, (self._model_id,), (), None)
            if payload is None:
                return None
            for frame, layers in (payload.get(self._model_id) or {}).items():
                for layer, result in layers.items():
                    if result is None:
                        continue
                    old = (self._old_layers.get(layer) or {}).get(frame)
                    # The sparse marks of the run stay where they were.
                    outcome.layers.setdefault(str(layer), {})[str(frame)] = (
                        copy_sparse_marks(result, old) if old is not None else result
                    )
        # Frames whose results changed: the pairs read them.
        new_frames = dict(old_frames)
        new_frames.update(one_layer(outcome.layers))
        changed = {frame for frame, result in one_layer(outcome.layers).items() if result != old_frames.get(frame)}
        pairs = []
        pair_frames: set[str] = set(changed)
        for key in sorted(self._old_pairs):
            parsed = parse_pair_key(key)
            if parsed is None or self._model_id not in parsed:
                continue
            pairs.append((key, parsed[0], parsed[1]))
            pair_frames |= frames_with_findings(self._old_pairs[key])
        pair_records = [self._records[key] for key in sorted(pair_frames) if key in self._records]
        outcome.pair_frames = len(pair_records)
        if pairs and pair_records:
            layer_results = {model: dict(frames) for model, frames in self._other_results.items()}
            layer_results[self._model_id] = new_frames
            payload = self._run_inner(pair_records, (), tuple(pairs), layer_results)
            if payload is None:
                return None
            checked_frames = [str(record.key) for record in pair_records]
            for key, _model_a, _model_b in pairs:
                frames = payload.get(key) or {}
                old_for_key = self._old_pairs.get(key) or {}
                found: dict[str, Any] = {}
                for frame in checked_frames:
                    layers = frames.get(frame)
                    result = layers.get(PAIR_CONFLICT_LAYER) if isinstance(layers, dict) else None
                    if result is not None:
                        found[frame] = result
                    elif frame in old_for_key:
                        found[frame] = None
                if found:
                    outcome.pairs[str(key)] = found
        return outcome


__all__ = [
    "BankRecomputeWorker",
    "RecomputeOutcome",
    "SavedResults",
    "apply_outcome",
    "frames_with_findings",
    "one_layer",
    "restore_saved",
]
