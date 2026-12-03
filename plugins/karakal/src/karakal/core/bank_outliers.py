"""Odd examples of a bank and the quality of the bank as a whole. Shown to the operator, never acted on.

An example is an outlier when it lies far from the others in shape (its distance to the other examples,
in units of normal variation, ``normal_bank.exemplar_unusualness``) or when its width or height is far
from the usual cell (the median of the cells the bank was made of). The mark only shows: nothing is
taken out of the bank, and the bank id does not change because of it.

The quality report turns the same numbers into plain warnings: too few examples, sizes that spread
widely, many outliers, a bank that is not ready.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .normal_bank import ORIGIN_OPERATOR, ORIGIN_RUN, NormalBank, exemplar_unusualness

# Shape: an example whose distance to the other examples is above this is an outlier. The unit of
# distance is the 95% quantile of the normal examples' own distances, so 1.0 is the edge of normal and
# 1.5 is half as far again beyond it: ordinary variation never gets there, a wrong piece in the
# bank does.
OUTLIER_UNUSUALNESS = 1.5
# Size: an example whose width or height differs from the usual cell by more than this share is an
# outlier. A normal cell varies by a few percent; a quarter is a different cell (cut, doubled, grown).
OUTLIER_SIZE_DEVIATION = 0.25

# Quality warnings. Fewer examples than this cannot show how the network usually draws a cell (a run
# bank takes up to 500, the hard minimum to build one is 12).
QUALITY_MIN_EXAMPLES = 30
# Relative spread (1.4826 * MAD / median) of the sizes of a side that is meant to be fixed: normal cells
# spread by 2-5%, above this one cell size can hardly be called usual. A side drawn at several lengths
# by design is not judged.
QUALITY_MAX_SIZE_SPREAD = 0.10
# More than this share of the examples are outliers: the bank holds many odd pieces. A run bank is made
# by a k-center selection that keeps rare shapes on purpose, so a few of them are expected.
QUALITY_MAX_OUTLIER_SHARE = 0.15

REASON_SHAPE = "shape"
REASON_SIZE = "size"

WARN_NOT_READY = "not_ready"
WARN_FEW_EXAMPLES = "few_examples"
WARN_WIDE_SPREAD = "wide_spread"
WARN_MANY_OUTLIERS = "many_outliers"


@dataclass(frozen=True, slots=True)
class BankOutliers:
    """Marks of the examples of one bank, in the order of ``bank.exemplars`` and
    ``bank.operator_exemplars`` (the hand-added cells are the tail of the second)."""

    unusual: dict[str, np.ndarray] = field(default_factory=dict)
    size_deviation: dict[str, np.ndarray] = field(default_factory=dict)
    flagged: dict[str, np.ndarray] = field(default_factory=dict)

    def is_outlier(self, origin: str, index: int) -> bool:
        marks = self.flagged.get(origin)
        return bool(marks is not None and 0 <= index < len(marks) and marks[index])

    def reasons(self, origin: str, index: int) -> tuple[str, ...]:
        found: list[str] = []
        unusual = self.unusual.get(origin)
        if unusual is not None and 0 <= index < len(unusual) and unusual[index] > OUTLIER_UNUSUALNESS:
            found.append(REASON_SHAPE)
        size = self.size_deviation.get(origin)
        if size is not None and 0 <= index < len(size) and size[index] > OUTLIER_SIZE_DEVIATION:
            found.append(REASON_SIZE)
        return tuple(found)

    @property
    def total(self) -> int:
        return int(sum(len(marks) for marks in self.flagged.values()))

    @property
    def count(self) -> int:
        return int(sum(int(np.count_nonzero(marks)) for marks in self.flagged.values()))

    @property
    def share(self) -> float:
        return float(self.count) / float(self.total) if self.total else 0.0


def _size_deviation(bank: NormalBank, views) -> np.ndarray:
    """How far each example's width and height are from the usual cell, as a share of it (the larger of
    the two). A side that varies by design is not measured: every length there is usual."""

    out = np.zeros(len(views))
    for index, view in enumerate(views):
        deviation = 0.0
        if not bank.width_variable and bank.cell_width > 0.0:
            deviation = max(deviation, abs(float(view.width) / float(bank.cell_width) - 1.0))
        if not bank.height_variable and bank.cell_height > 0.0:
            deviation = max(deviation, abs(float(view.height) / float(bank.cell_height) - 1.0))
        out[index] = deviation
    return out


def find_outliers(bank: NormalBank, unusual: dict[str, np.ndarray] | None = None) -> BankOutliers:
    """Marks of every example of the bank; ``unusual`` is ``exemplar_unusualness(bank)`` when the caller
    already has it. An empty result for a bank that is not ready."""

    if not bank.ready:
        return BankOutliers()
    values = unusual if unusual is not None else exemplar_unusualness(bank)
    result_unusual: dict[str, np.ndarray] = {}
    result_size: dict[str, np.ndarray] = {}
    result_flag: dict[str, np.ndarray] = {}
    for origin, views, count in (
        (ORIGIN_RUN, bank.exemplar_views, len(bank.exemplars)),
        (ORIGIN_OPERATOR, bank.operator_views, len(bank.operator_exemplars)),
    ):
        shape = np.asarray(values.get(origin, np.zeros(count)), dtype=np.float64)
        if len(shape) != count:
            shape = np.zeros(count)
        size = _size_deviation(bank, views) if len(views) == count else np.zeros(count)
        result_unusual[origin] = shape
        result_size[origin] = size
        result_flag[origin] = (shape > OUTLIER_UNUSUALNESS) | (size > OUTLIER_SIZE_DEVIATION)
    return BankOutliers(unusual=result_unusual, size_deviation=result_size, flagged=result_flag)


@dataclass(frozen=True, slots=True)
class QualityReport:
    """Numbers and warnings the quality panel shows. ``warnings`` are (code, parameters) pairs."""

    ready: bool
    total: int = 0
    run_count: int = 0
    drawn_count: int = 0
    manual_count: int = 0
    width_spread: float = 0.0
    height_spread: float = 0.0
    outlier_count: int = 0
    outlier_share: float = 0.0
    warnings: tuple[tuple[str, dict], ...] = ()

    def has(self, code: str) -> bool:
        return any(name == code for name, _params in self.warnings)


def _relative_spread(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    median = float(np.median(values))
    return float(1.4826 * np.median(np.abs(values - median)) / max(1.0, median))


def quality_report(bank: NormalBank | None, outliers: BankOutliers | None = None) -> QualityReport:
    """The quality of a bank: example counts (own / drawn / by hand), spread of the sizes of its
    examples, share of outliers, and the warnings that follow from them."""

    if bank is None or not bank.ready:
        return QualityReport(ready=False, warnings=((WARN_NOT_READY, {"reason": getattr(bank, "reason", "")}),))
    marks = outliers if outliers is not None else find_outliers(bank)
    manual = len(bank.manual_ids)
    drawn = max(0, len(bank.operator_exemplars) - manual)
    total = int(bank.exemplar_count)
    views = (*bank.exemplar_views, *bank.operator_views)
    widths = np.asarray([view.width for view in views], dtype=np.float64)
    heights = np.asarray([view.height for view in views], dtype=np.float64)
    width_spread = 0.0 if bank.width_variable else _relative_spread(widths)
    height_spread = 0.0 if bank.height_variable else _relative_spread(heights)
    warnings: list[tuple[str, dict]] = []
    if total < QUALITY_MIN_EXAMPLES:
        warnings.append((WARN_FEW_EXAMPLES, {"count": total, "minimum": QUALITY_MIN_EXAMPLES}))
    if max(width_spread, height_spread) > QUALITY_MAX_SIZE_SPREAD:
        warnings.append(
            (
                WARN_WIDE_SPREAD,
                {"width": width_spread, "height": height_spread, "limit": QUALITY_MAX_SIZE_SPREAD},
            )
        )
    if marks.share > QUALITY_MAX_OUTLIER_SHARE:
        warnings.append(
            (WARN_MANY_OUTLIERS, {"count": marks.count, "share": marks.share, "limit": QUALITY_MAX_OUTLIER_SHARE})
        )
    return QualityReport(
        ready=True,
        total=total,
        run_count=int(len(bank.exemplars)),
        drawn_count=int(drawn),
        manual_count=int(manual),
        width_spread=width_spread,
        height_spread=height_spread,
        outlier_count=marks.count,
        outlier_share=marks.share,
        warnings=tuple(warnings),
    )


__all__ = [
    "BankOutliers",
    "OUTLIER_SIZE_DEVIATION",
    "OUTLIER_UNUSUALNESS",
    "QUALITY_MAX_OUTLIER_SHARE",
    "QUALITY_MAX_SIZE_SPREAD",
    "QUALITY_MIN_EXAMPLES",
    "QualityReport",
    "WARN_FEW_EXAMPLES",
    "WARN_MANY_OUTLIERS",
    "WARN_NOT_READY",
    "WARN_WIDE_SPREAD",
    "find_outliers",
    "quality_report",
]
