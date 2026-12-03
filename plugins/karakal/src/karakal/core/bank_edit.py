"""What the operator may do with the examples of a layer's bank: take examples out, call a finding normal.

The bank is built from the masks (or read from a bank file) and never changed by the operator's
edits: the edits are kept beside it, with the layer, and applied on top every time the bank is made
(``apply_exclusions``, then the cells added by hand, ``normal_bank.apply_manual_cells``). So the
disk cache of banks (it keeps the bank as the masks give it) can never give back an old bank: what
the operator took out or added is not in its key, it is put on top of what the cache returns.

Taking examples out removes only the examples. The usual cell size, its spreads, the size ranges and
the unit of distance stay as the bank was built (decision of 25.11.2026): the bank id changes
because its array of examples does, and nothing else about how a piece is judged moves.

A finding the operator calls «not an error» is put in the bank only when the bank can be the reason of
it. Pieces the classifier calls a split cell or a merge are never taken as one normal cell (their mask
is two cells or one lump), the others (debris, a conductor zone, an unknown big piece) only after a
warning: the operator may be right and the classifier wrong.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, replace
from typing import Iterable, Sequence

import numpy as np

from .normal_bank import (
    ORIGIN_OPERATOR,
    ORIGIN_RUN,
    STATUS_INSUFFICIENT,
    ExemplarView,
    NormalBank,
)

_LOGGER = logging.getLogger(__name__)

# What is left of a bank when every example was taken out: it judges nothing, so it is not ready.
REASON_ALL_REMOVED = "all_examples_removed"

# Verdicts of «this finding is not an error».
NORM_OK = "ok"
NORM_WARN = "warn"
NORM_BLOCK = "block"

# Why a finding is not simply added (the codes the texts of the warning are made for).
CODE_SPLIT = "split"
CODE_MERGE = "merge"
CODE_DEBRIS = "debris"
CODE_ZONE = "conductor_zone"
CODE_UNKNOWN = "unknown"
CODE_SPARSE = "sparse"
CODE_HOLE = "hole"
CODE_NOTCH = "deep_notch"
CODE_PAIR = "pair"
CODE_EDGE = "edge"
CODE_NO_PIECE = "no_piece"
CODE_DUPLICATE = "duplicate"

BLOCKING_CODES = frozenset({CODE_SPLIT, CODE_MERGE, CODE_PAIR, CODE_NO_PIECE})


def exemplar_key(view: ExemplarView) -> str:
    """Stable name of an example: its frame, size and pixels. The index of an example moves when a bank
    is built again, its pixels do not, so an exclusion kept in a project still finds it. Examples with the
    very same pixels (one frame, one size) have one name, so they are taken out together."""

    digest = hashlib.sha1()
    digest.update(f"{view.frame}|{int(view.width)}x{int(view.height)}|".encode("utf-8"))
    digest.update(bytes(view.mask_bits))
    return digest.hexdigest()[:16]


def signature_of_keys(keys: Iterable[str], bank: NormalBank | None = None) -> str:
    """Short fingerprint of a set of exclusions, for the layer's signature (changed set, changed bank).
    When ``bank`` is given, only keys actually present in the bank are included."""

    ordered = sorted({str(key) for key in keys if str(key)})
    if bank is not None:
        if not bank.ready:
            return ""
        present = present_keys(bank)
        ordered = [key for key in ordered if key in present]
    if not ordered:
        return ""
    return hashlib.sha1("|".join(ordered).encode("utf-8")).hexdigest()[:12]


def _keep_mask(views: Sequence[ExemplarView], count: int, keys: frozenset[str]) -> np.ndarray | None:
    """Which of ``count`` examples stay; None when the pictures do not line up with the examples
    (a bank read without them: nothing can be told apart, so nothing is taken out)."""

    if len(views) != count:
        return None
    return np.asarray([exemplar_key(view) not in keys for view in views], dtype=bool)


def apply_exclusions(bank: NormalBank, keys: Iterable[str]) -> NormalBank:
    """The bank without the examples of these keys (run examples and drawn ones alike)."""

    wanted = frozenset(str(key) for key in keys if str(key))
    if not wanted or not bank.ready:
        return bank
    run_keep = _keep_mask(bank.exemplar_views, len(bank.exemplars), wanted)
    drawn_keep = _keep_mask(bank.operator_views, len(bank.operator_exemplars), wanted)
    matched: set[str] = set()
    if run_keep is None:
        _LOGGER.warning(
            "Bank exclusions not applied to run examples: views (%d) do not match exemplars (%d), bank_id=%s",
            len(bank.exemplar_views),
            len(bank.exemplars),
            bank.bank_id,
        )
        run_keep = np.ones(len(bank.exemplars), dtype=bool)
    else:
        matched.update(exemplar_key(view) for view, keep in zip(bank.exemplar_views, run_keep) if not keep)
    if drawn_keep is None:
        _LOGGER.warning(
            "Bank exclusions not applied to operator examples: views (%d) do not match exemplars (%d), bank_id=%s",
            len(bank.operator_views),
            len(bank.operator_exemplars),
            bank.bank_id,
        )
        drawn_keep = np.ones(len(bank.operator_exemplars), dtype=bool)
    else:
        matched.update(exemplar_key(view) for view, keep in zip(bank.operator_views, drawn_keep) if not keep)
    unmatched = wanted - matched
    if unmatched:
        _LOGGER.warning(
            "Bank exclusions skipped %d key(s) not found in bank_id=%s: %s",
            len(unmatched),
            bank.bank_id,
            ", ".join(sorted(unmatched)[:5]),
        )
    if run_keep.all() and drawn_keep.all():
        return bank
    edited = replace(
        bank,
        exemplars=bank.exemplars[run_keep],
        exemplar_views=tuple(view for view, keep in zip(bank.exemplar_views, run_keep) if keep),
        operator_exemplars=bank.operator_exemplars[drawn_keep],
        operator_views=tuple(view for view, keep in zip(bank.operator_views, drawn_keep) if keep),
    )
    if edited.exemplar_count == 0:
        return replace(edited, status=STATUS_INSUFFICIENT, reason=REASON_ALL_REMOVED)
    return edited


def present_keys(bank: NormalBank) -> set[str]:
    """Keys of every example the bank shows (the ones an exclusion can name)."""

    return {exemplar_key(view) for view in (*bank.exemplar_views, *bank.operator_views)}


def examples_left(bank: NormalBank, keys: Iterable[str]) -> int:
    """How many examples a bank would keep after these exclusions (for the confirmation)."""

    wanted = {str(key) for key in keys if str(key)}
    views = (*bank.exemplar_views, *bank.operator_views)
    if len(views) != bank.exemplar_count:
        return bank.exemplar_count
    return sum(1 for view in views if exemplar_key(view) not in wanted)


@dataclass(frozen=True, slots=True)
class NormVerdict:
    """What to do with one finding the operator calls normal: add it, ask first, or refuse."""

    action: str
    code: str = ""
    size_normal: bool = False


def classify_for_norm(reasons: Iterable[str], flags: Iterable[str] = ()) -> NormVerdict:
    """Verdict for a finding of a layer, from its reasons (``broken_geometry`` ...) and the detailed
    ``reason:<code>`` flags the analysis keeps in the cell's feature snapshot (without the prefix).

    Split cells and merges are refused; debris, conductor zones (dashed conductor lines too), unknown
    pieces, holes, deep notches and lone cells ask the operator; a cell of wrong shape or size is added, and its size too when the size was
    what the analysis objected to.
    """

    present = {str(reason) for reason in reasons or ()}
    detail = {str(flag).removeprefix("reason:") for flag in flags or ()}
    if "class_conflict" in present or "network_only" in present:
        return NormVerdict(NORM_BLOCK, CODE_PAIR)
    if "merged_contour" in present:
        return NormVerdict(NORM_BLOCK, CODE_MERGE)
    if "broken_geometry" in present and "split_fragments" in detail:
        return NormVerdict(NORM_BLOCK, CODE_SPLIT)
    if "small_artifact" in present:
        return NormVerdict(NORM_WARN, CODE_DEBRIS)
    if "conductor_zone" in present:
        return NormVerdict(NORM_WARN, CODE_ZONE)
    if "broken_geometry" in present and "large_irregular" in detail:
        return NormVerdict(NORM_WARN, CODE_UNKNOWN)
    if "broken_geometry" in present:
        size = bool({"size_width", "size_height"} & detail)
        if {"hole", "deep_notch"} & detail and not ({"shape"} & detail) and not size:
            # A hole or a notch is looked for in the piece itself: no example of the bank changes it.
            return NormVerdict(NORM_WARN, CODE_HOLE if "hole" in detail else CODE_NOTCH)
        return NormVerdict(NORM_OK, "", size)
    if "sparse_cell" in present:
        return NormVerdict(NORM_WARN, CODE_SPARSE)
    return NormVerdict(NORM_OK)


@dataclass(frozen=True, slots=True)
class NormItem:
    """One selected finding: where it is and what the analysis said about it."""

    record_key: str
    record_name: str
    bbox: tuple[int, int, int, int]
    verdict: NormVerdict


@dataclass(frozen=True, slots=True)
class NormPlan:
    """Selected findings sorted by what is to be done with them."""

    addable: tuple[NormItem, ...] = ()
    ask: tuple[NormItem, ...] = ()
    blocked: tuple[NormItem, ...] = ()

    @property
    def total(self) -> int:
        return len(self.addable) + len(self.ask) + len(self.blocked)


def plan_additions(items: Sequence[NormItem]) -> NormPlan:
    """Split and merge pieces (and pair marks) are always skipped; the rest are added at once or after
    one common question, as the operator decides."""

    addable: list[NormItem] = []
    ask: list[NormItem] = []
    blocked: list[NormItem] = []
    for item in items:
        if item.verdict.action == NORM_BLOCK:
            blocked.append(item)
        elif item.verdict.action == NORM_WARN:
            ask.append(item)
        else:
            addable.append(item)
    return NormPlan(tuple(addable), tuple(ask), tuple(blocked))


__all__ = [
    "BLOCKING_CODES",
    "NORM_BLOCK",
    "NORM_OK",
    "NORM_WARN",
    "NormItem",
    "NormPlan",
    "NormVerdict",
    "ORIGIN_OPERATOR",
    "ORIGIN_RUN",
    "REASON_ALL_REMOVED",
    "apply_exclusions",
    "classify_for_norm",
    "examples_left",
    "exemplar_key",
    "plan_additions",
    "present_keys",
    "signature_of_keys",
]
