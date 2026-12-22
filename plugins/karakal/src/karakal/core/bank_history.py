"""Undo of the operator's edits of a layer's bank (adding cells as normal, taking examples out).

The history lives for the session only and is not saved in a project (decision of 25.11.2026). An entry
keeps what was before the edit: the layer's hand-added cells and its exclusions (the two things an edit
changes). For an addition that was followed by a quick recalculation it also keeps the results of the
frames that recalculation replaced, so that taking the addition back gives the old results at once,
not a new calculation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

HISTORY_LIMIT = 50

KIND_ADD = "add"
KIND_REMOVE = "remove"


@dataclass(slots=True)
class BankEdit:
    kind: str
    model_id: str
    # What the layer had before the edit (payload lists as the folder row keeps them).
    manual_before: list[dict[str, Any]] = field(default_factory=list)
    excluded_before: list[str] = field(default_factory=list)
    count: int = 0
    # Results the quick recalculation of an addition replaced: {"layers": {...}, "pairs": {...}, "epoch": n}.
    saved_results: dict[str, Any] | None = None


class BankHistory:
    """Last edits of the session, the newest last."""

    def __init__(self, limit: int = HISTORY_LIMIT) -> None:
        self._limit = max(1, int(limit))
        self._edits: list[BankEdit] = []

    def push(self, edit: BankEdit) -> BankEdit:
        self._edits.append(edit)
        del self._edits[: max(0, len(self._edits) - self._limit)]
        return edit

    def pop(self, model_id: str | None = None) -> BankEdit | None:
        """The newest edit (of this layer, when given), taken off the history."""

        edit, _newer = self.pop_with_newer(model_id)
        return edit

    def pop_with_newer(self, model_id: str | None = None) -> tuple[BankEdit | None, tuple[BankEdit, ...]]:
        """The newest edit (of this layer, when given), taken off the history, and every edit newer than it."""

        for index in range(len(self._edits) - 1, -1, -1):
            if model_id is None or self._edits[index].model_id == model_id:
                newer = tuple(self._edits[index + 1 :])
                return self._edits.pop(index), newer
        return None, ()

    def peek(self, model_id: str | None = None) -> BankEdit | None:
        for edit in reversed(self._edits):
            if model_id is None or edit.model_id == model_id:
                return edit
        return None

    def clear(self, model_id: str | None = None) -> None:
        if model_id is None:
            self._edits.clear()
        else:
            self._edits = [edit for edit in self._edits if edit.model_id != model_id]

    def drop_results(self) -> None:
        """A full run made the saved results out of date: the edits stay undoable, the results go."""

        for edit in self._edits:
            edit.saved_results = None

    def __len__(self) -> int:
        return len(self._edits)

    def __bool__(self) -> bool:
        return bool(self._edits)


__all__ = ["BankEdit", "BankHistory", "HISTORY_LIMIT", "KIND_ADD", "KIND_REMOVE"]
