"""Failure reported by Kraken Server, without an HTTP client attached."""

from __future__ import annotations

from collections.abc import Mapping


class RemoteServerError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        body: str = "",
        problem: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = body
        self.problem = dict(problem or {})
        self.code = str(self.problem.get("code", ""))


_CONFLICT_DETAILS = {
    "Representation is already active": "Эта репрезентация уже активна.",
    "Representation is already inactive": "Эта репрезентация уже неактивна.",
    "Representation revision changed": "Репрезентация изменилась другой операцией. Обновите данные и повторите.",
    "Layer revision changed": "Слой изменился другой операцией. Обновите данные и повторите.",
    "Archived structure is read-only": "Архивная структура доступна только для чтения.",
}


def dialog_error_text(exc: Exception) -> str:
    """Render a remote conflict in operator language; other failures keep their text."""
    if isinstance(exc, RemoteServerError) and exc.status == 409:
        message = str(exc)
        for english, russian in _CONFLICT_DETAILS.items():
            if english in message:
                return russian
    return str(exc)
