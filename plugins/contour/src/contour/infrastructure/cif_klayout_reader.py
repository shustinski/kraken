"""CIF syntax reader ported from KLayout ``dbCIFReader.cc``.

Like KLayout, this layer reads every ``P`` command as one polygon hull. Conversion
from a standard self-touching cutline hull to Contour's editable outer/hole model is
performed by the serializer after parsing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from contour._native import backend

from .cif_primitives import CifBox, CifComment, CifPolygon, CifPrimitive

_CifTextStream = backend.CifTextStream


class CifParseError(ValueError):
    """Raised when a CIF file cannot be parsed."""


@dataclass(slots=True)
class CifKLayoutLoadResult:
    primitives: tuple[CifPrimitive, ...]
    warnings: tuple[str, ...]


def klayout_cif_reader_enabled() -> bool:
    return str(os.environ.get("CONTOUR_CIF_USE_KLAYOUT", "1")).strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def load_cif_primitives_klayout(path: str | Path, *, text: str | None = None) -> CifKLayoutLoadResult:
    if text is None:
        text = _read_cif_text(path)
    from contour.application.preview_cancellation import raise_if_preview_cancelled

    primitives: list[CifPrimitive] = []

    def unpack(commands):
        for kind, value in commands:
            if kind == "comment":
                primitives.append(CifComment(value))
            elif kind == "polygon":
                primitives.append(CifPolygon(tuple(value)))
            else:
                primitives.append(CifBox(*value))

    try:
        _, warnings = backend.cif_parse(text, raise_if_preview_cancelled, unpack)
    except ValueError as exc:
        raise CifParseError(str(exc)) from exc
    return CifKLayoutLoadResult(tuple(primitives), tuple(warnings))


def _read_cif_text(path: str | Path) -> str:
    cif_path = Path(path)
    payload = cif_path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "cp1251", "cp866"):
        try:
            return payload.decode(encoding)
        except UnicodeDecodeError:
            continue
    return payload.decode("cp1251", errors="replace")


def rotated_box_points(
    width: int,
    height: int,
    center_x: int,
    center_y: int,
    rotation_x: int,
    rotation_y: int,
) -> list[tuple[int, int]]:
    return backend.cif_rotated_box(width, height, center_x, center_y, rotation_x, rotation_y)
