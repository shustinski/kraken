"""Parser for BDT stitch-layout files (text frame placement used by the aligner).

A BDT file is CRLF text in a single-byte codepage (latin-1).  The first line is
a header, then exactly three lines per frame record::

     SizeFX=  2000 SizeFY=  2000 LMa=   66 NameBDF=AtMEGA_M1
     Type=  4(bmp256) NameFile=X:\\AtMEGA\\jpg\\AtMEGA_M1\\AtMEGA_M1_0000.jpg
     X=      0 Y=      0 *Scale=   1.000 Calculate=  4 Capt Level=   1.000
     J,I=    1    1

Coordinates follow the BDT convention ``J,I``: the first number is J (the row,
``y``) and the second is I (the column, ``x``); both are one-based.  Parsing is
fail-closed: a misaligned or malformed record produces an error entry and the
document is then invalid; nothing is silently dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["BdtDocument", "BdtError", "BdtRecord", "parse_bdt"]


_HEADER = re.compile(
    r"SizeFX=\s*(?P<fx>\d+)\s+SizeFY=\s*(?P<fy>\d+)\s+LMa=\s*(?P<lma>\d+)\s+NameBDF=(?P<name>.*)$"
)
_TYPE_LINE = re.compile(r"Type=\s*\d+\([^)]*\)\s+NameFile=(?P<path>\S.*)$")
_POSITION_LINE = re.compile(
    r"X=\s*(?P<x>-?\d+)\s+Y=\s*(?P<y>-?\d+)\s+\*Scale=\s*[\d.]+\s+Calculate=\s*\d+\s+Capt\s+Level=\s*[\d.]+$"
)
_CELL_LINE = re.compile(r"J,I=\s*(?P<j>-?\d+)\s+(?P<i>-?\d+)$")


@dataclass(frozen=True, slots=True)
class BdtRecord:
    """One frame placement: source file stem at grid coordinate (x=I, y=J)."""

    stem: str
    key: str
    x: int
    y: int
    px_x: int
    px_y: int

    def __post_init__(self) -> None:
        if not self.stem.strip() or not self.key:
            raise ValueError("bdt record requires a file stem")
        if isinstance(self.x, bool) or not isinstance(self.x, int) or self.x < 1:
            raise ValueError("bdt record I coordinate must start at 1")
        if isinstance(self.y, bool) or not isinstance(self.y, int) or self.y < 1:
            raise ValueError("bdt record J coordinate must start at 1")


@dataclass(frozen=True, slots=True)
class BdtError:
    line: int
    message: str


@dataclass(frozen=True, slots=True)
class BdtDocument:
    size_fx: int
    size_fy: int
    lma: int
    name_bdf: str
    records: tuple[BdtRecord, ...]
    errors: tuple[BdtError, ...]

    @property
    def valid(self) -> bool:
        return not self.errors

    def mapping(self) -> dict[str, tuple[int, int]]:
        """Casefolded file stem -> (x=I, y=J); rejects duplicate stems."""
        mapping: dict[str, tuple[int, int]] = {}
        for record in self.records:
            if record.key in mapping:
                raise ValueError(f"duplicate BDT file stem {record.stem!r}")
            mapping[record.key] = (record.x, record.y)
        return mapping


def parse_bdt(data: bytes | str) -> BdtDocument:
    """Parse a BDT layout without raising for content problems; collect errors."""
    errors: list[BdtError] = []
    text = data.decode("latin-1") if isinstance(data, bytes) else data
    text = text.lstrip("\ufeff")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    size_fx = size_fy = lma = 0
    name_bdf = ""
    records: list[BdtRecord] = []
    if not lines:
        return BdtDocument(0, 0, 0, "", (), (BdtError(1, "Файл BDT пуст"),))
    header = _HEADER.match(lines[0].strip())
    if header is None:
        errors.append(BdtError(1, f"Не удалось разобрать заголовок BDT: {lines[0].strip()!r}"))
    else:
        size_fx, size_fy, lma = int(header["fx"]), int(header["fy"]), int(header["lma"])
        name_bdf = header["name"].strip()
    body = lines[1:]
    if len(body) % 3:
        errors.append(
            BdtError(2 + len(body), f"Записи BDT выровнены по три строки, осталось {len(body) % 3} лишняя строка")
        )
    seen_stems: dict[str, int] = {}
    seen_coordinates: dict[tuple[int, int], int] = {}
    for offset in range(0, len(body) - len(body) % 3, 3):
        start = 2 + offset  # 1-based physical line of the record's first line
        type_line = _TYPE_LINE.match(body[offset].strip())
        position_line = _POSITION_LINE.match(body[offset + 1].strip())
        cell_line = _CELL_LINE.match(body[offset + 2].strip())
        if type_line is None:
            errors.append(BdtError(start, f"Ожидалась строка Type=… NameFile=…: {body[offset].strip()!r}"))
            continue
        if position_line is None:
            errors.append(BdtError(start + 1, f"Ожидалась строка X=… Y=…: {body[offset + 1].strip()!r}"))
            continue
        if cell_line is None:
            errors.append(BdtError(start + 2, f"Ожидалась строка J,I=…: {body[offset + 2].strip()!r}"))
            continue
        path = type_line.group("path").strip()
        basename = path.replace("\\", "/").rsplit("/", 1)[-1]
        stem = basename.rsplit(".", 1)[0] if "." in basename else basename
        key = stem.casefold()
        j, x = int(cell_line.group("j")), int(cell_line.group("i"))
        if x < 1 or j < 1:
            errors.append(BdtError(start + 2, f"Кадр {stem!r} задан некорректной координатой J,I=({j}, {x})"))
            continue
        if key in seen_stems:
            errors.append(
                BdtError(start, f"Файл {stem!r} встречается в BDT дважды (строки {seen_stems[key]} и {start})")
            )
            continue
        if (x, j) in seen_coordinates:
            errors.append(
                BdtError(
                    start + 2,
                    f"Координата ({x}, {j}) занята кадром из BDT дважды (строки {seen_coordinates[(x, j)]} и {start + 2})",
                )
            )
            continue
        seen_stems[key] = start
        seen_coordinates[(x, j)] = start + 2
        records.append(
            BdtRecord(
                stem=stem,
                key=key,
                x=x,
                y=j,
                px_x=int(position_line.group("x")),
                px_y=int(position_line.group("y")),
            )
        )
    return BdtDocument(size_fx, size_fy, lma, name_bdf, tuple(records), tuple(errors))
