"""A layer's bank of normal cells in a file, to use it for another run or layer (``karakal.cell_bank.v1``).

The file is JSON and holds everything the bank window shows, not only what the analysis reads: the
descriptors of every example (as the bank id is made of them), the pictures of the examples, the sizes
of the normal cells, the cells added by hand (they are ordinary examples of the file's bank). The bank
id is stored and checked on reading: a file whose examples were changed by hand, or cut short, is not
taken. NormalBank.save/load (normal_bank.v1) keeps no pictures and is not used for these files.

Connecting a bank to a layer compares the usual cell of the two (width, height, area): a bank of
another cell size judges every piece wrongly, so beyond ``CELL_SIZE_TOLERANCE`` the operator is
warned with the numbers and must confirm.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .normal_bank import ExemplarView, NormalBank

BANK_FILE_SCHEMA = "karakal.cell_bank.v1"
BANK_FILE_SUFFIX = ".json"
# Largest relative difference of the usual cell (width, height, area) between the layer's bank and a
# bank file that is still taken without asking: the same cell is drawn by the networks of two runs
# within a few percent; ten percent is already another cell type or another scale.
CELL_SIZE_TOLERANCE = 0.10

CODE_MISSING = "missing"
CODE_UNREADABLE = "unreadable"
CODE_SCHEMA = "schema"
CODE_DAMAGED = "damaged"
CODE_CHANGED = "changed"


class BankFileError(Exception):
    """A bank file that cannot be used; ``code`` says why (the window shows a text for it)."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class BankFile:
    """A bank read from a file with what the file says about it."""

    bank: NormalBank
    bank_id: str
    layer_name: str = ""
    saved_at: str = ""
    path: str = ""


@dataclass(frozen=True, slots=True)
class SizeDiff:
    """One size of the usual cell in the layer's bank and in the file's: the difference in percent."""

    name: str
    layer_value: float
    file_value: float
    percent: float
    exceeds: bool


def _views_to_payload(views: tuple[ExemplarView, ...]) -> list[dict[str, Any]]:
    return [
        {
            "frame": view.frame,
            "width": int(view.width),
            "height": int(view.height),
            "area": int(view.area),
            "mask_b64": base64.b64encode(bytes(view.mask_bits)).decode("ascii"),
        }
        for view in views
    ]


def _views_from_payload(rows: Any) -> tuple[ExemplarView, ...]:
    views = []
    for row in rows or ():
        views.append(
            ExemplarView(
                frame=str(row.get("frame") or ""),
                width=int(row["width"]),
                height=int(row["height"]),
                area=int(row["area"]),
                mask_bits=base64.b64decode(str(row["mask_b64"])),
            )
        )
    return tuple(views)


def bank_to_file_payload(bank: NormalBank, *, layer_name: str = "") -> dict[str, Any]:
    """The bank as the file keeps it: its own payload, the pictures and the sizes of its cells."""

    sizes = np.asarray(bank.normal_sizes, dtype=np.float32).reshape(-1, 2)
    return {
        "schema": BANK_FILE_SCHEMA,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "layer": str(layer_name or ""),
        "bank_id": bank.bank_id,
        "summary": {
            "cell_width": round(float(bank.cell_width), 4),
            "cell_height": round(float(bank.cell_height), 4),
            "cell_area": round(float(bank.cell_area), 4),
            "examples": int(bank.exemplar_count),
        },
        "bank": bank.to_payload(),
        "exemplar_views": _views_to_payload(bank.exemplar_views),
        "operator_views": _views_to_payload(bank.operator_views),
        "normal_sizes": {
            "shape": list(sizes.shape),
            "float32_b64": base64.b64encode(np.ascontiguousarray(sizes).tobytes()).decode("ascii"),
        },
    }


def bank_from_file_payload(payload: Any) -> NormalBank:
    """The bank of a file's content; ``BankFileError`` for anything that is not a whole bank file."""

    if not isinstance(payload, dict) or payload.get("schema") != BANK_FILE_SCHEMA:
        raise BankFileError(CODE_SCHEMA, str((payload or {}).get("schema") if isinstance(payload, dict) else ""))
    try:
        bank = NormalBank.from_payload(dict(payload["bank"]))
        sizes_raw = payload.get("normal_sizes") or {}
        sizes = np.frombuffer(base64.b64decode(str(sizes_raw.get("float32_b64") or "")), dtype=np.float32)
        sizes = sizes.reshape(tuple(int(value) for value in (sizes_raw.get("shape") or (0, 2))))
        bank = replace(
            bank,
            exemplar_views=_views_from_payload(payload.get("exemplar_views")),
            operator_views=_views_from_payload(payload.get("operator_views")),
            normal_sizes=sizes.astype(np.float32),
            # The cells added by hand in the file's layer are ordinary examples of this bank.
            manual_ids=(),
        )
    except BankFileError:
        raise
    except Exception as error:  # a damaged file shows as a message, whatever is wrong in it
        raise BankFileError(CODE_DAMAGED, str(error)) from error
    if bank.ready and (
        len(bank.exemplar_views) != len(bank.exemplars) or len(bank.operator_views) != len(bank.operator_exemplars)
    ):
        raise BankFileError(CODE_DAMAGED, "pictures do not match the examples")
    if str(payload.get("bank_id") or "") != bank.bank_id:
        raise BankFileError(CODE_DAMAGED, "bank id")
    return bank


def save_bank_file(path: Path | str, bank: NormalBank, *, layer_name: str = "") -> Path:
    """Write the bank to ``path`` (a ``.json``); the folder is made, the file is replaced whole or not at all."""

    target = Path(path)
    if target.suffix.lower() != BANK_FILE_SUFFIX:
        target = target.with_name(target.name + BANK_FILE_SUFFIX)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    text = json.dumps(bank_to_file_payload(bank, layer_name=layer_name), ensure_ascii=False)
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, target)
    return target


def load_bank_file(path: Path | str, expected_id: str = "") -> BankFile:
    """Read a bank file. ``expected_id``: the bank id the project stored for it; a file that now holds
    another bank is ``CODE_CHANGED`` (the operator is told, the layer's own bank is used)."""

    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise BankFileError(CODE_MISSING, str(source)) from error
    except OSError as error:
        raise BankFileError(CODE_UNREADABLE, str(error)) from error
    try:
        payload = json.loads(text)
    except ValueError as error:
        raise BankFileError(CODE_UNREADABLE, str(error)) from error
    bank = bank_from_file_payload(payload)
    if expected_id and bank.bank_id != str(expected_id):
        raise BankFileError(CODE_CHANGED, f"{expected_id} -> {bank.bank_id}")
    return BankFile(
        bank=bank,
        bank_id=bank.bank_id,
        layer_name=str(payload.get("layer") or ""),
        saved_at=str(payload.get("saved_at") or ""),
        path=str(source),
    )


def compare_cells(layer_bank: NormalBank | None, file_bank: NormalBank, tolerance: float = CELL_SIZE_TOLERANCE) -> list[SizeDiff]:
    """Width, height and area of the usual cell: the layer's bank against the file's. Empty when the
    layer has no ready bank (nothing to compare with)."""

    if layer_bank is None or not layer_bank.ready:
        return []
    diffs = []
    for name, ours, theirs in (
        ("cell_width", layer_bank.cell_width, file_bank.cell_width),
        ("cell_height", layer_bank.cell_height, file_bank.cell_height),
        ("cell_area", layer_bank.cell_area, file_bank.cell_area),
    ):
        base = max(abs(float(ours)), 1.0e-9)
        share = abs(float(theirs) - float(ours)) / base
        diffs.append(SizeDiff(name, float(ours), float(theirs), 100.0 * share, share > float(tolerance)))
    return diffs


def exceeds_tolerance(diffs: list[SizeDiff]) -> bool:
    return any(diff.exceeds for diff in diffs)


__all__ = [
    "BANK_FILE_SCHEMA",
    "BANK_FILE_SUFFIX",
    "BankFile",
    "BankFileError",
    "CELL_SIZE_TOLERANCE",
    "CODE_CHANGED",
    "CODE_DAMAGED",
    "CODE_MISSING",
    "CODE_SCHEMA",
    "CODE_UNREADABLE",
    "SizeDiff",
    "bank_from_file_payload",
    "bank_to_file_payload",
    "compare_cells",
    "exceeds_tolerance",
    "load_bank_file",
    "save_bank_file",
]
