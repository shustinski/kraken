"""Shared, directed seam measurements and reversible manual overrides."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from cartograph.domain.coordinates import LocalTransform, Translation2D
from cartograph.domain.registration import RegistrationMethod, RegistrationStatus
from cartograph.domain.topology import GraphEdge
from cartograph.infrastructure.persistence import edge_from_dict, edge_to_dict


def tile_identity(tile):
    path = tile.path.resolve()
    stat = path.stat()
    return (str(path), stat.st_size, stat.st_mtime_ns, tile.coord.row, tile.coord.col)


def seam_key(first, second):
    return hashlib.sha256(json.dumps((first, second)).encode()).hexdigest()


def manual_edge(edge: GraphEdge, delta: Translation2D) -> GraphEdge:
    result = replace(
        edge.result,
        transform=LocalTransform.translation(delta.dx, delta.dy),
        method=RegistrationMethod.MANUAL,
        status=RegistrationStatus.OK,
        cycle_residual=None,
        message="Ручная правка стыка",
    )
    return replace(edge, measurement=delta, result=result, weight=1.0)


class SeamStore:
    def __init__(self, root: Path):
        self.path = root / "seams.sqlite3"

    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute("CREATE TABLE IF NOT EXISTS measurements (key TEXT PRIMARY KEY, edge TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS edits (key TEXT PRIMARY KEY, dx REAL NOT NULL, dy REAL NOT NULL)")
        except Exception:
            db.close()
            raise
        return db

    def write_edit(self, key: str, value: Translation2D | None):
        with closing(self.connect()) as db, db:
            if value is None:
                db.execute("DELETE FROM edits WHERE key=?", (key,))
            else:
                db.execute("INSERT OR REPLACE INTO edits VALUES (?,?,?)", (key, value.dx, value.dy))

    def edits(self, keys):
        if not self.path.exists():
            return {}
        with closing(self.connect()) as db:
            return {
                pair: Translation2D(*row)
                for pair, key in keys.items()
                if (row := db.execute("SELECT dx,dy FROM edits WHERE key=?", (key,)).fetchone())
            }

    @staticmethod
    def measurement_key(key, parameters, expected):
        return seam_key(key, (parameters.to_fingerprint_dict(), expected.dx, expected.dy))

    @staticmethod
    def read_measurement(db, key):
        row = db.execute("SELECT edge FROM measurements WHERE key=?", (key,)).fetchone()
        return edge_from_dict(json.loads(row[0])) if row else None

    @staticmethod
    def save_measurement(db, key, edge):
        with db:
            db.execute("INSERT OR REPLACE INTO measurements VALUES (?,?)", (key, json.dumps(edge_to_dict(edge))))

    def measure(self, key, parameters, expected, calculate):
        key = self.measurement_key(key, parameters, expected)
        with closing(self.connect()) as db:
            edge = self.read_measurement(db, key)
            if edge is None:
                edge = calculate()
                self.save_measurement(db, key, edge)
            return edge
