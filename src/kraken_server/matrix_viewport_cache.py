"""Share immutable metadata for recently requested windows of a PostgreSQL snapshot."""

from collections import OrderedDict
from threading import Lock
from typing import Any


class MatrixViewportCache:
    def __init__(self, max_cells: int = 32768):
        self._windows: OrderedDict[tuple[object, ...], tuple[int, dict[str, Any]]] = OrderedDict()
        self._max_cells = max_cells
        self._size = 0
        self._lock = Lock()

    def read(self, project_id, options, snapshot, load):
        width = options["x2"] - options["x1"] + 1
        height = options["y2"] - options["y1"] + 1
        size = width * height
        if width <= 0 or height <= 0 or size > 256 or options["lod"] != 0:
            return load(project_id, **options)
        selection = tuple(options.get("representation_ids", ()))
        options = {**options, "representation_ids": selection}
        stamp = snapshot()
        key = (
            stamp,
            project_id,
            options["layer_id"],
            selection,
            options.get("include_missing", True),
            options["x1"],
            options["y1"],
            width,
            height,
        )
        with self._lock:
            entry = self._windows.get(key)
            if entry is not None:
                self._windows.move_to_end(key)
                return entry[1]
        payload = load(project_id, **options)
        if snapshot() == stamp:
            with self._lock:
                if key not in self._windows:
                    self._windows[key] = size, payload
                    self._size += size
                    while self._size > self._max_cells:
                        self._size -= self._windows.popitem(last=False)[1][0]
        return payload
