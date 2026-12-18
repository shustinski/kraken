from __future__ import annotations

from collections.abc import Iterable

from contour._native.backend import polygon_metrics

from .polygon import Point


def compute_polygon_metrics(points: Iterable[Point]) -> tuple[float, float, tuple[int, int, int, int]]:
    return polygon_metrics([(float(x), float(y)) for x, y in points])
