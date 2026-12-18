"""bright_tophat_dog: composite final."""

from __future__ import annotations

from contour._native import backend as _native


def _composite_final_0_100(
    *,
    center_mean: float,
    local_contrast: float,
    local_peak: float,
    area: float,
    min_area: float,
    max_area: float,
    circularity: float,
    min_circularity: float,
    radial_asymmetry: float,
    edge_likeness: float,
    line_likeness: float,
    max_asym: float,
    max_edge: float,
    max_line: float,
    metal_fraction: float,
    metal_mode: str,
    distance_to_edge: float,
    annular_contrast: float = 0.0,
    isolation_score: float = 1.0,
) -> float:
    return _native.bright_composite(
        center_mean,
        local_contrast,
        local_peak,
        area,
        min_area,
        max_area,
        circularity,
        min_circularity,
        radial_asymmetry,
        edge_likeness,
        line_likeness,
        max_asym,
        max_edge,
        max_line,
        metal_fraction,
        metal_mode,
        distance_to_edge,
        annular_contrast,
        isolation_score,
    )
