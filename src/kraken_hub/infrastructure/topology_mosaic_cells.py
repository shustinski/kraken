"""Use one observed cell as the reference for a bounded scan of a registered layer."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import CancelledError
from dataclasses import replace
from functools import lru_cache
from math import isfinite

from shapely import box

from contour.topology_detectors import TopologyFinding
from contour.topology_evidence import CellInstance, TopologyEvidence, find_cell_instances
from kraken_hub.infrastructure.topology_mosaic import Cancel, MosaicSite, MosaicTopology, _check
from kraken_manager.infrastructure.stitching import StitchCancelled


def scan_cells(
    source: MosaicTopology,
    bounds: tuple[float, float, float, float],
    function: str,
    cancelled: Cancel,
) -> Iterator[tuple[int, list[CellInstance], list[MosaicSite]]]:
    """Yield a batch per block; a cell belongs to the block containing its centre."""
    _check(cancelled)
    if len(bounds) != 4 or not all(isfinite(x) for x in bounds) or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError("Нужен непустой прямоугольник образца")
    if not function.strip():
        raise ValueError("Введите функцию элемента")
    render = source.header["render"]
    halo = source._stride * render["block_size"]
    if max(bounds[2] - bounds[0], bounds[3] - bounds[1]) > halo:
        raise ValueError(f"Предельный размер стороны образца — {halo} пикселей")
    extent = box(*(edge - 0.5 for edge in render["bounds"]))
    exemplar = CellInstance(function, "reference", box(*bounds), "r0")
    if not extent.covers(exemplar.bounds):
        raise ValueError("Образец выходит за покрытие мозаики")
    home = source._owner(exemplar.bounds.centroid.coords[0])
    ref_blocks, ref_window = source._window(home[0], home[1], cancelled)
    if any(b.has_unknown(exemplar.bounds) for b in ref_blocks):
        raise ValueError("Неполное покрытие образца")
    reference = {
        layer: {i: p for i, p in objects.items() if p.intersects(exemplar.bounds)}
        for layer, objects in ref_window.items()
    }
    if not any(
        shape.area and exemplar.bounds.covers(shape) for shapes in reference.values() for shape in shapes.values()
    ):
        raise ValueError("Обведите образец с хотя бы одним целым полигоном")
    reference.setdefault("conductor", {})
    reference.setdefault("via", {})
    del ref_blocks, ref_window
    stride = source._stride

    @lru_cache(maxsize=2)
    def trace_index(group_column, group_row):
        return source.tile_index(group_column, group_row, cancelled)

    number = 0
    for y0 in range(0, source.rows, stride):
        for x0 in range(0, source.columns, stride):
            blocks, layers = source._window(x0, y0, cancelled)
            for layer in reference:
                layers.setdefault(layer, {})
            window = box(
                min(b.x for b in blocks) - 0.5,
                min(b.y for b in blocks) - 0.5,
                max(b.x + b.width for b in blocks) - 0.5,
                max(b.y + b.height for b in blocks) - 0.5,
            )

            def covered(rect, blocks=blocks, window=window):
                return window.covers(rect) and not any(b.has_unknown(rect) for b in blocks)

            try:
                placements = find_cell_instances(
                    layers, exemplar, exemplar_layers=reference, covered=covered, limit=None, cancelled=cancelled
                )
                cells = defaultdict(list)
                sites = defaultdict(list)
                owned = []
                owners = {}
                if x0 <= home[0] < x0 + stride and y0 <= home[1] < y0 + stride:
                    cells[home].append(exemplar)
                for candidate in placements:
                    col, row = source._owner(candidate.bounds.centroid.coords[0])
                    if x0 <= col < x0 + stride and y0 <= row < y0 + stride:
                        cell = replace(candidate, instance=f"U{col}-{row}-{len(cells[col, row]) + 1}")
                        cells[col, row].append(cell)
                        owned.append(cell)
                        owners[cell.instance] = (col, row)
                if owned:
                    evidence = TopologyEvidence(layers, cells=[exemplar, *owned])
                    for patch in evidence.reference_differences(exemplar_layers=reference, cancelled=cancelled):
                        col, row = source._owner(patch.xy)
                        index = trace_index(col // stride * stride, row // stride * stride)
                        ids = tuple(
                            sorted(
                                obj.key[2]
                                for obj in index.query(patch.layer, patch.patch)
                                if obj.geometry.intersects(patch.patch)
                            )
                        )
                        score = patch.context_iou
                        assert score is not None  # peer_differences supplies its measured masked score
                        finding = TopologyFinding(
                            patch.kind,
                            patch.layer,
                            patch.xy,
                            ids,
                            score,
                            {"context_iou": score, "support": 1.0},
                            patch.patch,
                        )
                        conflicts = {
                            frame
                            for b in blocks
                            for layer, geom, frames in b.conflicts
                            if layer == patch.layer and geom.intersects(patch.patch)
                            for frame in frames
                        }
                        # The batch follows cell ownership; navigation uses the site's own block.
                        if patch.instance is None:
                            raise ValueError("Сравнение с образцом потеряло привязку к экземпляру")
                        sites[owners[patch.instance]].append(MosaicSite(col, row, finding, tuple(sorted(conflicts))))
            except CancelledError as exc:
                raise StitchCancelled("Поиск элементов остановлен") from exc
            for row in range(y0, min(y0 + stride, source.rows)):
                for col in range(x0, min(x0 + stride, source.columns)):
                    _check(cancelled)
                    number += 1
                    yield number, cells[col, row], sites[col, row]
