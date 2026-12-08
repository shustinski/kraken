"""Register shared seams once and fit each complete sliding 2×2 independently."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from cartograph.application.local_registration import apply_cycle_validation, register_edge
from cartograph.application.nominal import compute_nominal_placement, expected_pair_displacement
from cartograph.application.optimize_block import HuberOptimizerSettings, HuberTranslationOptimizer
from cartograph.application.pipeline import VerticalSliceRequest, load_registration_grid, seam_store_for
from cartograph.domain.coordinates import GridCoordinate, Translation2D
from cartograph.domain.errors import RegistrationError
from cartograph.domain.registration import RegistrationStatus
from cartograph.domain.tiles import Tile
from cartograph.domain.topology import LocalBlockSolution, LocalGraph, four_neighborhood_edges, unit_square_cycles
from cartograph.infrastructure.image_io import OpenCvTileImageLoader, load_grayscale
from cartograph.infrastructure.opencv import PythonRegistrationBackend
from cartograph.infrastructure.persistence import edge_from_dict, edge_to_dict, solution_to_dict
from cartograph.infrastructure.render import render_local_mosaic
from cartograph.infrastructure.seams import SeamStore, manual_edge, seam_key, tile_identity


@dataclass(frozen=True)
class QuartetResult:
    solution: LocalBlockSolution
    names: dict[GridCoordinate, str]
    nominal: dict[GridCoordinate, Translation2D]
    mosaic: Path
    paths: dict[GridCoordinate, Path]
    keys: dict
    store: SeamStore
    raw_graph: LocalGraph
    request: VerticalSliceRequest
    shape: tuple[int, int]
    edits: dict
    closure_headers = ("Четвёрка", "Кадры", "Невязка X, пкс", "Невязка Y, пкс", "Невязка, пкс", "Правки")

    def closure_values(self):
        delta = self.closure()
        center = self.solution.center
        return (
            f"{center.row}, {center.col}",
            ", ".join(self.names[c] for c in sorted(self.names)),
            delta.dx if delta else None,
            delta.dy if delta else None,
            delta.magnitude if delta else None,
            len(self.edits),
        )

    def revised(self, edits):
        return replace(
            self, edits=edits, solution=_solve(_effective(self.raw_graph, edits), self.nominal, self.request)
        )

    def closure(self):
        graph = self.solution.graph
        if not all(edge.result.is_usable for edge in graph.edges):
            return None
        edges = {(e.source, e.target): e.measurement for e in graph.edges}
        a, b, d, e = sorted(graph.nodes)
        return edges[a, b].plus(edges[b, e]).minus(edges[a, d]).minus(edges[d, e])

    headers = (
        "Блок (строка, столбец)",
        "От кадра",
        "К кадру",
        "ΔX, пкс",
        "ΔY, пкс",
        "Поправка X",
        "Поправка Y",
        "Уверенность",
        "Невязка, пкс",
        "Стык",
        "Блок",
        "Итоговый X кадра",
        "Итоговый Y кадра",
    )

    def seam_values(self, index: int) -> tuple:
        solution = self.solution
        edge = solution.graph.edges[index]
        a, b = edge.source, edge.target
        result = edge.result
        dx, dy = edge.measurement.dx, edge.measurement.dy
        numeric = ("",) * 4
        if result.is_usable:
            numeric = tuple(
                round(v, 3)
                for v in (
                    dx,
                    dy,
                    dx - (self.nominal[b].dx - self.nominal[a].dx),
                    dy - (self.nominal[b].dy - self.nominal[a].dy),
                )
            )
        return (
            f"{solution.center.row}, {solution.center.col}",
            self.names[a],
            self.names[b],
            *numeric,
            round(result.confidence, 3),
            "" if result.cycle_residual is None else round(result.cycle_residual, 3),
            result.status.value if edge not in solution.excluded_edges or not result.is_usable else "исключён",
            solution.message if solution.status == RegistrationStatus.FAILED else solution.status.value,
            round(solution.poses[b].dx, 3),
            round(solution.poses[b].dy, 3),
        )


def save_quartet_table(path: Path, blocks: Iterable[QuartetResult]) -> None:
    data = io.StringIO(newline="")
    writer = csv.writer(data, delimiter=";")
    writer.writerow(QuartetResult.headers)
    for block in blocks:
        writer.writerows(block.seam_values(i) for i in range(4))
    _publish(path, data.getvalue().encode("utf-8-sig"))


def save_closure_table(path: Path, blocks: Iterable[QuartetResult]) -> None:
    data = io.StringIO(newline="")
    writer = csv.writer(data, delimiter=";")
    writer.writerow(QuartetResult.closure_headers)
    writer.writerows(block.closure_values() for block in blocks)
    _publish(path, data.getvalue().encode("utf-8-sig"))


def _publish(path: Path, data: bytes | memoryview) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _place_disconnected_parts(solution: LocalBlockSolution, nominal: dict) -> LocalBlockSolution:
    graph = solution.graph
    remaining = set(graph.nodes)
    poses = dict(solution.poses)
    anchors = []
    while remaining:
        anchor = min(remaining)
        component = {anchor}
        for _ in remaining:
            for edge in graph.usable_edges():
                if edge.source in component or edge.target in component:
                    component.update((edge.source, edge.target))
        remaining.difference_update(component)
        if graph.center in component:
            continue
        anchors.append(f"({anchor.row}, {anchor.col})")
        offset_x = nominal[anchor].dx - poses[anchor].dx
        offset_y = nominal[anchor].dy - poses[anchor].dy
        for coord in component:
            poses[coord] = Translation2D(poses[coord].dx + offset_x, poses[coord].dy + offset_y)
    if not anchors:
        return solution
    return replace(
        solution, poses=poses, status=RegistrationStatus.FAILED, message="Привязка по раскладке: " + ", ".join(anchors)
    )


def _solve(graph, nominal, request):
    checked = apply_cycle_validation(graph, request.parameters)
    optimizer = HuberTranslationOptimizer(
        HuberOptimizerSettings(
            delta_px=request.parameters.huber_delta_px, iterations=request.parameters.huber_iterations
        )
    )
    return _place_disconnected_parts(optimizer.optimize(checked), nominal)


def _effective(graph, edits):
    edges = []
    for edge in graph.edges:
        value = edits.get((edge.source, edge.target))
        edges.append(manual_edge(edge, value) if value is not None else edge)
    return replace(graph, edges=tuple(edges))


def _write_block(block, tiles, images):
    pixels = render_local_mosaic(tiles, images, block.solution.poses, blend=block.request.blend).pixels
    ok, encoded = cv2.imencode(".png", np.clip(pixels, 0, 255).astype(np.uint8))
    if not ok:
        raise OSError(f"Не удалось записать {block.mosaic}")
    _publish(block.mosaic, memoryview(encoded))
    payload = solution_to_dict(block.solution)
    payload.update(
        manual={block.keys[p]: [v.dx, v.dy] for p, v in block.edits.items()},
        measurements=[edge_to_dict(e) for e in block.raw_graph.edges],
    )
    _publish(block.mosaic.with_suffix(".json"), json.dumps(payload, ensure_ascii=False).encode())


def refresh_quartet_files(changed, blocks):
    for block in changed:
        images = {c: load_grayscale(p) for c, p in block.paths.items()}
        tiles = {c: Tile(c, str(path), images[c].width, images[c].height, path=path) for c, path in block.paths.items()}
        _write_block(block, tiles, images)
    output = blocks[0].mosaic.parent
    save_quartet_table(output / "shifts.csv", blocks)
    save_closure_table(output / "closures.csv", blocks)


def register_quartets(
    request: VerticalSliceRequest,
    destination: Path,
    *,
    progress: Callable[[str, int, int], None],
    on_block: Callable[[QuartetResult], None],
    on_layout: Callable | None = None,
    grid=None,
) -> Path:
    progress("Чтение раскладки кадров…", 0, 0)
    if grid is None:
        grid = load_registration_grid(request)
    cycles = unit_square_cycles(set(grid.tiles))
    if not cycles:
        raise RegistrationError("В раскладке нет ни одной полной четвёрки 2×2.")
    placement = compute_nominal_placement(grid, request.placement)
    if on_layout is not None:
        coords = cycles[0]
        nominal = {c: expected_pair_displacement(grid.require(coords[0]), grid.require(c), placement) for c in coords}
        on_layout((grid.col_count, grid.row_count), {c: grid.require(c).path for c in coords}, nominal)
    fingerprint = hashlib.sha256()
    settings = (
        2,
        grid.overlap_x,
        grid.overlap_y,
        grid.overlap_x_px,
        grid.overlap_y_px,
        request.parameters.to_fingerprint_dict(),
        asdict(request.placement),
        request.blend.value,
    )
    fingerprint.update(json.dumps(settings, sort_keys=True).encode())
    identities = {}
    for coord, tile in sorted(grid.tiles.items()):
        assert tile.path is not None
        identities[coord] = tile_identity(tile)
        stat = tile.path.stat()
        fingerprint.update(
            json.dumps(
                (
                    coord.row,
                    coord.col,
                    str(tile.path.resolve()),
                    stat.st_size,
                    stat.st_mtime_ns,
                    placement[coord].x,
                    placement[coord].y,
                )
            ).encode()
        )
    output = destination / f"quartets-{fingerprint.hexdigest()[:20]}"
    output.mkdir(parents=True, exist_ok=True)
    registrar = PythonRegistrationBackend(request.parameters)
    store = seam_store_for(request)
    shape = grid.col_count, grid.row_count
    loader = OpenCvTileImageLoader()

    @lru_cache(maxsize=6)
    def image(coord: GridCoordinate):
        return loader.load(grid.require(coord))

    shared = {}
    blocks = []
    for index, coords in enumerate(cycles):
        origin = coords[0]
        label = f"Четвёрка {index + 1} из {len(cycles)} · ({origin.row}, {origin.col})"
        progress(label, index, len(cycles))
        tiles = {c: grid.require(c) for c in coords}
        nominal = {c: expected_pair_displacement(tiles[origin], tiles[c], placement) for c in coords}
        prefix = f"r{origin.row}_c{origin.col}"
        record = output / f"{prefix}.json"
        mosaic = output / f"{prefix}.png"
        payload = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
        keys = {(a, b): seam_key(identities[a], identities[b]) for a, b in four_neighborhood_edges(set(coords))}
        edits = store.edits(keys)
        if "measurements" in payload:
            edges = [edge_from_dict(item) for item in payload["measurements"]]
        else:
            legacy = {}
            for item in payload.get("edges", []):
                edge = edge_from_dict(item)
                if edge.result.message != "excluded after high cycle residual":
                    legacy[edge.source, edge.target] = replace(edge, result=replace(edge.result, cycle_residual=None))
            edges = []
            for i, pair in enumerate(four_neighborhood_edges(set(coords)), 1):
                a, b = pair
                if pair not in shared:
                    progress(f"{label} · стык {i}/4", index, len(cycles))
                    expected = expected_pair_displacement(tiles[a], tiles[b], placement)

                    def calculate(a=a, b=b, expected=expected, legacy=legacy):
                        if (a, b) in legacy:
                            return legacy[a, b]
                        return register_edge(registrar, a, b, image(a), image(b), expected, request.parameters)

                    shared[pair] = store.measure(keys[pair], request.parameters, expected, calculate)
                edges.append(shared[pair])
        graph = LocalGraph(origin, coords, tuple(edges))
        paths = {c: tiles[c].path for c in coords}
        names = {c: path.name for c, path in paths.items()}
        block = QuartetResult(
            _solve(_effective(graph, edits), nominal, request),
            names,
            nominal,
            mosaic,
            paths,
            keys,
            store,
            graph,
            request,
            shape,
            edits,
        )
        applied = {keys[pair]: [val.dx, val.dy] for pair, val in edits.items()}
        if payload.get("manual") != applied or not mosaic.is_file():
            progress(f"{label} · сохранение мозаики", index, len(cycles))
            _write_block(block, tiles, {c: image(c) for c in coords})
        blocks.append(block)
        on_block(block)
    save_quartet_table(output / "shifts.csv", blocks)
    save_closure_table(output / "closures.csv", blocks)
    return output
