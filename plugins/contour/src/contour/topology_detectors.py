"""Local vector evidence for reviewable wiring hypotheses, in layout coordinates."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import CancelledError
from dataclasses import dataclass
from statistics import median

from shapely import STRtree, shortest_line, union_all
from shapely.affinity import translate
from shapely.geometry import LineString, MultiPoint, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry

type XY = tuple[float, float]
type Metal = Polygon | MultiPolygon


@dataclass(frozen=True, slots=True)
class TopologyFinding:
    kind: str
    layer: str
    xy: XY
    polygon_ids: tuple[int, ...]
    score: float
    evidence: dict[str, float]
    patch: Polygon
    old_xy: XY | None = None


def _check_cancelled(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise CancelledError


def _parts(shape: BaseGeometry) -> Iterator[Polygon]:
    if isinstance(shape, Polygon) and not shape.is_empty:
        yield shape
    elif hasattr(shape, "geoms"):
        for part in shape.geoms:
            yield from _parts(part)


class _Layer:
    def __init__(self, shapes: Mapping[int, Metal]):
        self.ids = tuple(shapes)
        self.shapes = tuple(shapes.values())
        self.tree = STRtree(self.shapes)

    def nearby(self, footprint: BaseGeometry, distance: float = 0.0) -> Iterator[tuple[int, Metal]]:
        for index in self.tree.query(footprint, predicate="dwithin", distance=distance):
            yield self.ids[index], self.shapes[index]

    def local_metal(self, footprint: BaseGeometry, distance: float = 0.0) -> BaseGeometry:
        return union_all([shape for _, shape in self.nearby(footprint, distance)])


@dataclass(frozen=True, slots=True)
class _Edge:
    polygon_id: int
    start: XY
    end: XY
    ux: float
    uy: float
    nx: float
    ny: float
    length: float
    is_end: bool

    def point(self, along: float, outward: float) -> XY:
        return (
            self.start[0] + self.ux * along + self.nx * outward,
            self.start[1] + self.uy * along + self.ny * outward,
        )

    def project(self, point: XY) -> XY:
        dx, dy = point[0] - self.start[0], point[1] - self.start[1]
        return dx * self.ux + dy * self.uy, dx * self.nx + dy * self.ny


def _edges(key: int, polygon: Polygon) -> Iterator[_Edge]:
    # Remove collinear vertices inserted by vectorization before measuring a trace end.
    simple = polygon.simplify(1e-7)
    for ring_index, ring in enumerate((simple.exterior, *simple.interiors)):
        vertices = list(ring.coords)[:-1]
        side = 1 if ring.is_ccw == (ring_index == 0) else -1
        for i, start in enumerate(vertices):
            end = vertices[(i + 1) % len(vertices)]
            dx, dy = end[0] - start[0], end[1] - start[1]
            length = math.hypot(dx, dy)
            if length == 0:
                continue
            ux, uy = dx / length, dy / length
            nx, ny = side * uy, -side * ux
            previous, following = vertices[i - 1], vertices[(i + 2) % len(vertices)]
            depth = min(
                (start[0] - previous[0]) * nx + (start[1] - previous[1]) * ny,
                (end[0] - following[0]) * nx + (end[1] - following[1]) * ny,
            )
            yield _Edge(key, start, end, ux, uy, nx, ny, length, depth >= 1.15 * length)


def _gap(layer: str, tip: _Edge, facing: _Edge, max_gap: float) -> TopologyFinding | None:
    if tip.polygon_id == facing.polygon_id or tip.nx * facing.nx + tip.ny * facing.ny > -0.96:
        return None
    (x1, y1), (x2, y2) = sorted((tip.project(facing.start), tip.project(facing.end)))
    left, right = max(0.0, x1), min(tip.length, x2)
    overlap = (right - left) / tip.length
    if overlap < 0.75 or x2 == x1:
        return None
    slope = (y2 - y1) / (x2 - x1)
    near, far = y1 + slope * (left - x1), y1 + slope * (right - x1)
    if min(near, far) <= 0 or max(near, far) > max_gap:
        return None
    if facing.is_end and (right - left) / facing.length >= 0.75:
        kind = "collinear_gap"
    elif x1 <= -0.2 * tip.length and x2 >= 1.2 * tip.length:
        kind = "t_gap"
    else:
        return None
    # A tiny overlap at each edge keeps the virtual union connected after projection.
    epsilon = min(near, far, tip.length) * 1e-7
    patch = Polygon(
        [
            tip.point(left, -epsilon),
            tip.point(right, -epsilon),
            tip.point(right, far + epsilon),
            tip.point(left, near + epsilon),
        ]
    )
    gap = (near + far) / 2
    score = 0.66 + 0.19 * overlap + 0.12 * (1 - gap / max_gap)
    return TopologyFinding(
        kind,
        layer,
        patch.centroid.coords[0],
        tuple(sorted((tip.polygon_id, facing.polygon_id))),
        score,
        {"gap": gap, "end_width": tip.length, "overlap_fraction": overlap},
        patch,
    )


def _bridges(layer: str, key: int, shape: Polygon, width: float) -> Iterator[TopologyFinding]:
    # A neck is significant only when removing it separates two substantial cores.
    cores = [part for part in _parts(shape.buffer(-width / 2, join_style="mitre")) if part.area >= width**2]
    if len(cores) < 2:
        return
    restored = [core.buffer(width / 2, join_style="mitre").intersection(shape) for core in cores]
    tree = STRtree(restored)
    for neck in _parts(shape.difference(union_all(restored))):
        if len(tree.query(neck, predicate="dwithin", distance=1e-7 * width)) < 2:
            continue
        rectangle = list(neck.minimum_rotated_rectangle.exterior.coords)
        thickness = min(math.dist(rectangle[0], rectangle[1]), math.dist(rectangle[1], rectangle[2]))
        if 0 < thickness <= width * (1 + 1e-7):
            yield TopologyFinding(
                "narrow_bridge",
                layer,
                neck.representative_point().coords[0],
                (key,),
                0.83 + 0.13 * (1 - thickness / width),
                {"neck_width": thickness},
                neck,
            )


def _separate_bridge(layer, key, part, width, neighbours):
    # A thin bar can be a third CIF primitive laid across two existing rails.
    # Restrict booleans to its immediate surroundings on these conductors.
    if len(neighbours) < 2 or not part.buffer(-width / 2, join_style="mitre").is_empty:
        return
    clip = part.envelope.buffer(4 * width, join_style="mitre")
    material = union_all([part, *(shape.intersection(clip) for _, shape in neighbours)])
    for local in _parts(material):
        for finding in _bridges(layer, key, local, width):
            if part.covers(finding.patch) and not any(
                shape.intersection(finding.patch).area > 1e-8 * finding.patch.area for _, shape in neighbours
            ):
                yield finding


def _wire_findings(
    layer: str,
    metal: _Layer,
    max_gap: float,
    width: float,
    cancelled: Callable[[], bool],
    terminal_edges: list[_Edge] | None = None,
) -> Iterator[TopologyFinding]:
    edges: list[_Edge] = []
    for key, shape in zip(metal.ids, metal.shapes, strict=True):
        _check_cancelled(cancelled)
        neighbours = [(other_key, other) for other_key, other in metal.nearby(shape) if other_key != key]
        for part in _parts(shape):
            edges.extend(_edges(key, part))
            yield from _bridges(layer, key, part, width)
            yield from _separate_bridge(layer, key, part, width, neighbours)
        for other_key, other in neighbours:
            if other_key <= key or not shape.touches(other):
                continue
            contact = shape.intersection(other)
            points = (
                (contact,) if isinstance(contact, Point) else contact.geoms if isinstance(contact, MultiPoint) else ()
            )
            for point in points:
                yield TopologyFinding(
                    "point_touch",
                    layer,
                    point.coords[0],
                    (key, other_key),
                    0.95,
                    {"contact_area": 0.0},
                    point.buffer(width / 4),
                )

    edge_tree = STRtree([LineString([edge.start, edge.end]) for edge in edges])
    found = set()
    for tip in edges:
        if not tip.is_end:
            continue
        if terminal_edges is not None:
            terminal_edges.append(tip)
        _check_cancelled(cancelled)
        window = Polygon([tip.start, tip.end, tip.point(tip.length, max_gap), tip.point(0, max_gap)])
        for index in edge_tree.query(window):
            facing = edges[index]
            finding = _gap(layer, tip, facing, max_gap)
            if finding is None:
                continue
            site = (finding.polygon_ids, round(finding.xy[0], 5), round(finding.xy[1], 5))
            if site in found:
                continue
            if any(
                key not in finding.polygon_ids and shape.intersects(finding.patch)
                for key, shape in metal.nearby(finding.patch)
            ):
                continue
            found.add(site)
            yield finding


def _via_rows(centres: dict[int, XY], axis: int, tolerance: float) -> Iterator[list[int]]:
    row: list[int] = []
    anchor = 0.0
    for key in sorted(centres, key=lambda k: centres[k][1 - axis]):
        transverse = centres[key][1 - axis]
        if row and transverse - anchor > tolerance:
            yield sorted(row, key=lambda k: centres[k][axis])
            row = []
        if not row:
            anchor = transverse
        row.append(key)
    if row:
        yield sorted(row, key=lambda k: centres[k][axis])


def _surplus_sites(row: list[int], projected: dict[int, XY], axis: int) -> Iterator[tuple[int, float]]:
    for i in range(2, len(row) - 2):
        a, b, _, d, e = (projected[key][axis] for key in row[i - 2 : i + 3])
        pitch = d - b
        if pitch > 0 and max(abs((b - a) - pitch), abs((e - d) - pitch)) < 0.075 * pitch:
            yield row[i], pitch


def _array_sites(
    row: list[int], centres: dict[int, XY], projected: dict[int, XY], axis: int
) -> Iterator[tuple[XY, float, int, int]]:
    # Bracketed sites only. Two regular adjacent pitches give stronger evidence than one.
    positions = [projected[key][axis] for key in row]
    for i, left in enumerate(row):
        for j in (i + 1, i + 2):
            if j >= len(row):
                continue
            pitch = (positions[j] - positions[i]) / 2
            if pitch <= 0:
                continue
            neighbors = []
            if i:
                neighbors.append(positions[i] - positions[i - 1])
            if j + 1 < len(row):
                neighbors.append(positions[j + 1] - positions[j])
            support = sum(abs(step - pitch) <= 0.075 * pitch for step in neighbors)
            if support:
                right = row[j]
                xy = ((centres[left][0] + centres[right][0]) / 2, (centres[left][1] + centres[right][1]) / 2)
                yield xy, pitch, support, left


def _coverage(patch: Polygon, layers: list[_Layer]) -> float:
    return min((layer.local_metal(patch).intersection(patch).area / patch.area for layer in layers), default=1.0)


def _array_coordinates(centres: dict[int, XY], tree: STRtree) -> dict[int, XY]:
    # Infer a common pair of row/column axes from actual nearest-contact displacements.
    pairs = tree.query_nearest(tree.geometries, exclusive=True, all_matches=False)
    points = list(centres.values())
    angles = []
    for i, j in pairs.T:
        x, y = points[i]
        dx, dy = points[j][0] - x, points[j][1] - y
        angles.append(math.degrees(math.atan2(dy, dx)) % 90)
    if not angles:
        return centres
    direction, count = Counter(round(angle) % 90 for angle in angles).most_common(1)[0]
    if count < 2 or direction == 0:
        return centres
    radians = math.radians(median(a for a in angles if round(a) % 90 == direction))
    co, si = math.cos(radians), math.sin(radians)
    return {key: (co * x + si * y, -si * x + co * y) for key, (x, y) in centres.items()}


def _via_findings(
    layer_name: str,
    vias: Mapping[int, Polygon],
    layers: list[_Layer],
    known_stack: bool,
    max_gap: float,
    cancelled: Callable[[], bool],
) -> Iterator[TopologyFinding]:
    if not vias:
        return
    centres = {key: shape.centroid.coords[0] for key, shape in vias.items()}
    diameter = median(math.sqrt(v.area) for v in vias.values())
    keys = list(centres)
    center_tree = STRtree([Point(centres[key]) for key in keys])
    projected = _array_coordinates(centres, center_tree)
    explained: set[int] = set()
    accepted: set[tuple[int, int]] = set()
    for axis in (0, 1):
        for row in _via_rows(projected, axis, diameter * 0.35):
            _check_cancelled(cancelled)
            surplus = dict(_surplus_sites(row, projected, axis))
            for key, pitch in surplus.items():
                if key not in explained:
                    yield TopologyFinding(
                        "extra_via",
                        layer_name,
                        centres[key],
                        (key,),
                        0.79,
                        {"pitch": pitch, "supporting_intervals": 2.0},
                        vias[key],
                    )
                    explained.add(key)
            row = [k for k in row if k not in surplus]
            for xy, pitch, support, reference in _array_sites(row, centres, projected, axis):
                bucket = (round(2 * xy[0] / diameter), round(2 * xy[1] / diameter))
                if pitch <= diameter or bucket in accepted:
                    continue
                nearest = keys[center_tree.nearest(Point(xy))]
                distance = math.dist(centres[nearest], xy)
                if distance < max(diameter * 0.22, pitch * 0.07):
                    continue
                present = distance <= min(pitch * 0.46, diameter * 1.4)
                if present and nearest in explained:
                    continue
                source = nearest if present else reference
                patch = translate(vias[source], xoff=xy[0] - centres[source][0], yoff=xy[1] - centres[source][1])
                coverage = _coverage(patch, layers)
                if coverage < 1 - 1e-7:
                    continue
                if present:
                    explained.add(nearest)
                accepted.add(bucket)
                evidence = {
                    "pitch": pitch,
                    "supporting_intervals": float(support),
                    "known_adjacent_layers": float(len(layers)),
                }
                if layers:
                    evidence["pad_coverage"] = coverage
                yield TopologyFinding(
                    "shifted_via" if present else "missing_via",
                    layer_name,
                    xy,
                    (nearest,) if present else (),
                    0.67 + 0.07 * support + 0.035 * len(layers),
                    evidence,
                    patch,
                    centres[nearest] if present else None,
                )

    if not known_stack:
        return
    for key, shape in vias.items():
        _check_cancelled(cancelled)
        if key in explained:
            continue
        coverage = _coverage(shape, layers)
        if coverage >= 1 - 1e-7:
            continue
        evidence = {"pad_coverage": coverage, "known_adjacent_layers": float(len(layers))}
        if coverage == 0:
            yield TopologyFinding("extra_via", layer_name, centres[key], (key,), 0.91, evidence, shape)
            continue
        region = layers[0].local_metal(shape, max_gap).intersection(layers[1].local_metal(shape, max_gap))
        # A feasible centre must place each corner on the common pad. This also handles a pad
        # exactly as wide as the via, for which a polygonal erosion would return an empty result.
        feasible = region
        for x, y in list(shape.minimum_rotated_rectangle.exterior.coords)[:-1]:
            feasible = feasible.intersection(translate(region, xoff=centres[key][0] - x, yoff=centres[key][1] - y))
        if not feasible.is_empty:
            candidate = shortest_line(shape.centroid, feasible).coords[-1]
            patch = translate(shape, xoff=candidate[0] - centres[key][0], yoff=candidate[1] - centres[key][1])
            if math.dist(centres[key], candidate) <= max_gap and region.covers(patch):
                yield TopologyFinding("shifted_via", layer_name, candidate, (key,), 0.85, evidence, patch, centres[key])
                continue
        yield TopologyFinding("extra_via", layer_name, centres[key], (key,), 0.70, evidence, shape)


def detect_topology(
    metal_layers: Mapping[str, Mapping[int, Metal]],
    vias: Mapping[int, Polygon],
    *,
    via_layers: tuple[str, str] | None = None,
    via_layer: str = "via",
    max_gap: float = 4.0,
    bridge_width: float = 3.0,
    cancelled: Callable[[], bool] = lambda: False,
) -> list[TopologyFinding]:
    """Scan valid polygons in one coordinate system. Omitted layers have unknown coverage.

    A supplied empty layer means observed empty metal. When either adjacent layer is unknown,
    arrays can still supply local evidence but the detector cannot establish an unsupported via.
    Cancellation raises CancelledError rather than publishing an incomplete ranking.
    """
    if not all(math.isfinite(value) and value > 0 for value in (max_gap, bridge_width)):
        raise ValueError("max_gap and bridge_width must be finite and positive")
    _check_cancelled(cancelled)
    indices = {name: _Layer(shapes) for name, shapes in metal_layers.items()}
    ends: dict[str, list[_Edge]] = {name: [] for name in via_layers or () if name in indices and len(vias) >= 3}
    findings = [
        item
        for name, metal in indices.items()
        for item in _wire_findings(name, metal, max_gap, bridge_width, cancelled, ends.get(name))
    ]
    adjacent = [indices[name] for name in via_layers or () if name in indices]
    findings.extend(_via_findings(via_layer, vias, adjacent, len(adjacent) == 2, max_gap, cancelled))
    if len(ends) == 2:
        from .topology_terminals import terminal_predictions

        occupied = STRtree([f.patch for f in findings if f.kind in {"missing_via", "shifted_via"}])
        contacts = _Layer(vias)
        proposed = []
        for i, name in enumerate(ends):
            for patch, donors, total, width in terminal_predictions(
                ends[name],
                adjacent[i],
                adjacent[1 - i],
                contacts,
                lambda p: _coverage(p, adjacent),
                lambda: _check_cancelled(cancelled),
            ):
                if not len(occupied.query(patch, predicate="intersects")):
                    proposed.append(
                        TopologyFinding(
                            "missing_via",
                            via_layer,
                            patch.centroid.coords[0],
                            (),
                            0.88,
                            {
                                "matching_terminals": float(donors),
                                "comparable_terminals": float(total),
                                "end_width": width,
                                "pad_coverage": 1.0,
                                "known_adjacent_layers": 2.0,
                            },
                            patch,
                        )
                    )
        candidates = STRtree([f.patch for f in proposed])
        seen = set()
        for i, finding in enumerate(proposed):
            if i not in seen:
                findings.append(finding)
                seen.update(candidates.query(finding.patch, predicate="intersects"))
    return sorted(findings, key=lambda f: (-f.score, f.layer, f.xy, f.kind, f.polygon_ids))
