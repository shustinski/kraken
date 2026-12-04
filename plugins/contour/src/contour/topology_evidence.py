"""Compare a disputed site with registered observations and repeated cell geometry.

All vectors are in the editor's coordinate system. A registered layer present
with zero shapes is observed empty. An omitted layer supplies no observation.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass
from math import dist, isfinite
from statistics import median
from typing import Literal

import numpy as np
from shapely import Geometry, LineString, Point, Polygon, STRtree, box, intersects_xy, union_all
from shapely.affinity import affine_transform, translate

type Layers = Mapping[str, Mapping[int, Polygon]]
type XY = tuple[float, float]
type PatternGroup = tuple[Polygon, dict[str, Geometry], list[tuple[str, tuple[float, float, float, float]]]]


@dataclass(frozen=True)
class GeometryObservation:
    name: str
    layers: Layers
    coverage: Polygon


@dataclass(frozen=True)
class CellInstance:
    template: str
    instance: str
    bounds: Polygon
    orientation: str | None = None


@dataclass(frozen=True)
class FunctionPin:
    instance: str
    name: str
    role: Literal["input", "output", "inout", "power", "ground", "unknown"]
    layer: str
    xy: XY


@dataclass(frozen=True)
class MaskObservation:
    name: str
    layer: str
    foreground: np.ndarray
    origin: XY = (0, 0)
    valid: np.ndarray | None = None

    def __post_init__(self):
        if self.foreground.ndim != 2 or self.foreground.dtype != np.bool_:
            raise ValueError("foreground must be a two-dimensional boolean mask")
        if self.valid is not None and (self.valid.shape != self.foreground.shape or self.valid.dtype != np.bool_):
            raise ValueError("validity must be a boolean mask on the foreground grid")

    def occupancy(self, patch: Polygon) -> float | None:
        x, y = self.origin
        h, w = self.foreground.shape
        if not box(x, y, x + w, y + h).covers(patch):
            return None
        left, top, right, bottom = patch.bounds
        i, j = int(np.floor(left - x)), int(np.floor(top - y))
        end_i, end_j = int(np.ceil(right - x)), int(np.ceil(bottom - y))
        columns = np.arange(i, end_i) + x + 0.5
        rows = np.arange(j, end_j) + y + 0.5
        inside = intersects_xy(patch, columns[np.newaxis, :], rows[:, np.newaxis])
        if not inside.any() or (self.valid is not None and not self.valid[j:end_j, i:end_i][inside].all()):
            return None
        return float(self.foreground[j:end_j, i:end_i][inside].mean())


@dataclass(frozen=True)
class ReferenceDifference:
    kind: str
    layer: str
    patch: Polygon
    polygon_ids: tuple[int, ...]
    context_iou: float | None = None
    instance: str | None = None

    @property
    def xy(self) -> XY:
        point = self.patch.representative_point()
        return (point.x, point.y)


class _IndexedLayers:
    def __init__(self, layers: Layers):
        self.layers = layers
        self.ids = {layer: tuple(shapes) for layer, shapes in layers.items()}
        self.trees = {layer: STRtree(list(shapes.values())) for layer, shapes in layers.items()}

    def hits(self, layer: str, clip: Geometry) -> tuple[int, ...]:
        indices = self.trees[layer].query(clip, predicate="intersects")
        return tuple(sorted(self.ids[layer][i] for i in indices))

    def crop(self, layer: str, clip: Geometry) -> Geometry:
        return union_all([self.layers[layer][idx].intersection(clip) for idx in self.hits(layer, clip)])


def _parts(shape: Geometry) -> Iterable[Polygon]:
    if isinstance(shape, Polygon):
        if not shape.is_empty:
            yield shape
    else:
        for part in getattr(shape, "geoms", ()):
            yield from _parts(part)


_WANTS_PRESENT = {"collinear_gap", "t_gap", "missing_metal", "missing_via", "shifted_via"}
_WANTS_ABSENT = {"extra_metal", "narrow_bridge", "point_touch", "extra_via"}


def _context_iou(current: Mapping[str, Geometry], other: Mapping[str, Geometry], mask: Polygon | None) -> float | None:
    shared = total = 0.0
    for layer in current.keys() & other.keys():
        a = current[layer] if mask is None else current[layer].difference(mask)
        b = other[layer] if mask is None else other[layer].difference(mask)
        overlap = a.intersection(b).area
        shared += overlap
        total += a.area + b.area - overlap
    return shared / total if total else None


def _match(name, source_type, fill, context_iou, wants_present, orientation=None):
    support = fill if wants_present else 1 - fill
    vote = "support" if support >= 0.75 else "contradiction" if support <= 0.25 else "mixed"
    return dict(
        source=name,
        source_type=source_type,
        vote=vote,
        site_fill=fill,
        context_iou=context_iou,
        orientation=orientation,
    )


class TopologyEvidence:
    def __init__(
        self,
        layers: Layers,
        *,
        via_layer: str = "via",
        references: Sequence[GeometryObservation] = (),
        observations: Sequence[GeometryObservation | MaskObservation] = (),
        cells: Sequence[CellInstance] = (),
        pins: Sequence[FunctionPin] = (),
        context_radius: float = 12.0,
    ):
        if not isfinite(context_radius) or context_radius <= 0:
            raise ValueError("context radius must be positive and finite")
        names = [s.name for s in (*references, *observations)]
        if len(set(names)) != len(names):
            raise ValueError("each observation needs a distinct source name")
        if len({c.instance for c in cells}) != len(cells):
            raise ValueError("cell instance names must be distinct")
        self._data = _IndexedLayers(layers)
        self._via_layer = via_layer
        self._vectors = [(s, _IndexedLayers(s.layers), "reference") for s in references]
        self._vectors.extend(
            (s, _IndexedLayers(s.layers), "frame") for s in observations if isinstance(s, GeometryObservation)
        )
        self._masks = [s for s in observations if isinstance(s, MaskObservation)]
        self._cells = tuple(cells)
        self._cell_tree = STRtree([c.bounds for c in cells])
        self._pattern_groups: dict[str, tuple[PatternGroup, ...]] = {}
        self._pins = tuple(pins)
        self._radius = context_radius

    def reference_differences(
        self, *, cancelled: Callable[[], bool] | None = None, exemplar_layers: Layers | None = None
    ) -> Iterable[ReferenceDifference]:
        """Signed local residuals; contacts crossing the observed area boundary are censored."""
        emitted = set()
        _check_cancelled(cancelled)
        for source, other, source_type in self._vectors:
            if source_type != "reference":
                continue
            for layer in sorted(self._data.layers.keys() & other.layers.keys()):
                category = "via" if layer == self._via_layer else "metal"
                for sign, foreground, background in (("extra", self._data, other), ("missing", other, self._data)):
                    for idx in foreground.hits(layer, source.coverage):
                        _check_cancelled(cancelled)
                        shape = foreground.layers[layer][idx].intersection(source.coverage)
                        residual = shape.difference(background.crop(layer, shape))
                        for patch in _parts(residual):
                            if patch.intersects(source.coverage.boundary):
                                continue
                            key = (sign, layer, patch.normalize().wkb)
                            if key in emitted:
                                continue
                            emitted.add(key)
                            yield ReferenceDifference(f"{sign}_{category}", layer, patch, self._data.hits(layer, patch))
        for finding in self.peer_differences(cancelled=cancelled, exemplar_layers=exemplar_layers):
            key = (finding.kind.split("_", 1)[0], finding.layer, finding.patch.normalize().wkb)
            if key not in emitted:
                emitted.add(key)
                yield finding

    def peer_differences(
        self, *, cancelled: Callable[[], bool] | None = None, exemplar_layers: Layers | None = None
    ) -> Iterable[ReferenceDifference]:
        """Compare each placed cell to the first (operator-selected) exemplar of its template."""
        exemplars = {}
        external = _IndexedLayers(exemplar_layers) if exemplar_layers is not None else None
        for cell in self._cells:
            _check_cancelled(cancelled)
            if cell.template not in exemplars:
                data = external or self._data
                actual = {layer: data.crop(layer, cell.bounds) for layer in data.layers}
                exemplars[cell.template] = (cell, actual)
                continue
            actual = {layer: self._data.crop(layer, cell.bounds) for layer in self._data.layers}
            exemplar, pattern = exemplars[cell.template]
            if exemplar.bounds.intersection(cell.bounds).area:
                continue
            choices = []
            for name, transform in _orientations(exemplar.bounds, cell.bounds):
                if cell.orientation and cell.orientation != name:
                    continue
                intended = {layer: affine_transform(shape, transform) for layer, shape in pattern.items()}
                score = _context_iou(actual, intended, None)
                if score is not None and score > 0.5:
                    choices.append((score, intended))
            if not choices:
                continue
            choices.sort(key=lambda c: -c[0])
            best_score, intended = choices[0]
            for layer in actual.keys() & intended.keys():
                category = "via" if layer == self._via_layer else "metal"
                for sign, foreground, background in (
                    ("extra", actual[layer], intended[layer]),
                    ("missing", intended[layer], actual[layer]),
                ):
                    for patch in _parts(foreground.difference(background)):
                        if patch.intersects(cell.bounds.boundary):
                            continue
                        similarity = _context_iou(actual, intended, patch)
                        if similarity is None or similarity < 0.8:
                            continue
                        # Symmetric surroundings can leave the orientation ambiguous.
                        # Only report a residual agreed on by every near-best pose.
                        fills = [
                            alternate[layer].intersection(patch).area / patch.area
                            for score, alternate in choices
                            if score >= best_score - 0.01
                        ]
                        if (sign == "extra" and max(fills) <= 0.25) or (sign == "missing" and min(fills) >= 0.75):
                            yield ReferenceDifference(
                                f"{sign}_{category}",
                                layer,
                                patch,
                                self._data.hits(layer, patch),
                                similarity,
                                cell.instance,
                            )

    def assess(self, kind: str, layer: str, patch: Polygon, *, cancelled: Callable[[], bool] | None = None) -> dict:
        _check_cancelled(cancelled)
        if kind not in _WANTS_PRESENT | _WANTS_ABSENT:
            raise ValueError(f"unknown topology candidate kind: {kind}")
        if patch.is_empty or not patch.is_valid or patch.area <= 0:
            raise ValueError("the disputed site must have positive valid area")
        wants_present = kind in _WANTS_PRESENT
        matches = []
        window = patch.envelope.buffer(self._radius, cap_style="square", join_style="mitre")
        for source, other, source_type in self._vectors:
            if layer not in other.layers or not source.coverage.covers(patch):
                continue
            clip = window.intersection(source.coverage)
            shared = self._data.layers.keys() & other.layers.keys()
            current = {key: self._data.crop(key, clip) for key in shared}
            alternate = {key: other.crop(key, clip) for key in shared}
            similarity = _context_iou(current, alternate, patch)
            # The operator supplied the reference already registered at these
            # coordinates. A second nearby defect can lower its context IoU.
            if layer not in alternate or (source_type != "reference" and (similarity is None or similarity < 0.8)):
                continue
            fill = alternate[layer].intersection(patch).area / patch.area
            matches.append(_match(source.name, source_type, fill, similarity, wants_present))
        for mask in self._masks:
            if mask.layer == layer:
                fill = mask.occupancy(patch)
                if fill is not None:
                    matches.append(_match(mask.name, "mask", fill, None, wants_present))
        matches.extend(self._cell_matches(layer, patch, wants_present, window, cancelled))
        pins = [
            dict(instance=p.instance, name=p.name, role=p.role)
            for p in self._pins
            if p.layer == layer and patch.covers(Point(p.xy))
        ]
        return {
            "support_count": sum(m["vote"] == "support" for m in matches),
            "contradiction_count": sum(m["vote"] == "contradiction" for m in matches),
            "matches": matches,
            "pins": pins,
        }

    def _groups(self, template, cancelled):
        """One masked geometric comparison per distinct translated pattern; each placement still votes."""
        if template not in self._pattern_groups:
            groups = {}
            for peer in self._cells:
                _check_cancelled(cancelled)
                if peer.template != template:
                    continue
                x, y, x1, y1 = peer.bounds.bounds
                pattern = {layer: self._data.crop(layer, peer.bounds) for layer in self._data.layers}
                local_geometry = tuple(translate(shape, -x, -y).normalize().wkb for shape in pattern.values())
                key = (x1 - x, y1 - y, local_geometry)
                if key not in groups:
                    groups[key] = (peer.bounds, pattern, [])
                groups[key][2].append((peer.instance, (x, y, x1, y1)))
            self._pattern_groups[template] = tuple(groups.values())
        return self._pattern_groups[template]

    def _cell_matches(self, layer, patch, wants_present, window, cancelled):
        if layer not in self._data.layers:
            return
        voted = set()
        for i in self._cell_tree.query(patch, predicate="covered_by"):
            target = self._cells[i]
            excluded = {
                self._cells[j].bounds.bounds
                for j in self._cell_tree.query(target.bounds)
                if self._cells[j].bounds.intersection(target.bounds).area > 0
            }
            clip = target.bounds.intersection(window)
            current = {key: self._data.crop(key, clip) for key in self._data.layers}
            for bounds, pattern, peers in self._groups(target.template, cancelled):
                _check_cancelled(cancelled)
                eligible = [
                    (name, footprint)
                    for name, footprint in peers
                    if footprint not in excluded and footprint not in voted
                ]
                if not eligible:
                    continue
                choices = []
                for name, transform in _orientations(bounds, target.bounds):
                    placed = {
                        key: affine_transform(shape, transform).intersection(clip) for key, shape in pattern.items()
                    }
                    score = _context_iou(current, placed, patch)
                    if score is not None and score >= 0.8:
                        choices.append(
                            _match(
                                eligible[0][0],
                                "cell",
                                placed[layer].intersection(patch).area / patch.area,
                                score,
                                wants_present,
                                name,
                            )
                        )
                if choices:
                    choices.sort(key=lambda c: -c["context_iou"])
                    best = choices[0]
                    # Near-tied orientations that disagree at the site do not vote.
                    if all(
                        c["vote"] == best["vote"] for c in choices if c["context_iou"] >= best["context_iou"] - 0.01
                    ):
                        for source, footprint in eligible:
                            if footprint not in voted:
                                voted.add(footprint)
                                yield {**best, "source": source}


def _rotations():
    for reflected in (False, True):
        for turn, (a, b, d, e) in enumerate(((1, 0, 0, 1), (0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0))):
            if reflected:
                a, d = -a, -d
            yield f"{'mirror_' if reflected else ''}r{turn * 90}", (a, b, d, e)


def _orientations(source: Polygon, target: Polygon):
    sx, sy = source.centroid.coords[0]
    tx, ty = target.centroid.coords[0]
    for name, (a, b, d, e) in _rotations():
        transform = (a, b, d, e, tx - a * sx - b * sy, ty - d * sx - e * sy)
        if affine_transform(source, transform).equals_exact(target, 1e-8, normalize=True):
            yield name, transform


def _check_cancelled(cancelled: Callable[[], bool] | None):
    if cancelled and cancelled():
        raise CancelledError


def _anchor_key(layer: str, shape: Geometry):
    x0, y0, x1, y1 = shape.bounds
    return layer, round(shape.area, 5), *sorted((round(x1 - x0, 5), round(y1 - y0, 5)))


def find_cell_instances(
    layers: Layers,
    exemplar: CellInstance,
    *,
    limit: int | None = 100,
    cancelled: Callable[[], bool] | None = None,
    exemplar_layers: Layers | None = None,
    covered: Callable[[Polygon], bool] | None = None,
) -> list[CellInstance]:
    """Find translated/orthogonally transformed copies by intact same-layer shape anchors."""
    _check_cancelled(cancelled)
    if limit is not None and limit < 1:
        raise ValueError("specify a positive result limit or None")
    index = _IndexedLayers(layers)
    reference = _IndexedLayers(exemplar_layers) if exemplar_layers is not None else index
    pattern = {layer: reference.crop(layer, exemplar.bounds) for layer in reference.layers}
    anchors = defaultdict(list)
    for layer in reference.layers:
        for idx in reference.hits(layer, exemplar.bounds):
            shape = reference.layers[layer][idx]
            if exemplar.bounds.covers(shape):
                anchors[_anchor_key(layer, shape)].append(shape)
    if not anchors:
        return []
    destinations = defaultdict(list)
    for layer, shapes in layers.items():
        for shape in shapes.values():
            _check_cancelled(cancelled)
            key = _anchor_key(layer, shape)
            if key in anchors and not exemplar.bounds.covers(shape):
                destinations[key].append(shape)
    # A template may contain hundreds of identical contacts. Nominate poses
    # from three distinctive anchors; verify using all geometry on every layer.
    ranked = [(len(destinations[k]), k, shape) for k, shapes in anchors.items() if destinations[k] for shape in shapes]
    ranked.sort(key=lambda r: (r[0], -r[2].area))
    proposals = defaultdict(set)
    for _, key, anchor in ranked[:3]:
        sx, sy = anchor.centroid.coords[0]
        ax, ay, bx, by = anchor.bounds
        poses = []
        for name, (a, b, d, e) in _rotations():
            transform = (a, b, d, e, -a * sx - b * sy, -d * sx - e * sy)
            bounds = affine_transform(exemplar.bounds, transform).bounds
            width = (bx - ax) if a else (by - ay)
            poses.append((name, transform, bounds, width))
        left, top, right, bottom = exemplar.bounds.bounds
        for shape in destinations[key]:
            _check_cancelled(cancelled)
            cx, cy = shape.centroid.coords[0]
            x0, _, x1, _ = shape.bounds
            for name, (a, b, d, e, dx, dy), (x, y, xx, yy), width in poses:
                if abs(width - (x1 - x0)) > 1e-5:
                    continue
                coords = (x + cx, y + cy, xx + cx, yy + cy)
                if coords[0] < right and left < coords[2] and coords[1] < bottom and top < coords[3]:
                    continue
                proposals[coords].add((name, (a, b, d, e, dx + cx, dy + cy)))
    matches = []
    for coords, orientations in proposals.items():
        _check_cancelled(cancelled)
        bounds = box(*coords)
        if covered is not None and not covered(bounds):
            continue
        actual = {layer: index.crop(layer, bounds) for layer in layers}
        candidates = []
        for name, transform in orientations:
            placed = {k: affine_transform(v, transform) for k, v in pattern.items()}
            score = _context_iou(actual, placed, None)
            if score is not None and score >= 0.8:
                candidates.append((score, name))
        if candidates:
            candidates.sort(reverse=True)
            score, name = candidates[0]
            orientation = name if len(candidates) == 1 or candidates[1][0] < score - 0.01 else None
            matches.append((score, bounds, orientation))
    matches.sort(key=lambda m: (-m[0], m[1].bounds))
    occupancy = STRtree([m[1] for m in matches])
    suppressed: set[int] = set()
    result: list[CellInstance] = []
    for i, (_, bounds, orientation) in enumerate(matches):
        _check_cancelled(cancelled)
        if i in suppressed:
            continue
        result.append(CellInstance(exemplar.template, f"{exemplar.instance}-{len(result) + 1}", bounds, orientation))
        if len(result) == limit:
            break
        suppressed.update(j for j in occupancy.query(bounds) if matches[j][1].intersection(bounds).area > 0)
    return result


def transfer_pins(exemplar: CellInstance, peer: CellInstance, pins: Iterable[FunctionPin]) -> tuple[FunctionPin, ...]:
    """Transfer explicitly typed pins only for an unambiguous orthogonal placement."""
    if peer.template != exemplar.template or not peer.orientation:
        return ()
    for name, transform in _orientations(exemplar.bounds, peer.bounds):
        if name == peer.orientation:
            return tuple(
                FunctionPin(peer.instance, p.name, p.role, p.layer, affine_transform(Point(p.xy), transform).coords[0])
                for p in pins
                if p.instance == exemplar.instance
            )
    return ()


@dataclass(frozen=True)
class ShiftObservation:
    expected_xy: XY
    observed_xy: XY

    @property
    def offset(self) -> XY:
        return self.observed_xy[0] - self.expected_xy[0], self.observed_xy[1] - self.expected_xy[1]


def systematic_seam_offsets(
    shifts: Iterable[ShiftObservation],
    seams: Mapping[str, LineString],
    *,
    distance: float,
    tolerance: float,
) -> list[dict]:
    """Report a common displacement near a known stitch boundary at >=3 distinct sites."""
    if not all(isfinite(x) and x >= 0 for x in (distance, tolerance)):
        raise ValueError("seam distance and offset tolerance must be finite and nonnegative")
    shifts = sorted(set(shifts), key=lambda s: (s.expected_xy, s.observed_xy))
    result = []
    for name, seam in seams.items():
        nearby = [
            s for s in shifts if Point(s.expected_xy).distance(seam) <= distance and dist(s.offset, (0, 0)) > tolerance
        ]
        index = STRtree([Point(s.offset) for s in nearby])
        visited: set[XY] = set()
        for sample in nearby:
            if sample.expected_xy in visited:
                continue
            neighbors = index.query(Point(sample.offset), predicate="dwithin", distance=tolerance)
            group = {nearby[i].expected_xy: nearby[i] for i in neighbors if nearby[i].expected_xy not in visited}
            if len(group) < 3:
                continue
            delta = tuple(median(s.offset[axis] for s in group.values()) for axis in (0, 1))
            result.append(dict(seam=name, offset=delta, sites=sorted(group)))
            visited.update(group)
    return result
