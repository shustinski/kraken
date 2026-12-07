"""Compare independent, pinned vector observations on an actual frame overlap."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import hypot
from pathlib import Path

from shapely import STRtree, Polygon, box, get_parts, union_all
from shapely.affinity import affine_transform, translate

from contour.infrastructure.stitch_cif import load_stitch_cif
from contour.topology_evidence import ShiftObservation, systematic_seam_offsets
from kraken_manager.domain.stitch_plan import TilePlacement
from kraken_manager.infrastructure.stitching import StitchCancelled, pixel_transform


@dataclass
class RegisteredFrame:
    footprint: Polygon
    contacts: list[Polygon]
    conductors: list[Polygon]


def register_frame(tile: TilePlacement, reference: TilePlacement, path: Path, digest: str) -> RegisteredFrame:
    matrix = pixel_transform(tile, reference)
    affine = [matrix[0, 0], matrix[0, 1], matrix[1, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]]
    footprint = affine_transform(box(-0.5, -0.5, tile.width - 0.5, tile.height - 0.5), affine)
    source = load_stitch_cif(path, expected_sha256=digest, image_size=(tile.width, tile.height))
    contacts: list[Polygon] = []
    conductors: list[Polygon] = []
    for name, polygon in source:
        (contacts if name == "via" else conductors).append(affine_transform(polygon, affine))
    return RegisteredFrame(footprint, contacts, conductors)


def _via_matches(
    first: RegisteredFrame, second: RegisteredFrame, overlap: Polygon, cancelled: Callable[[], bool]
) -> Iterator[tuple[ShiftObservation, Polygon, Polygon]]:
    # Match only unambiguous contacts of similar shape wholly visible in both frames.
    left = [p for p in first.contacts if overlap.covers(p)]
    right = [p for p in second.contacts if overlap.covers(p)]
    lc, rc = [p.centroid for p in left], [p.centroid for p in right]
    left_index, right_index = STRtree(lc), STRtree(rc)
    for i, point in enumerate(lc):
        if cancelled():
            raise StitchCancelled("Проверка слоя остановлена")
        candidates = right_index.query(point, predicate="dwithin", distance=4)
        if len(candidates) != 1:
            continue
        j = candidates[0]
        if len(left_index.query(rc[j], predicate="dwithin", distance=4)) != 1:
            continue
        shift = ShiftObservation(point.coords[0], rc[j].coords[0])
        aligned = translate(left[i], *shift.offset)
        if aligned.intersection(right[j]).area / aligned.union(right[j]).area < 0.8:
            continue
        yield shift, left[i], right[j]


@dataclass
class _Track:
    source: Polygon
    visible: Polygon
    site: tuple[float, float]
    whole: bool
    normal: tuple[float, float]
    straight: bool


def _tracks(polygons: list[Polygon], overlap: Polygon, cancelled: Callable[[], bool]) -> list[_Track]:
    # Pieces authored separately but touching in one source count as one observation.
    selected = []
    for polygon in polygons:
        if cancelled():
            raise StitchCancelled("Проверка слоя остановлена")
        if overlap.intersects(polygon):
            selected.append(polygon)
    tracks = []
    interior = overlap.buffer(-0.75)
    seam_band = overlap.difference(overlap.buffer(-16))
    for polygon in get_parts(union_all(selected)):
        if cancelled():
            raise StitchCancelled("Проверка слоя остановлена")
        visible = polygon.intersection(overlap)
        if not isinstance(visible, Polygon) or visible.area <= 0:
            continue
        near_seam = visible.intersection(seam_band)
        if near_seam.area <= 0:
            continue
        envelope = polygon.minimum_rotated_rectangle
        corners = list(envelope.exterior.coords)
        edges = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(corners[:2], corners[1:3], strict=True)]
        (sx, sy), (lx, ly) = sorted(edges, key=lambda e: hypot(*e))
        length, width = hypot(lx, ly), hypot(sx, sy)
        if length < 2.5 * width or visible.area < 2.5 * width**2:
            continue
        tracks.append(
            _Track(
                polygon,
                visible,
                near_seam.representative_point().coords[0],
                interior.covers(polygon),
                (-ly / length, lx / length),
                polygon.area >= 0.97 * envelope.area,
            )
        )
    return tracks


def _track_shift(a: _Track, b: _Track, overlap: Polygon) -> tuple[bool, ShiftObservation] | None:
    projected = not (a.whole and b.whole)
    pa, pb = a.visible.centroid, b.visible.centroid
    dx, dy = pb.x - pa.x, pb.y - pa.y
    if projected:
        # A clipped straight strip carries no information about translation along its axis.
        nx, ny = a.normal
        if not a.straight or not b.straight or abs(nx * b.normal[0] + ny * b.normal[1]) < 0.999:
            return None
        # The original strip's median line has the same normal coordinate at every station.
        ca, cb = a.source.centroid, b.source.centroid
        offset = (cb.x - ca.x) * nx + (cb.y - ca.y) * ny
        dx, dy = nx * offset, ny * offset
    if hypot(dx, dy) > 4:
        return None
    common = overlap.intersection(translate(overlap, dx, dy))
    aligned = translate(a.source, dx, dy).intersection(common)
    observed = b.source.intersection(common)
    union_area = aligned.union(observed).area
    if not union_area or aligned.intersection(observed).area < 0.8 * union_area:
        return None
    # Keep the location on actual material even for a bent track with an exterior centroid.
    x, y = a.site
    return projected, ShiftObservation(a.site, (x + dx, y + dy))


def _track_matches(
    first: RegisteredFrame, second: RegisteredFrame, overlap: Polygon, cancelled: Callable[[], bool]
) -> Iterator[tuple[bool, ShiftObservation, Polygon, Polygon]]:
    left = _tracks(first.conductors, overlap, cancelled)
    right = _tracks(second.conductors, overlap, cancelled)
    index = STRtree([t.visible for t in right])
    matches: dict[int, list[tuple[int, tuple[bool, ShiftObservation]]]] = {}
    counts = [0] * len(right)
    for i, track in enumerate(left):
        for j in index.query(track.visible, predicate="dwithin", distance=4):
            if cancelled():
                raise StitchCancelled("Проверка слоя остановлена")
            result = _track_shift(track, right[j], overlap)
            if result is None:
                continue
            counts[j] += 1
            matches.setdefault(i, []).append((j, result))
    for i, candidates in matches.items():
        if len(candidates) == 1:
            j, (projected, shift) = candidates[0]
            if counts[j] == 1:
                yield projected, shift, left[i].visible, right[j].visible


@dataclass
class SeamGroup:
    layer: str
    transverse_only: bool
    offset: tuple[float, float]
    sites: list[tuple[float, float]]
    patch: Polygon
    footprints: list[Polygon]


def repeated_offsets(
    first: RegisteredFrame, second: RegisteredFrame, cancelled: Callable[[], bool]
) -> Iterator[SeamGroup]:
    overlap = first.footprint.intersection(second.footprint)
    if overlap.area <= 0:
        return
    observations: dict[tuple[str, bool], dict[ShiftObservation, tuple[Polygon, Polygon]]] = {
        ("via", False): {},
        ("conductor", False): {},
        ("conductor", True): {},
    }
    for shift, a, b in _via_matches(first, second, overlap, cancelled):
        observations["via", False][shift] = (a, b)
    for projected, shift, a, b in _track_matches(first, second, overlap, cancelled):
        observations["conductor", projected][shift] = (a, b)
    for (layer, projected), pairs in observations.items():
        locations = {shift.expected_xy: v for shift, v in pairs.items()}
        for group in systematic_seam_offsets(pairs, {"overlap": overlap.boundary}, distance=16, tolerance=0.75):
            sites = group["sites"]
            patch = locations[sites[0]][0].union(locations[sites[0]][1]).convex_hull
            yield SeamGroup(layer, projected, group["offset"], sites, patch, [g for xy in sites for g in locations[xy]])
