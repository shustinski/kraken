"""Analysis of an immutable snapshot in the displayed frame's pixel coordinates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from shapely import STRtree, total_bounds
from shapely.geometry import Polygon, box

from contour.domain import PolygonData
from contour.graphics.tool_mode_logic import is_via_polygon
from contour.serializers_parts.load_polygons_cif import load_polygons_cif

if TYPE_CHECKING:
    from contour.topology_detectors import TopologyFinding
    from contour.topology_evidence import ReferenceDifference
    from contour.topology_trace import TraceIndex


def geometry_layers(polygons: list[PolygonData], conductor: str) -> dict[str, dict[int, Polygon]]:
    holes = defaultdict(list)
    roots = {item.id for item in polygons if not item.is_hole}
    for item in polygons:
        if item.is_hole:
            if item.parent_id not in roots:
                raise ValueError(f"Вырез {item.id} без родительского полигона")
            holes[item.parent_id].append(item.points)
    layers: dict[str, dict[int, Polygon]] = {conductor: {}, "via": {}}
    for item in polygons:
        if item.is_hole:
            continue
        geometry = Polygon(item.points, holes.get(item.id, []))
        if geometry.is_empty or not geometry.is_valid:
            raise ValueError(f"Проверьте контур объекта {item.id}: некорректная геометрия")
        layer = "via" if is_via_polygon(item) else conductor
        layers[layer][item.id] = geometry
    return layers


@dataclass(frozen=True)
class Inspection:
    frame: str
    index: TraceIndex
    findings: tuple[TopologyFinding | ReferenceDifference, ...]
    reasons: tuple[str, ...]
    reference_layers: dict[str, dict[int, Polygon]]
    wire_cache: WireCache | None = None
    analogs: tuple[tuple[str, Polygon] | None, ...] = ()


@dataclass(frozen=True)
class WireCache:
    metal: dict[int, Polygon]
    limits: tuple[float, float]
    findings: tuple[TopologyFinding, ...]


def _wire_candidates(frame, index, shapes, limits, previous, cancelled):
    from contour.topology_detectors import detect_topology

    old = previous.wire_cache if previous and previous.frame == frame else None
    region = None
    retained = []
    if old and old.limits == limits:
        changed = []
        for key in old.metal.keys() | shapes.keys():
            a, b = old.metal.get(key), shapes.get(key)
            if a != b:
                changed.extend(g for g in (a, b) if g is not None)
        if not changed:
            return old
        region = box(*total_bounds(changed)).buffer(max(limits), join_style="mitre")
        retained = [f for f in old.findings if not region.intersects(f.patch)]
    local = (
        shapes
        if region is None
        else {obj.key[2]: obj.geometry for obj in index.query("M1", region, max(limits)) if obj.key[1] == frame}
    )
    found = detect_topology({"M1": local}, {}, max_gap=limits[0], bridge_width=limits[1], cancelled=cancelled)
    if region is not None:
        found = retained + [f for f in found if region.intersects(f.patch)]
        found.sort(key=lambda f: (-f.score, f.layer, f.xy, f.kind, f.polygon_ids))
    return WireCache(shapes, limits, tuple(found))


def _local_context(findings, extent, max_gap) -> Iterator[tuple[int, str]]:
    border = box(*extent).boundary
    # Group only comparable wire ends, then count nearby occurrences on the same layer.
    groups = defaultdict(list)
    signatures = {}
    for i, f in enumerate(findings):
        if f.kind not in ("collinear_gap", "t_gap"):
            continue
        measurement = f.evidence
        signature = (f.layer, f.kind, round(measurement["end_width"], 1), round(measurement["gap"], 1))
        signatures[i] = signature
        groups[signature].append(f.patch.centroid)
    trees = {s: STRtree(sites) for s, sites in groups.items() if len(sites) >= 3}
    for i, f in enumerate(findings):
        notes = []
        if f.patch.distance(border) <= max_gap:
            notes.append("У границы наблюдаемого кадра")
        tree = trees.get(signatures[i]) if i in signatures else None
        if tree is not None:
            count = len(
                tree.query(f.patch.centroid, predicate="dwithin", distance=12 * max(max_gap, f.evidence["end_width"]))
            )
            if count >= 3:
                notes.append(f"Похожие окончания повторяются в окрестности: {count}")
        yield -len(notes), ". ".join(notes)


def inspect_frame(
    polygons,
    frame: str,
    extent,
    second_layer: Path | None,
    reference: Path | None,
    max_gap: float,
    bridge_width: float,
    cancel: Event,
    *,
    mask: Path | None = None,
    reference_verified: bool = False,
    primary: Path | None = None,
    via_file: Path | None = None,
    cells=(),
    pins=(),
    trace_only=False,
    previous: Inspection | None = None,
) -> Inspection:
    from contour.application.topology_neighbors import overlap_observations
    from contour.topology_detectors import detect_topology
    from contour.topology_trace import TraceIndex, TraceObject

    layers = geometry_layers(polygons, "M1")
    expected_size = (round(extent[2] - extent[0]), round(extent[3] - extent[1]))
    assigned = [path.resolve() for path in (primary, second_layer, via_file) if path is not None]
    if len(set(assigned)) != len(assigned):
        raise ValueError("Разным физическим слоям назначен один файл CIF")

    def registered(path, layer):
        _, dimensions, sample = load_polygons_cif(path)
        if dimensions and tuple(dimensions) != expected_size:
            raise ValueError(f"{path.name}: размер CIF отличается от текущего кадра")
        return geometry_layers(sample, layer)

    if primary:
        if layers["M1"]:
            raise ValueError("Активный CIF уже содержит металл. Снимите дополнительный основной слой.")
        layers["M1"] = registered(primary, "M1")["M1"]
    if via_file:
        if layers["via"]:
            raise ValueError("Активный CIF уже содержит переходы. Снимите дополнительный слой переходов.")
        supplied = registered(via_file, "M1")
        # A dedicated contact CIF may encode its apertures as P primitives.
        layers["via"] = supplied["via"] or supplied["M1"]
    if second_layer:
        layers["M2"] = registered(second_layer, "M2")["M2"]
    via_pair = ("M1", "M2") if second_layer and (primary or layers["M1"]) else None
    objects = [
        TraceObject((layer, frame, i), shape, is_via=layer == "via")
        for layer, polygons_by_id in layers.items()
        for i, shape in polygons_by_id.items()
    ]
    neighbors = overlap_observations(frame, cancel.is_set)
    for neighbor in neighbors:
        objects.extend(
            TraceObject((layer, neighbor.name, i), shape, is_via=layer == "via")
            for layer, values in neighbor.layers.items()
            for i, shape in values.items()
        )
    index = TraceIndex(objects, via_layers={"via": via_pair} if via_pair else {})
    if trace_only:
        return Inspection(frame, index, (), (), {})
    wire_cache = None
    findings: list[TopologyFinding | ReferenceDifference]
    if second_layer is None and not layers["via"]:
        wire_cache = _wire_candidates(frame, index, layers["M1"], (max_gap, bridge_width), previous, cancel.is_set)
        findings = list(wire_cache.findings)
    else:
        findings = list(
            detect_topology(
                {
                    k: v
                    for k, v in layers.items()
                    if k != "via" and (v or (k == "M1" and primary) or (k == "M2" and second_layer))
                },
                layers["via"],
                via_layers=("M1", "M2"),
                max_gap=max_gap,
                bridge_width=bridge_width,
                cancelled=cancel.is_set,
            )
        )
    reference_layers = {}
    from contour.topology_evidence import GeometryObservation, MaskObservation, TopologyEvidence

    references, observations = [], list(neighbors)
    if reference and not cancel.is_set():
        reference_layers = registered(reference, "M1")
        references.append(GeometryObservation(str(reference), reference_layers, box(*extent)))
    if mask and not cancel.is_set():
        import numpy as np
        from PIL import Image

        with Image.open(mask) as image:
            if image.mode not in ("1", "L") or image.size != (
                round(extent[2] - extent[0]),
                round(extent[3] - extent[1]),
            ):
                raise ValueError("Нужна бинарная маска размера кадра (белый — металл)")
            data = np.asarray(image.convert("L"))
            if not ((data == 0) | (data == 255)).all():
                raise ValueError("В маске допустимы только значения 0 и 255")
        observations.append(MaskObservation(str(mask), "M1", data == 255))
    evidence = None
    if references or observations or cells or pins:
        evidence = TopologyEvidence(layers, references=references, observations=observations, cells=cells, pins=pins)
        existing = {(f.layer, f.patch.normalize().wkb) for f in findings}
        for residual in evidence.reference_differences(cancelled=cancel.is_set):
            if cancel.is_set():
                break
            signature = (residual.layer, residual.patch.normalize().wkb)
            if signature not in existing:
                findings.append(residual)
                existing.add(signature)
    ranked = []
    cell_bounds = {cell.instance: cell.bounds for cell in cells}
    for finding, (priority, local_reason) in zip(findings, _local_context(findings, extent, max_gap), strict=True):
        if cancel.is_set():
            break
        detail = ""
        analog = None
        if evidence is not None:
            assessment = evidence.assess(finding.kind, finding.layer, finding.patch, cancelled=cancel.is_set)
            sources = assessment["matches"]
            unverified = any(s["source_type"] == "reference" for s in sources) and not reference_verified
            if unverified:
                sources = [s for s in sources if s["source_type"] != "reference"]
            peers = [s for s in sources if s["source_type"] == "cell" and s["source"] in cell_bounds]
            if peers:
                # Navigate to the nearest comparable implementation on this frame.
                nearest = min(peers, key=lambda s: cell_bounds[s["source"]].distance(finding.patch))
                name = nearest["source"]
                analog = (name, cell_bounds[name])
            detail = " · ".join(f"{Path(s['source']).name}: заполнение {s['site_fill']:.0%}" for s in sources[:3])
            support = sum(s["vote"] == "support" for s in sources)
            contradictions = sum(s["vote"] == "contradiction" for s in sources)
            if sources:
                detail = f"Подтверждают: {support} из {len(sources)}. {detail}"
            elif not hasattr(finding, "score") and reference:
                detail = f"Расхождение с CIF {reference.name}; окружение требует проверки"
            if unverified and reference:
                detail = ". ".join(filter(None, (detail, f"Версия для сравнения: {reference.name}")))
            priority += 3 * (support - contradictions)
            if assessment["pins"]:
                priority -= 1
                detail += " · Позиция вывода элемента"
        ranked.append((priority, finding, ". ".join(filter(None, (local_reason, detail))), analog))
    ranked.sort(key=lambda result: -result[0])
    return Inspection(
        frame,
        index,
        tuple(r[1] for r in ranked),
        tuple(r[2] for r in ranked),
        reference_layers,
        wire_cache,
        tuple(r[3] for r in ranked),
    )
