"""Analysis of an immutable snapshot in the displayed frame's pixel coordinates."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from shapely.geometry import Polygon, box

from contour._native import backend
from contour.domain import PolygonData
from contour.serializers_parts.load_polygons_cif import load_polygons_cif

if TYPE_CHECKING:
    from contour.topology_detectors import TopologyFinding
    from contour.topology_evidence import ReferenceDifference
    from contour.topology_trace import TraceIndex


def geometry_layers(polygons: list[PolygonData], conductor: str) -> dict[str, dict[int, Polygon]]:
    return backend.inspection_geometry_layers(polygons, conductor)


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
    return backend.inspection_wire_candidates(frame, index, shapes, limits, previous, cancelled)


def _local_context(findings, extent, max_gap) -> Iterator[tuple[int, str]]:
    yield from backend.inspection_local_context(findings, extent, max_gap)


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
            foreground = backend.observation_mask(np.asarray(image.convert("L")))
        observations.append(MaskObservation(str(mask), "M1", foreground))
    evidence = None
    if references or observations or cells or pins:
        evidence = TopologyEvidence(layers, references=references, observations=observations, cells=cells, pins=pins)
        existing = {backend.inspection_signature(f) for f in findings}
        for residual in evidence.reference_differences(cancelled=cancel.is_set):
            if cancel.is_set():
                break
            signature = backend.inspection_signature(residual)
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
            support, _contradictions, analog, adjustment = backend.inspection_context_summary(
                sources, cell_bounds, finding.patch, bool(assessment["pins"])
            )
            detail = " · ".join(f"{Path(s['source']).name}: заполнение {s['site_fill']:.0%}" for s in sources[:3])
            if sources:
                detail = f"Подтверждают: {support} из {len(sources)}. {detail}"
            elif not hasattr(finding, "score") and reference:
                detail = f"Расхождение с CIF {reference.name}; окружение требует проверки"
            if unverified and reference:
                detail = ". ".join(filter(None, (detail, f"Версия для сравнения: {reference.name}")))
            priority += adjustment
            if assessment["pins"]:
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
