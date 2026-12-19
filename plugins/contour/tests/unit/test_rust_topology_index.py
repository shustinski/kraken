"""Topology spatial-index and tangent geometry contracts."""

import pytest
from shapely import box

from contour._native import backend

pytestmark = pytest.mark.fast


def test_index_preserves_keys_and_boundary_distance():
    shapes = {23: box(0, 0, 1, 1), 7: box(5, 0, 8, 1)}
    layer = backend.TopologyLayer(shapes)
    assert list(layer.nearby(box(2, 0, 3, 1))) == []
    assert list(layer.nearby(box(2, 0, 3, 1), 1)) == [(23, shapes[23])]
    assert layer.local_metal(box(2, 0, 3, 1), 2).area == 4
    assert backend.TopologyLayer({}).local_metal(box(0, 0, 2, 2)).is_empty


def test_projection_in_tangent_and_normal_basis():
    from contour.topology_detectors import _Edge

    edge = _Edge(1, (2, 5), (2, 9), 0.0, 1.0, 1.0, 0.0, 4.0, False)
    assert backend.edge_point(edge, 2, -1) == (1, 7)
    assert backend.edge_project(edge, (1, 7)) == (2, -1)
    assert edge.project(edge.point(1.5, 0.25)) == (1.5, 0.25)
