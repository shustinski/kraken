import numpy as np

from contour._native import backend


def test_native_gradient_arrow_grid_and_normalization():
    assert hasattr(backend, "gradient_arrows")
    gx = np.full((4, 4), 3.0)
    gy = np.full((4, 4), 4.0)
    actual = backend.gradient_arrows(gx, gy, (0.0, 0.0, 4.0, 4.0), (1.0, 2.0, 10.0, 0.08, 2500), None)
    np.testing.assert_allclose(
        actual, [(1.0, 1.0, 6.0, 8.0), (3.0, 1.0, 6.0, 8.0), (1.0, 3.0, 6.0, 8.0), (3.0, 3.0, 6.0, 8.0)]
    )


def test_native_gradient_peak_empty_and_nonfinite():
    assert hasattr(backend, "gradient_peak")
    assert backend.gradient_peak(np.array([[3.0]]), np.array([[4.0]])) == 5.0
    assert backend.gradient_peak(np.empty((0, 0)), np.empty((0, 0))) == 0.0
    assert np.isnan(backend.gradient_peak(np.array([[np.nan]]), np.array([[1.0]])))


def test_native_bilinear_and_streamline_termination():
    assert hasattr(backend, "gradient_integrate")
    grid_x, grid_y = np.meshgrid(np.arange(8, dtype=np.float32), np.arange(8, dtype=np.float32))
    fields = tuple(
        np.ascontiguousarray(a, dtype=np.float32)
        for a in (np.ones((8, 8)), np.zeros((8, 8)), np.zeros((8, 8)), grid_x, grid_y)
    )
    line = backend.gradient_integrate(fields, (1.0, 2.0), (1.0, 0.1))
    np.testing.assert_allclose(line[0], (1.0, 2.0, 0.018))
    np.testing.assert_allclose(line[1], (1.38, 2.0, 0.018))
    assert len(line) == 16
    assert backend.gradient_integrate(fields, (-1.0, 2.0), (1.0, 0.1)) == []


def test_native_inspection_empty_layers():
    assert hasattr(backend, "inspection_geometry_layers")
    assert backend.inspection_geometry_layers([], "M1") == {"M1": {}, "via": {}}


def test_native_inspection_preview_cancelled():
    from threading import Event
    from types import SimpleNamespace

    from shapely.geometry import box

    assert hasattr(backend, "inspection_compare")
    stop = Event()
    stop.set()

    class Index:
        def query(self, layer, clip):
            return [SimpleNamespace(geometry=box(0, 0, 2, 2), key=("M1", "frame", 1))]

    snapshot = SimpleNamespace(index=Index(), frame="frame")
    finding = SimpleNamespace(patch=box(0, 0, 1, 1), layer="M1", polygon_ids=(1,), kind="extra_metal")
    assert backend.inspection_compare(snapshot, finding, 100, stop) is None


def test_native_local_context_empty():
    assert hasattr(backend, "inspection_local_context")
    assert backend.inspection_local_context([], (0.0, 0.0, 10.0, 10.0), 2.0) == []


def test_native_wire_candidates_empty():
    assert hasattr(backend, "inspection_wire_candidates")
    result = backend.inspection_wire_candidates("frame", None, {}, (2.0, 1.0), None, lambda: False)
    assert result.metal == {} and result.findings == () and result.limits == (2.0, 1.0)


def test_native_neighbor_registration_and_projection():
    from shapely.geometry import box

    assert hasattr(backend, "inspection_neighbor_transform")
    active = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    neighbor = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    transform, footprint = backend.inspection_neighbor_transform(backend.inspection_inverse(active), neighbor, (10, 10))
    assert tuple(transform) == (1.0, 0.0, 0.0, 1.0, 2.0, 0.0)
    assert footprint.bounds == (1.5, -0.5, 11.5, 9.5)
    layers = backend.inspection_project_layers({"M1": {4: box(0, 0, 1, 1)}}, transform)
    assert layers["M1"][4].bounds == (2.0, 0.0, 3.0, 1.0)


def test_native_streamline_seeds_cover_field():
    assert hasattr(backend, "gradient_trace")
    x, y = np.meshgrid(np.arange(8, dtype=np.float32), np.arange(8, dtype=np.float32))
    fields = (np.ones_like(x), np.zeros_like(x), np.zeros_like(x), x, y)
    lines = backend.gradient_trace(fields, 9)
    assert len(lines) == 9
    assert all(len(line) >= 6 for line in lines)
    assert {round(line[0][1], 1) for line in lines} == {1.0, 3.5, 6.0}


def test_native_faces_preserve_winding_and_colors():
    assert hasattr(backend, "gradient_faces")
    x, y = np.meshgrid(np.array([0.0, 1.0], np.float32), np.array([0.0, 1.0], np.float32))
    zero = np.zeros_like(x)
    lut = np.zeros((256, 3), np.uint8)
    lut[0] = [10, 20, 30]
    faces, normals, colors = backend.gradient_faces((x, y, zero, zero), lut)
    assert faces == [[0, 1, 3, 2]]
    assert normals == [(0.0, 0.0, 1.0)]
    assert colors == [[10, 20, 30]]


def test_native_height_stretch_constant_and_endpoints():
    assert hasattr(backend, "gradient_stretch")
    np.testing.assert_array_equal(backend.gradient_stretch(np.ones((2, 2), np.float32)), np.zeros((2, 2), np.float32))
    values = backend.gradient_stretch(np.array([[0.0, 0.5, 1.0]], np.float32))
    assert values.dtype == np.float32 and values[0, 0] == 0.0 and values[0, 2] == 1.0


def test_native_prepare_preserves_minimum_surface_shape():
    assert hasattr(backend, "gradient_prepare")
    fields = backend.gradient_prepare(
        np.ones((3, 5), np.float32), np.zeros((3, 5), np.float32), None, "magnitude", 8, 0, np.zeros((256, 3), np.uint8)
    )
    assert len(fields) == 9 and fields[2].shape == (8, 8)
    assert fields[5] == () and fields[6].shape == (49, 4)


def test_native_small_inner_regions_and_voids():
    from shapely.geometry import box

    from contour.domain import PolygonData

    assert hasattr(backend, "vector_small_inner")
    polygons = {1: PolygonData(1, [(0, 0), (10, 0), (10, 10), (0, 10)])}
    assert backend.vector_small_inner(polygons, {}, box(2, 2, 3, 3), 2.0)
    assert not backend.vector_small_inner(polygons, {}, box(2, 2, 4, 4), 2.0)
    assert not backend.vector_small_inner(polygons, {}, box(20, 20, 21, 21), 2.0)


def test_native_inspection_context_votes_and_nearest():
    from shapely.geometry import box

    assert hasattr(backend, "inspection_context_summary")
    sources = [
        {"source_type": "cell", "source": "far", "vote": "support"},
        {"source_type": "cell", "source": "near", "vote": "contradiction"},
    ]
    cells = {"far": box(100, 100, 101, 101), "near": box(2, 2, 3, 3)}
    support, contradictions, analog, adjustment = backend.inspection_context_summary(
        sources, cells, box(0, 0, 1, 1), True
    )
    assert (support, contradictions, adjustment) == (1, 1, -1) and analog[0] == "near"


def test_native_projection_and_surface_shade():
    assert hasattr(backend, "gradient_project")
    x = np.array([[1.0, 2.0]], np.float32)
    y = np.array([[3.0, 4.0]], np.float32)
    z = np.array([[5.0, 6.0]], np.float32)
    projected = backend.gradient_project(x, y, z, (0.0, 0.0))
    for actual, expected in zip(projected, (x, z, y), strict=True):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(backend.gradient_shade(np.array([[0.0, 0.0, 1.0]], np.float32), (0.0, 0.0)), [1.0])


def test_native_surface_orders_polygons_for_painting():
    assert hasattr(backend, "gradient_surface")
    mapped = np.array([[[0.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [1.0, 1.0]]], np.float32)
    polys, colors = backend.gradient_surface(
        mapped,
        np.zeros((2, 2), np.float32),
        np.array([[0, 1, 3, 2]], np.int32),
        np.array([[0.0, 0.0, 1.0]], np.float32),
        np.array([[10, 20, 30]], np.uint8),
        (0.0, 0.0),
    )
    np.testing.assert_array_equal(polys, [[[0, 0], [1, 0], [1, 1], [0, 1]]])
    np.testing.assert_array_equal(colors, [[10, 20, 30]])


def test_native_tool_preview_keeps_brush_bounds():
    assert hasattr(backend, "vector_preview")
    preview = backend.vector_preview([(0.0, 0.0), (10.0, 0.0)], 2.0, 8)
    assert preview.bounds == (-1.0, -1.0, 11.0, 1.0) and preview.is_valid


def test_native_hit_geometry_repairs_self_intersections():
    assert hasattr(backend, "vector_hit_geometry")
    geometry = backend.vector_hit_geometry([(0.0, 0.0), (2.0, 2.0), (0.0, 2.0), (2.0, 0.0)])
    assert geometry.is_valid and geometry.area == 2.0


def test_native_inspection_signature_normalizes_ring_direction():
    from types import SimpleNamespace

    from shapely.geometry import Polygon

    assert hasattr(backend, "inspection_signature")
    points = [(0, 0), (2, 0), (2, 2), (0, 2)]
    a = SimpleNamespace(layer="M1", patch=Polygon(points))
    b = SimpleNamespace(layer="M1", patch=Polygon(points[::-1]))
    assert backend.inspection_signature(a) == backend.inspection_signature(b)


def test_native_removed_via_manifest_preserves_reference_origin():
    from shapely.geometry import box

    assert hasattr(backend, "stitched_removed_manifest")
    result = backend.stitched_removed_manifest({7: box(0, 0, 2, 2)}, {7}, (10, 20))
    assert result["7"]["type"] == "Polygon"
    assert result["7"]["coordinates"][0][0] == (12.0, 20.0)


def test_native_editor_picking_preserves_ties_and_vertex_exclusion():
    from contour.domain import PolygonData

    assert hasattr(backend, "editor_edge_at")
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    polygons = {
        1: PolygonData(1, square, bbox=(0, 0, 10, 10), area=100.0),
        2: PolygonData(2, square, bbox=(0, 0, 10, 10), area=100.0),
    }
    assert backend.editor_edge_at(polygons, [2, 1], (5.0, 0.5), 1.0, 1.0) == (2, 0)
    assert backend.editor_edge_at(polygons, [2, 1], (0.1, 0.1), 1.0, 1.0) is None
    assert backend.editor_nearest_edge(polygons, [2, 1], (5.0, 5.0), None) == (2, 0)
    assert backend.editor_vertex_at(polygons, [2, 1], (0.5, 0.5), 1.0) == (2, 0)
    assert backend.editor_nearest_vertex(polygons, [2, 1], (5.0, 5.0), None) == (2, 0)
    assert backend.editor_area_order(polygons, [2, 1]) == [2, 1]


def test_native_editor_coordinate_mutation_keeps_closed_endpoint():
    assert hasattr(backend, "editor_set_vertex")
    points = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 0.0)]
    assert backend.editor_set_vertex(points, 0, (2.5, 3.5)) == [(2, 4), (10.0, 0.0), (10.0, 10.0), (2, 4)]
    assert backend.editor_translate_edge(points, 0, (0.5, 1.5)) == [(0, 2), (10, 2), (10, 10), (0, 2)]
    assert backend.editor_insert_index(points, (5.0, 0.0)) == 1


def test_native_editor_insert_clamps_and_rounds():
    assert hasattr(backend, "editor_insert_vertex")
    assert backend.editor_insert_vertex([(0, 0)], -5, (1.5, 2.5)) == [(2, 2), (0, 0)]
