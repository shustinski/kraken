import importlib


def native():
    assert importlib.util.find_spec("contour._native.backend") is not None
    return importlib.import_module("contour._native.backend")


def test_exact_cif_lines_and_rounding():
    backend = native()
    assert backend.cif_line([(0.5, 0.5), (3.5, 2.5), (12, -1)], False, 10, 10) == "P 0 10 4 8 10 10 0 10;"
    assert backend.cif_line([(1, 2), (6, 2), (6, 9), (1, 9)], True, 20, 20) == "B 5 7 3 15;"
    assert backend.cif_line([], False, 10, 10) == ""


def test_cif_ring_operations():
    backend = native()
    ring = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert backend.cif_signed_area(ring) == 100
    assert backend.cif_rightmost(ring) == 1
    assert backend.cif_spikes([*ring, (0, 10), (0, 0)]) == ring
    assert backend.cif_edge_parameter((0, 0), (10, 0), (3, 0)) == 0.3
    assert backend.cif_crosses((0, 0), (10, 10), [(0, 10, 10, 0)])
    assert not backend.cif_crosses((0, 0), (10, 10), [(0, 0, 10, 0)])


def test_cif_boundary_order():
    backend = native()
    ring = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert backend.cif_boundary_order(ring, (4, 4), 8, True) == [1, 2]
    assert backend.cif_boundary_order(ring, (4, 4), 8, False) == [0, 3, 1, 2]


def test_native_cif_reader_commands_and_errors():
    backend = native()
    commands, warnings = backend.cif_parse("( S 20 30 ); DS 1 1 1; L M1; P 1 2 3 4 5 6; B 4 6 8 9; DF; E")
    assert commands == [("comment", "( S 20 30 )"), ("polygon", [(1, 2), (3, 4), (5, 6)]), ("box", (4, 6, 8, 9, 1, 0))]
    assert warnings == []
    import pytest

    with pytest.raises(ValueError, match="divider cannot be zero"):
        backend.cif_parse("DS 1 1 0; E")
    assert backend.cif_parse("P 1 2 3 4; E")[1] == ["'P' command ignored since no layer was selected"]


def test_native_split_and_detour_traversal_available():
    backend = native()
    assert callable(getattr(backend, "cif_split_rings", None))
    assert callable(getattr(backend, "cif_trace_cycle", None))


def test_native_slit_selection_available():
    assert callable(getattr(native(), "cif_select_slit", None))


def test_native_encode_available():
    assert callable(getattr(native(), "cif_encode_holes", None))


def test_native_family_operations_available():
    backend = native()
    assert callable(getattr(backend, "cif_normalize", None))
    assert callable(getattr(backend, "cif_punch", None))


def test_native_recovery_empty():
    backend = native()
    assert callable(getattr(backend, "cif_recover", None))
    assert backend.cif_recover([], (10, 10), False, False, False) == []


def test_strict_native_parser_available():
    assert callable(getattr(native(), "cif_parse_stitch", None))


def test_cif_checkpoints_cancel_before_publication():
    import pytest

    backend = native()
    checks = []

    def check():
        checks.append(1)
        if len(checks) == 2:
            raise InterruptedError("cancel CIF")

    with pytest.raises(InterruptedError, match="cancel CIF"):
        backend.cif_parse("L M1;" + "P 0 0 10 0 10 10 0 10;" * 12000 + "E", check)
    assert len(checks) == 2


def test_cif_long_polygon_and_unbounded_integer_roundtrip():
    backend = native()
    large = 2**75
    text = "L M1;P " + "0 1 " * 20000 + f"{large} {-large};E"
    commands, warnings = backend.cif_parse(text)
    assert not warnings and len(commands) == 1
    assert len(commands[0][1]) == 20001
    assert commands[0][1][-1] == (large, -large)


def test_streamed_decode_preserves_header_across_groups_and_no_partial_publication():
    from contour.infrastructure.cif_klayout_reader import load_cif_primitives_klayout
    from contour.infrastructure.cif_primitives import CifPolygon

    text = "( R frame.png );( S 12 16 );L M1;" + "P 1 1 2 1 2 2;" * 2150 + "E"
    groups = []
    raw, warnings = native().cif_parse(text, None, groups.append)
    assert not raw and not warnings and len(groups) >= 3
    assert sum(len(group) for group in groups) == 2152
    result = load_cif_primitives_klayout("memory", text=text)
    assert len(result.primitives) == 2152
    assert result.primitives[-1] == CifPolygon(((1, 1), (2, 1), (2, 2)))


def test_simple_reader_ignores_malformed_lines_and_decodes_box_edges():
    import pytest

    converter = native().cif_simple_records
    from contour.domain import PolygonData

    data = "( R m1.jpg );\n( S 20 10 );\nB 3 5 2 3;\nP 3 2 1 1;\nP 0 0 2 0 1 2 0 0;"
    name, size, items = converter(data, PolygonData, "size required")
    assert (name, size) == ("m1.jpg", (20, 10))
    assert [v.id for v in items] == [1, 2]
    assert items[0].points == [(1, 5), (4, 5), (4, 10), (1, 10)]
    assert items[1].points == [(0, 10), (2, 10), (1, 8)]
    with pytest.raises(ValueError, match="size required"):
        converter("P 0 0 2 0 1 2;", PolygonData, "size required")
