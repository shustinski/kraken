import unittest
from threading import Event

from shapely import Polygon, box

from contour.topology_evidence import ReferenceDifference
from contour.topology_trace import TraceIndex, TraceObject, preview_change


def square(layer, polygon_id, x, y=0, frame="a"):
    return TraceObject((layer, frame, polygon_id), box(x, y, x + 1, y + 1))


class TopologyTraceTests(unittest.TestCase):
    def test_explicit_limit_is_total_and_exact_size_component_is_complete(self):
        chain = [square("M", i, i) for i in range(3)]
        session = TraceIndex(chain).start(chain[0].key)
        first = session.advance(limit=2)
        self.assertFalse(first.complete)
        self.assertEqual(session.advance(limit=2), first)
        final = session.advance(limit=3)
        self.assertTrue(final.complete)
        self.assertEqual(len(final.keys), 3)

    def test_only_explicit_via_pair_and_overlapping_material_connect(self):
        lower = TraceObject(("M1", "a", 1), box(0, 0, 8, 8))
        via = square("V1", 1, 3, 3)
        upper = square("M2", 1, 3, 3)
        wall_contact = square("M2", 3, 0)
        wall_via = square("V1", 3, -1)
        third = square("M3", 1, 3, 3)
        unknown = TraceObject(("V?", "a", 1), via.geometry, is_via=True)
        index = TraceIndex(
            [lower, via, upper, third, wall_contact, wall_via, unknown],
            via_layers={"V1": ("M1", "M2")},
        )
        self.assertEqual(index.start(lower.key).advance().keys, {lower.key, via.key, upper.key})
        self.assertEqual(index.start(unknown.key).advance().keys, {unknown.key})

    def test_frame_ids_and_interior_rings_preserve_isolation(self):
        ring = TraceObject(("M1", "a", 2), Polygon(box(0, 0, 8, 8).exterior.coords, [box(2, 2, 6, 6).exterior.coords]))
        inside = square("M1", 2, 3, 3, frame="b")
        adjacent = square("M1", 2, 8, frame="c")
        index = TraceIndex([ring, inside, adjacent])
        self.assertEqual(index.start(ring.key).advance().keys, {ring.key, adjacent.key})
        self.assertEqual(index.query("M1", inside.geometry), (inside,))
        self.assertEqual(set(index.query("M1", inside.geometry, distance=1)), {inside, ring})

    def test_paused_high_fanout_trace_resumes_and_preserves_cancellation(self):
        seed = TraceObject(("M1", "a", -1), box(0, 0, 2004, 1))
        leaves = [square("M1", i, 2 * i) for i in range(1001)]
        session = TraceIndex([seed, *leaves]).start(seed.key)
        partial = session.advance()
        self.assertEqual(len(partial.keys), 1000)
        self.assertFalse(partial.complete)
        cancel = Event()
        cancel.set()
        stopped = session.advance(cancelled=cancel.is_set)
        self.assertTrue(stopped.cancelled)
        self.assertEqual(stopped.keys, partial.keys)
        full = session.advance()
        self.assertTrue(full.complete)
        self.assertEqual(full.keys, {seed.key, *(leaf.key for leaf in leaves)})

    def test_bridge_cut_preserves_alternate_route_and_original_index(self):
        left, right = square("M", 1, 0), square("M", 2, 5)
        bridge = TraceObject(("M", "a", 3), box(1, 0, 5, 1))
        bypass = TraceObject(("M", "a", 4), box(0, 1, 6, 2))
        pieces = [
            TraceObject(("M", "a", k), geom)
            for k, geom in enumerate(bridge.geometry.difference(box(2, -1, 4, 2)).geoms, 10)
        ]
        index = TraceIndex([left, right, bridge, bypass])
        cut = index.with_patch(removed=[bridge.key], added=pieces)
        self.assertIn(right.key, cut.start(left.key).advance().keys)
        open_cut = cut.with_patch(removed=[bypass.key])
        self.assertNotIn(right.key, open_cut.start(left.key).advance().keys)
        self.assertEqual(set(index.objects), {left.key, right.key, bridge.key, bypass.key})

    def test_same_id_via_move_replaces_original_location_only_in_preview(self):
        a = square("A", 0, 0)
        b = square("B", 0, 4)
        via = square("V", 0, 0)
        moved = square("V", 0, 4)
        index = TraceIndex([a, b, via], via_layers={"V": ("A", "B")})
        preview = index.with_patch(removed=[via.key], added=[moved])
        self.assertEqual(preview.start(via.key).advance().keys, {via.key, b.key})
        self.assertEqual(index.start(via.key).advance().keys, {via.key, a.key})

    def test_preview_gap_and_partial_result(self):
        left, right = square("M", 1, 0), square("M", 2, 2)
        index = TraceIndex([left, right])
        gap = ReferenceDifference("collinear_gap", "M", box(1, 0, 2, 1), (1, 2))
        self.assertIn("1 → 2", preview_change(index, "a", gap))
        self.assertIn("достигнут лимит", preview_change(index, "a", gap, limit=1))
        self.assertEqual(index.start(left.key).advance().keys, {left.key})

    def test_preview_bridge_cut_counts_both_sides_even_with_one_source_id(self):
        bridge = TraceObject(("M", "a", 0), box(0, 0, 5, 1))
        cut = ReferenceDifference("narrow_bridge", "M", box(2, -1, 3, 2), (0,))
        self.assertIn("2 → 1", preview_change(TraceIndex([bridge]), "a", cut))
        bypass = TraceObject(("M", "a", 1), box(0, 1, 5, 3))
        self.assertIn("2 → 2", preview_change(TraceIndex([bridge, bypass]), "a", cut))

    def test_preview_via_move_reports_gained_and_lost_metal_contacts(self):
        a = TraceObject(("A", "a", 1), box(0, 0, 5, 1))
        left, right = square("B", 1, 0), square("B", 2, 4)
        via = square("V", 1, 0)
        index = TraceIndex([a, left, right, via], via_layers={"V": ("A", "B")})
        moved = ReferenceDifference("shifted_via", "V", right.geometry, (1,))
        self.assertIn("+1 / −1", preview_change(index, "a", moved))
        missing_pair = TraceIndex([a, left, right, via])
        self.assertIn("пара слоёв", preview_change(missing_pair, "a", moved))
