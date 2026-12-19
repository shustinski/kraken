from shapely import box

from contour._native import backend
from contour.topology_trace import TraceIndex, TraceObject


def test_native_trace_index_overlay_and_lazy_pause():
    assert hasattr(backend, "trace_index_init")
    objects = [TraceObject(("M1", "f", i), box(i, 0, i + 1, 1)) for i in range(100)]
    index = TraceIndex(objects)
    session = index.start(("M1", "f", 0))
    paused = session.advance(5)
    assert len(paused.keys) == 5 and not paused.complete
    done = session.advance(200)
    assert len(done.keys) == 100 and done.complete
    overlay = index.with_patch(removed=[("M1", "f", 2)], added=[TraceObject(("M1", "f", 200), box(200, 0, 201, 1))])
    assert overlay._lookup(("M1", "f", 2)) is None
    assert ("M1", "f", 2) in index.objects and ("M1", "f", 2) not in overlay.objects
    assert len(overlay.query("M1", box(0, 0, 100, 1))) == 99
