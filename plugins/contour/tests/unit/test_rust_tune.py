from contour._native import backend
from contour.domain import PolygonData


def test_native_tune_roi_shift_and_blocks_preserve_bounds():
    polygon = PolygonData(id=1, points=[(20, 30), (40, 30), (40, 50)], bbox=(20, 30, 21, 21), area=200, perimeter=60)
    assert backend.tune_roi([polygon], (80, 90)) == (8, 18, 45, 45)
    shifted = backend.tune_shift([polygon], -8, -18)
    assert shifted[0].bbox == (12, 12, 21, 21)
    assert shifted[0].points == [(12, 12), (32, 12), (32, 32)]
    assert polygon.bbox == (20, 30, 21, 21)
    assert backend.tune_blocks((2, 2)) == [3]
    assert backend.tune_blocks((20, 60)) == [11]
    assert backend.tune_blocks((40, 60)) == [11, 21, 31]
