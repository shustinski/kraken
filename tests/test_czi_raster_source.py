"""Real CZI format regressions using ZEISS's public simulated-camera files."""

from pathlib import Path

import pytest

# CZI parsing needs the optional "czi" extra (czifile); skip cleanly when it is not installed.
pytest.importorskip("czifile")

from kraken_core.raster.czi import CziRasterSource


FIXTURES = Path(__file__).parent / "fixtures" / "czi"


def test_czi_roi_preserves_coordinates_channels_and_uint16() -> None:
    with CziRasterSource(FIXTURES / "S=1_CH=2.czi") as source:
        scene = source.scenes[0]
        assert scene.bounds == (494872, 354872, 256, 256)
        assert scene.dtype == "uint16"
        assert scene.dimensions["C"] == (0, 2)
        assert scene.pixel_size_um == pytest.approx((0.1, 0.1))
        first = source.read_roi(0, (494872, 354872, 8, 8), plane={"C": 0})
        second = source.read_roi(0, (494872, 354872, 8, 8), plane={"C": 1})
        assert first.shape == second.shape == (8, 8)
        assert first.dtype.name == second.dtype.name == "uint16"
        assert (int(first[0, 0]), int(first[3, 4]), int(first.sum())) == (15848, 15944, 975938)
        assert (int(second[0, 0]), int(second[3, 4]), int(second.sum())) == (14281, 16383, 981515)
    with pytest.raises(RuntimeError, match="closed"):
        source.read_roi(0, (494872, 354872, 8, 8), plane={"C": 0})


def test_czi_mosaic_scene_roi_and_pyramid_level() -> None:
    with CziRasterSource(FIXTURES / "S=2_2x2_CH=1.czi") as source:
        assert len(source.scenes) == 2
        assert source.scenes[0].bounds == (134757, 174757, 486, 486)
        assert source.scenes[1].bounds == (224757, 174757, 486, 486)
        assert source.scenes[0].levels == 2
        original = source.read_roi(0, (134757, 174757, 32, 32))
        reduced = source.read_roi(0, (134757, 174757, 32, 32), level=1)
        assert original.shape == (32, 32)
        assert reduced.shape == (16, 16)
        assert int(original[0, 0]) == 2543
        assert int(source.read_roi(1, (224757, 174757, 8, 8))[0, 0]) == 4008
        with pytest.raises(ValueError, match="outside"):
            source.read_roi(0, (0, 0, 8, 8))


def test_czi_roi_budget_and_cancellation() -> None:
    from kraken_core.frame_matrix.ports import CancellationFlag

    with CziRasterSource(FIXTURES / "S=1_CH=2.czi", max_roi_bytes=128) as source:
        with pytest.raises(ValueError, match="allocation limit"):
            source.read_roi(0, (494872, 354872, 16, 16), plane={"C": 0})
        cancelled = CancellationFlag()
        cancelled.cancel()
        with pytest.raises(InterruptedError, match="cancelled"):
            source.read_roi(0, (494872, 354872, 4, 4), plane={"C": 0}, cancellation=cancelled)


def test_corrupt_czi_is_rejected(tmp_path) -> None:
    from czifile import CziFileError

    path = tmp_path / "damaged.czi"
    path.write_bytes(b"not a CZI document")
    with pytest.raises(CziFileError, match="not a CZI"):
        CziRasterSource(path)
