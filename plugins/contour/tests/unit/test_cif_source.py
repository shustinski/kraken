"""Tests for streamed CIF loading: text parsing parity and the RAM polygon cache."""

from __future__ import annotations

import io
from contextlib import contextmanager
from pathlib import Path

import pytest

from contour.infrastructure.cif_source import AssetCifLoader
from contour.serializers_parts.load_polygons_cif import load_polygons_cif, load_polygons_cif_text

# A real CIF grammar sample (size comment + cell + layer + polygon) that exercises
# the production reader, not just the simplified fallback parser.
CIF_TEXT = "( S 100 100 );\nDS 1 1 1;\nL MYLAYER;\nP 0 0 30 0 30 30 0 30;\nDF;\nE\n"


def test_load_polygons_cif_text_matches_file_parse(tmp_path):
    cif_path = tmp_path / "label.cif"
    cif_path.write_text(CIF_TEXT, encoding="utf-8")
    from_disk = load_polygons_cif(cif_path)
    from_text = load_polygons_cif_text(CIF_TEXT, name="label.cif")

    disk_name, disk_size, disk_polygons = from_disk
    text_name, text_size, text_polygons = from_text
    assert text_name == disk_name
    assert text_size == disk_size
    assert len(text_polygons) == len(disk_polygons)
    assert len(text_polygons) >= 1
    assert [list(p.points) for p in text_polygons] == [list(p.points) for p in disk_polygons]


class _FakeSource:
    """Minimal AssetSource that counts how often each label is opened."""

    def __init__(self, blobs: dict[str, bytes]) -> None:
        self._blobs = blobs
        self.opens: dict[str, int] = {}

    @contextmanager
    def open(self, relative_path: str):
        self.opens[relative_path] = self.opens.get(relative_path, 0) + 1
        yield io.BytesIO(self._blobs[relative_path])


def _loader(tmp_path, blobs, **kwargs):
    return AssetCifLoader(_FakeSource(blobs), tmp_path, **kwargs)


def _label_path(tmp_path, stem):
    return str(tmp_path / "labels" / f"{stem}.cif")


def test_stream_loads_parses_and_caches_parsed_polygons(tmp_path):
    blobs = {"labels/f1.cif": CIF_TEXT.encode("utf-8")}
    loader = _loader(tmp_path, blobs)

    name, size, polygons = loader(_label_path(tmp_path, "f1"))
    assert len(polygons) >= 1
    assert loader.source.opens["labels/f1.cif"] == 1

    # A second visit is served from RAM and never re-fetches over HTTP.
    _, _, cached = loader(_label_path(tmp_path, "f1"))
    assert loader.source.opens["labels/f1.cif"] == 1
    assert [list(p.points) for p in cached] == [list(p.points) for p in polygons]


def test_cache_returns_clones_isolated_from_mutations(tmp_path):
    blobs = {"labels/f1.cif": CIF_TEXT.encode("utf-8")}
    loader = _loader(tmp_path, blobs)
    path = _label_path(tmp_path, "f1")

    _, _, first = loader(path)
    first[0].points = [(999, 999)]  # editor-style mutation
    _, _, second = loader(path)

    assert (999, 999) not in [tuple(point) for point in second[0].points]


def test_cache_evicts_oldest_by_byte_bound(tmp_path):
    blobs = {
        "labels/f1.cif": CIF_TEXT.encode("utf-8"),
        "labels/f2.cif": (CIF_TEXT + "P 5 5 6 5 6 6 5 6;\n").encode("utf-8"),
    }
    # Bound smaller than the combined payload so the first label is evicted.
    loader = _loader(tmp_path, blobs, max_bytes=2)

    loader(_label_path(tmp_path, "f1"))
    loader(_label_path(tmp_path, "f2"))
    assert len(loader._cache) == 1

    # f1 was evicted, so visiting it again triggers a fresh fetch.
    loader(_label_path(tmp_path, "f1"))
    assert loader.source.opens["labels/f1.cif"] == 2


def test_invalidate_drops_entry(tmp_path):
    blobs = {"labels/f1.cif": CIF_TEXT.encode("utf-8")}
    loader = _loader(tmp_path, blobs)
    path = _label_path(tmp_path, "f1")

    loader(path)
    loader.invalidate(path)
    loader(path)
    assert loader.source.opens["labels/f1.cif"] == 2


def test_open_failure_does_not_poison_cache(tmp_path):
    class _BrokenSource:
        @contextmanager
        def open(self, relative_path):
            raise OSError("network down")
            yield  # pragma: no cover

    loader = AssetCifLoader(_BrokenSource(), tmp_path)
    with pytest.raises(OSError):
        loader(_label_path(tmp_path, "f1"))
    assert len(loader._cache) == 0


def test_headless_dataset_prepare_streams_cif_without_staging(tmp_path, monkeypatch):
    # A server-streamed prepare job run by the headless worker must stream both
    # the image and its CIF label and write only the produced dataset to disk.
    import hashlib
    import io

    from contour import worker
    from contour.kraken_bridge import ContourKrakenSession
    from kraken_core.plugin_protocol import PluginFrameInput, PluginJobManifest

    digest = lambda payload: hashlib.sha256(payload).hexdigest()  # noqa: E731
    image = b"\x89PNG fake image payload"
    cif = CIF_TEXT.encode("utf-8")
    manifest = PluginJobManifest(
        job_id="job-dataset-stream",
        operation="frames.dataset.prepare.v1",
        project_id="p",
        layer_id="l",
        actor_id="a",
        target_representation_id="r",
        inputs=(PluginFrameInput("frame-1", 1, 1, "img-v", digest(image), "image/png", "frames/f1.png"),),
        parameters={
            "input_transport": "server",
            "server_url": "http://server",
            "vector_inputs": [
                {
                    "frame_id": "frame-1",
                    "artifact_version_id": "cif-v",
                    "sha256": digest(cif),
                    "relative_path": "frames/f1.cif",
                }
            ],
        },
    )
    (tmp_path / "job.json").write_text(manifest.to_json(), encoding="utf-8")
    blobs = {"img-v": image, "cif-v": cif}

    def open_response(request, *, timeout):
        for version, payload in blobs.items():
            if version in request.full_url:
                return io.BytesIO(payload)
        raise AssertionError(f"unexpected request: {request.full_url}")

    monkeypatch.setattr("urllib.request.urlopen", open_response)
    monkeypatch.setenv("KRAKEN_ASSET_TOKEN", "secret")

    session = ContourKrakenSession.load(
        job_manifest=tmp_path / "job.json",
        result_manifest=tmp_path / "result.json",
        staging_root=tmp_path,
    )
    worker._write_dataset_samples(session)

    assert (tmp_path / "outputs" / "cif" / "f1.cif").read_bytes() == cif
    assert (tmp_path / "outputs" / "images" / "f1.png").read_bytes() == image
    # Nothing was downloaded outside the produced dataset.
    assert not (tmp_path / "frames").exists()
