from __future__ import annotations

import pytest
from kraken_core.asset_source import AssetDownloadProfile

from contour.application.processing import (
    BatchFrameTiming,
    BatchImageMetadata,
    ContourExtractionSettings,
    DisplaySettings,
    SaveOptions,
)
from contour.batch_processor import BatchRecognitionProfile
from contour.batch_worker import BatchChunkRequest, BatchChunkResult, process_batch_chunk

pytestmark = pytest.mark.fast


def _frame(index: int, *, error: str | None = None) -> BatchImageMetadata:
    return BatchImageMetadata(
        image_path=f"{index}.png",
        timing=BatchFrameTiming(total_frame_ms=20.0, image_loading_ms=4.0, contour_extraction_ms=12.0, saving_ms=3.0),
        error=error,
    )


def test_reports_each_fifty_completed_frames_and_last_partial_group() -> None:
    profile = BatchRecognitionProfile(group_size=50, started_at=10.0)
    reports = []
    for index in range(1, 106):
        chunk = BatchChunkResult(
            chunk_id=index,
            metadata=[_frame(index, error="failed" if index == 52 else None)],
            function_stats=[(("loader.py", 12, "read_image"), 1, 1, 0.002, 0.004)],
        )
        report = profile.add_chunk(chunk, now=10 + index / 10)
        if report is not None:
            reports.append(report)
    reports.append(profile.finish(now=21.0))

    assert len(reports) == 3
    assert "frames=1-50" in reports[0]
    assert "frames=51-100" in reports[1]
    assert "errors=1" in reports[1]
    assert "frames=101-105" in reports[2]
    assert "avg_frame_ms=20.0" in reports[0]
    assert "avg_contour_ms=12.0" in reports[0]
    assert "avg_load_ms=4.0" in reports[0]
    assert "max_load_ms=4.0" in reports[0]
    assert "slowest_load_image='1.png'" in reports[0]
    assert "throughput_fps=10.00" in reports[0]
    assert "100.0         200.0 loader.py:12(read_image)" in reports[0]
    assert profile.finish(now=22.0) is None


def test_function_statistics_follow_complete_chunks() -> None:
    profile = BatchRecognitionProfile(group_size=50, started_at=1.0)
    first = BatchChunkResult(chunk_id=1, metadata=[_frame(index) for index in range(32)])
    second = BatchChunkResult(chunk_id=2, metadata=[_frame(index) for index in range(32, 64)])

    assert profile.add_chunk(first, now=2.0) is None
    report = profile.add_chunk(second, now=3.0)

    assert report is not None
    assert "frames=1-64" in report
    assert "count=64" in report


def test_report_shows_network_phases_and_transfer_id() -> None:
    profile = BatchRecognitionProfile(group_size=1, started_at=1.0)
    transfer = AssetDownloadProfile(
        relative_path="inputs/a.jpg",
        transfer_id="request-1",
        headers_ms=100.0,
        body_ms=200.0,
        verify_ms=3.0,
        decode_ms=4.0,
        server_prepare_ms=25.0,
        server_auth_ms=30.0,
        server_manifest_ms=10.0,
        server_metadata_ms=12.0,
        server_stream_setup_ms=1.0,
        bytes_received=4096,
    )
    chunk = BatchChunkResult(chunk_id=1, metadata=[_frame(1)], asset_profiles=[transfer])

    report = profile.add_chunk(chunk, now=2.0)

    assert report is not None
    assert "avg_headers_ms=100.0" in report
    assert "avg_body_ms=200.0" in report
    assert "avg_server_prepare_ms=25.0" in report
    assert "avg_server_auth_ms=30.0" in report
    assert "avg_server_manifest_ms=10.0" in report
    assert "avg_server_metadata_ms=12.0" in report
    assert "avg_server_stream_setup_ms=1.0" in report
    assert "id=request-1" in report
    assert "bytes=4096" in report


def test_worker_returns_function_timings_when_requested(tmp_path) -> None:
    import cv2
    import numpy as np

    image_path = tmp_path / "frame.png"
    assert cv2.imwrite(str(image_path), np.zeros((24, 24, 3), dtype=np.uint8))
    request = BatchChunkRequest(
        chunk_id=1,
        image_paths=(str(image_path),),
        pipeline_config={"steps": []},
        contour_settings=ContourExtractionSettings(min_area=1.0).to_dict(),
        output_directory=None,
        save_options=SaveOptions().to_dict(),
        display_settings=DisplaySettings().to_dict(),
        profile_functions=True,
    )

    result = process_batch_chunk(request)

    assert len(result.metadata) == 1
    assert result.metadata[0].error is None
    assert any("process_image_path" in name for (_path, _line, name), *_stats in result.function_stats), [
        key[2] for key, *_stats in result.function_stats if "process" in key[2]
    ]
