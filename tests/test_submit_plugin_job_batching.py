"""Full-layer submissions resolve frame versions in batches, never per frame.

A 4000-frame vectorize used to issue thousands of single-row queries inside
POST /jobs and exceeded the Hub's 30-second HTTP timeout ("timed out").
"""

import pytest

from kraken_manager.domain.artifacts import deterministic_frame_series_id
from kraken_server.services import CommandContext
from test_server_workspace_inputs_parts.desktop_job import _desktop_job


def _submit(server, session, project, layer, target, coordinates, key):
    return server.submit_plugin_job(
        str(project.id),
        {
            "layer_id": str(layer.id),
            "source_representation_id": str(target.source_image_representation_id),
            "target_representation_id": str(target.id),
            "coordinates": [list(item) for item in coordinates],
            "capability": "frames.vectorize.v1",
            "parameters": {"execution_host": "desktop"},
        },
        CommandContext(str(session.principal.id), key, None),
    )


def test_vectorize_submit_resolves_frame_versions_in_one_batch(tmp_path, monkeypatch):
    server, _local, session, project, layer, target, _gateway, _job = _desktop_job(
        tmp_path, "frames.vectorize.v1"
    )
    single_calls: list[str] = []
    batch_calls: list[tuple[str, ...]] = []
    projections = server.projections
    original_single = projections.get_active_artifact_version
    original_batch = projections.list_active_artifact_versions

    def spy_single(series_id, **kwargs):
        single_calls.append(str(series_id))
        return original_single(series_id, **kwargs)

    def spy_batch(series_ids):
        identifiers = tuple(str(item) for item in series_ids)
        batch_calls.append(identifiers)
        return original_batch(identifiers)

    monkeypatch.setattr(projections, "get_active_artifact_version", spy_single)
    monkeypatch.setattr(projections, "list_active_artifact_versions", spy_batch)

    _submit(server, session, project, layer, target, [[1, 1], [1, 2]], "batched-submit")

    expected = {
        str(deterministic_frame_series_id(target.source_image_representation_id, project.frame_id_at(x, y)))
        for x, y in ((1, 1), (1, 2))
    }
    assert single_calls == []
    assert batch_calls and set(batch_calls[0]) == expected


def test_vectorize_submit_still_reports_missing_frames(tmp_path):
    server, _local, session, project, layer, target, _gateway, _job = _desktop_job(
        tmp_path, "frames.vectorize.v1"
    )
    with pytest.raises((ValueError, RuntimeError), match="[Mm]issing input artifact"):
        _submit(server, session, project, layer, target, [[1, 1], [1, 3]], "missing-frame")
