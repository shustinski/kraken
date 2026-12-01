from __future__ import annotations

import logging
from types import SimpleNamespace
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from kraken_manager.domain.selection import FrameSelectionV1
from kraken_manager.domain.workflows import PluginInputV1, PluginJobManifestV1
from kraken_server.interface.http.routes.agent import _profile_input_chunks, register


def test_profiled_input_stream_counts_bytes_and_logs_completion(caplog) -> None:
    with caplog.at_level(logging.INFO, logger="kraken_server.interface.http.routes.agent"):
        assert (
            b"".join(
                _profile_input_chunks(
                    [b"abc", b"de"], transfer_id="id-1", job_id="job-1", version_id="v-1", prepare_ms=2.5
                )
            )
            == b"abcde"
        )

    assert "id=id-1" in caplog.text
    assert "prepare_ms=2.5" in caplog.text
    assert "bytes=5" in caplog.text
    assert "status=complete" in caplog.text


def test_profiled_input_route_correlates_headers_and_server_log(caplog) -> None:
    version_id = str(uuid4())
    job_id = str(uuid4())
    manifest = PluginJobManifestV1(
        job_id=job_id,
        project_id=str(uuid4()),
        layer_id=str(uuid4()),
        target_representation_id=str(uuid4()),
        selection=FrameSelectionV1.rectangle(1, 1, 1, 1),
        actor_principal_id=str(uuid4()),
        capability="frames.vectorize.v1",
        inputs=(PluginInputV1(str(uuid4()), version_id, "a" * 64, "inputs/1.png"),),
        parameters={},
    )

    class Backend:
        def get_artifact_version(self, project_id, requested_version):
            assert requested_version == version_id
            return {"filename": "1.png", "media_type": "image/png"}

        def iter_artifact_bytes(self, project_id, requested_version):
            assert requested_version == version_id
            yield b"image"
            yield b" bytes"

    app = FastAPI()

    def agent_identity(request: Request):
        request.state.kraken_input_auth_ms = 12.5
        return object()

    register(
        SimpleNamespace(
            app=app,
            backend=Backend(),
            blob_gateway=None,
            agent_gateway=SimpleNamespace(manifest=lambda *_args: manifest),
            Depends=Depends,
            HTTPException=HTTPException,
            Header=Header,
            StreamingResponse=StreamingResponse,
            run_in_threadpool=run_in_threadpool,
            agent_identity=agent_identity,
            transfer_identity=lambda value: value,
        )
    )
    with caplog.at_level(logging.WARNING, logger="kraken_server.interface.http.routes.agent"):
        response = TestClient(app).get(
            f"/api/v1/agent/jobs/{job_id}/inputs/{version_id}",
            headers={"X-Kraken-Profile-Input": "1"},
        )

    assert response.status_code == 200
    assert response.content == b"image bytes"
    transfer_id = response.headers["X-Kraken-Transfer-Id"]
    assert len(transfer_id) == 32
    assert float(response.headers["X-Kraken-Input-Prepare-Ms"]) >= 0
    assert float(response.headers["X-Kraken-Input-Auth-Ms"]) == 12.5
    assert float(response.headers["X-Kraken-Input-Manifest-Ms"]) >= 0
    assert float(response.headers["X-Kraken-Input-Metadata-Ms"]) >= 0
    assert float(response.headers["X-Kraken-Input-Stream-Setup-Ms"]) >= 0
    assert f"id={transfer_id}" in caplog.text
    assert "bytes=11" in caplog.text
