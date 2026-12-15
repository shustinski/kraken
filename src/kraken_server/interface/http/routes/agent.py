"""Agent job inputs, outputs and completion."""

from __future__ import annotations

import re
import tempfile
import logging
from collections.abc import Iterable, Iterator
from time import perf_counter
from typing import Any
from uuid import uuid4

from fastapi import Request

from kraken_server.interface.http.context import HttpContext
from kraken_server.interface.http.prefix import API_PREFIX
from kraken_server.services import ValidationError

_LOGGER = logging.getLogger(__name__)
_OUTPUT_BATCH_LIMIT = 256


def output_batch_items(payload: dict[str, Any], transfer_identity: Any) -> list[tuple[str, str, int, dict[str, Any]]]:
    """Validate one upload batch. Each item is (output_id, sha256, size_bytes, raw)."""
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list) or not items or len(items) > _OUTPUT_BATCH_LIMIT:
        raise ValidationError(f"An output batch must contain 1 to {_OUTPUT_BATCH_LIMIT} results")
    parsed: list[tuple[str, str, int, dict[str, Any]]] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValidationError("Each output batch item must be an object")
        output_id = str(item.get("output_id", "")).strip()
        if not output_id or len(output_id) > 200 or "/" in output_id or "\\" in output_id:
            raise ValidationError("A valid output id is required")
        if output_id in seen:
            raise ValidationError("An output batch contains a repeated output id")
        seen.add(output_id)
        digest, size_bytes = transfer_identity(item)
        parsed.append((output_id, digest, size_bytes, item))
    return parsed


def _profile_input_chunks(
    chunks: Iterable[bytes], *, transfer_id: str, job_id: str, version_id: str, prepare_ms: float
) -> Iterator[bytes]:
    started = perf_counter()
    byte_count = 0
    status = "complete"
    try:
        for chunk in chunks:
            byte_count += len(chunk)
            yield chunk
    except BaseException:
        status = "interrupted"
        raise
    finally:
        _LOGGER.warning(
            "[kraken input transfer] id=%s job=%s version=%s prepare_ms=%.1f stream_ms=%.1f bytes=%d status=%s",
            transfer_id, job_id, version_id, prepare_ms, (perf_counter() - started) * 1000.0, byte_count, status,
        )


def register(ctx: HttpContext) -> None:
    app = ctx.app
    backend = ctx.backend
    blob_gateway = ctx.blob_gateway
    agent_gateway = ctx.agent_gateway
    Depends = ctx.Depends
    HTTPException = ctx.HTTPException
    Header = ctx.Header
    StreamingResponse = ctx.StreamingResponse
    run_in_threadpool = ctx.run_in_threadpool
    agent_identity = ctx.agent_identity
    transfer_identity = ctx.transfer_identity

    @app.get(f"{API_PREFIX}/agent/jobs/{{job_id}}/checkpoint-files/{{digest}}")
    def download_checkpoint_file(job_id: str, digest: str, agent: Any = Depends(agent_identity)) -> Any:
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        reference = agent_gateway.checkpoint_blob(job_id, digest, agent)
        return StreamingResponse(agent_gateway.blobs.iter_bytes(reference), media_type="application/octet-stream")

    def input_metadata(manifest, version_id):
        from kraken_core.analysis_run_protocol import AnalysisPartitionJobManifest
        from kraken_core.plugin_protocol import PluginJobManifestV2
        if isinstance(manifest, AnalysisPartitionJobManifest):
            identifiers = {artifact.artifact_version_id for frame in manifest.frames for artifact in frame.artifacts}
            if version_id not in identifiers:
                raise HTTPException(status_code=403, detail="Artifact is not an input of the leased analysis partition")
            return backend.get_artifact_version(str(manifest.project_id), version_id)
        if isinstance(manifest, PluginJobManifestV2):
            asset = next((item for item in manifest.inputs if item.asset_id == version_id), None)
            if asset is None:
                raise HTTPException(status_code=403, detail="Artifact is not an input of the leased V2 job")
            metadata = backend.get_artifact_version(str(manifest.project_id), version_id)
            if metadata["sha256"] != asset.sha256:
                raise HTTPException(status_code=409, detail="V2 input digest does not match immutable metadata")
            return metadata
        if version_id in {str(item.artifact_version_id) for item in manifest.inputs}:
            return backend.get_artifact_version(str(manifest.project_id), version_id)
        vector = next((item for item in manifest.parameters.get("vector_inputs", ())
                       if item["artifact_version_id"] == version_id), None)
        if vector is not None:
            metadata = backend.get_artifact_version(str(manifest.project_id), version_id)
            if metadata["sha256"] != vector["sha256"] or metadata["media_type"] != "application/x-cif":
                raise HTTPException(status_code=409, detail="CIF input does not match its pinned version")
            return metadata
        if str(manifest.parameters.get("model_version_id", "")) != version_id:
            raise HTTPException(status_code=403, detail="Artifact is not an input of the leased job")
        from kraken_server.model_inputs import model_input_metadata
        from kraken_manager.application.errors import ConflictError as ModelInputConflict
        try:
            return model_input_metadata(backend, manifest)
        except (ValueError, ModelInputConflict) as exc:
            raise HTTPException(status_code=403, detail="Model artifact does not match the leased input") from exc

    @app.get(f"{API_PREFIX}/agent/jobs/{{job_id}}/inputs/{{version_id}}")
    def agent_job_input(
        job_id: str,
        version_id: str,
        request: Request,
        agent: Any = Depends(agent_identity),
        profile_input: str | None = Header(default=None, alias="X-Kraken-Profile-Input"),
    ) -> Any:
        started = perf_counter() if profile_input == "1" else 0.0
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        manifest_started = perf_counter() if profile_input == "1" else 0.0
        manifest = agent_gateway.manifest(job_id, agent)
        metadata_started = perf_counter() if profile_input == "1" else 0.0
        metadata = input_metadata(manifest, version_id)
        stream_started = perf_counter() if profile_input == "1" else 0.0
        chunks = backend.iter_artifact_bytes(str(manifest.project_id), version_id)
        headers = {"X-Kraken-Filename": str(metadata.get("filename", version_id))}
        if profile_input == "1":
            transfer_id = uuid4().hex
            prepare_ms = (perf_counter() - started) * 1000.0
            headers["X-Kraken-Transfer-Id"] = transfer_id
            headers["X-Kraken-Input-Prepare-Ms"] = f"{prepare_ms:.1f}"
            auth_ms = getattr(request.state, "kraken_input_auth_ms", None)
            if auth_ms is not None:
                headers["X-Kraken-Input-Auth-Ms"] = f"{auth_ms:.1f}"
            headers["X-Kraken-Input-Manifest-Ms"] = f"{(metadata_started - manifest_started) * 1000.0:.1f}"
            headers["X-Kraken-Input-Metadata-Ms"] = f"{(stream_started - metadata_started) * 1000.0:.1f}"
            headers["X-Kraken-Input-Stream-Setup-Ms"] = f"{(perf_counter() - stream_started) * 1000.0:.1f}"
            chunks = _profile_input_chunks(
                chunks, transfer_id=transfer_id, job_id=job_id, version_id=version_id, prepare_ms=prepare_ms
            )
        return StreamingResponse(
            chunks,
            media_type=str(metadata.get("media_type", "application/octet-stream")),
            headers=headers,
        )

    @app.get(f"{API_PREFIX}/agent/jobs/{{job_id}}/inputs/{{version_id}}/download-ticket")
    def agent_job_input_ticket(
        job_id: str,
        version_id: str,
        agent: Any = Depends(agent_identity),
    ) -> dict[str, Any]:
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        manifest = agent_gateway.manifest(job_id, agent)
        metadata = input_metadata(manifest, version_id)
        media_type = str(metadata.get("media_type", "application/octet-stream"))
        if blob_gateway is None:
            return {"mode": "proxy", "media_type": media_type}
        stored_blob = metadata.get("blob")
        if not isinstance(stored_blob, dict):
            raise ValidationError("Agent input does not have managed bytes")
        ticket = blob_gateway.ticket(
            "download",
            str(stored_blob.get("sha256", "")),
            int(stored_blob.get("size_bytes", -1)),
            context={"agent": agent.token_id, "claim": agent.lease_claim, "job": job_id, "version": version_id,
                     "project": str(manifest.project_id)},
        )
        return {**ticket, "media_type": media_type}

    @app.post(f"{API_PREFIX}/agent/jobs/{{job_id}}/publications")
    def publish_agent_result(
        job_id: str,
        payload: dict[str, Any],
        agent: Any = Depends(agent_identity),
    ) -> dict[str, Any]:
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        return {"accepted": agent_gateway.publish(job_id, agent, payload)}

    @app.post(f"{API_PREFIX}/agent/jobs/{{job_id}}/outputs/{{output_id}}")
    async def upload_agent_output(
        job_id: str,
        output_id: str,
        request: Request,
        sha256: str,
        content_length: int | None = Header(default=None, alias="Content-Length"),
        agent: Any = Depends(agent_identity),
    ) -> dict[str, Any]:
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        if re.fullmatch(r"[0-9a-fA-F]{64}", sha256) is None:
            raise ValidationError("A valid SHA-256 digest is required")
        sha256 = sha256.lower()
        received = 0
        with tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024) as staged:
            async for chunk in request.stream():
                received += len(chunk)
                staged.write(chunk)
            if content_length is None or received != content_length:
                raise ValidationError("Content-Length is required and must match the uploaded blob size")
            staged.seek(0)

            def chunks() -> Any:
                while True:
                    chunk = staged.read(1024 * 1024)
                    if not chunk:
                        return
                    yield chunk

            return await run_in_threadpool(
                agent_gateway.upload_output,
                job_id,
                output_id,
                agent,
                chunks(),
                expected_sha256=sha256,
            )

    @app.post(f"{API_PREFIX}/agent/jobs/{{job_id}}/outputs/{{output_id}}/upload-ticket")
    def agent_output_upload_ticket(
        job_id: str,
        output_id: str,
        payload: dict[str, Any],
        agent: Any = Depends(agent_identity),
    ) -> dict[str, Any]:
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        if blob_gateway is None:
            return {"mode": "proxy"}
        manifest = agent_gateway.manifest(job_id, agent)
        digest, size_bytes = transfer_identity(payload)
        return blob_gateway.ticket(
            "upload",
            digest,
            size_bytes,
            context={"agent": agent.token_id, "claim": agent.lease_claim, "job": job_id, "output": output_id,
                     "project": str(manifest.project_id)},
        )

    @app.post(f"{API_PREFIX}/agent/jobs/{{job_id}}/outputs/{{output_id}}/upload-complete")
    def complete_agent_output_upload(
        job_id: str,
        output_id: str,
        payload: dict[str, Any],
        agent: Any = Depends(agent_identity),
    ) -> dict[str, Any]:
        if agent_gateway is None or blob_gateway is None:
            raise HTTPException(status_code=503, detail="Blob Gateway is not configured")
        try:
            claims = blob_gateway.signer.verify(str(payload.get("upload_token", "")), operation="upload")
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        digest, size_bytes = transfer_identity(payload)
        manifest = agent_gateway.manifest(job_id, agent)
        expected_context = {"agent": agent.token_id, "claim": agent.lease_claim, "job": job_id, "output": output_id,
                            "project": str(manifest.project_id)}
        if claims.get("digest") != digest or claims.get("size") != size_bytes or claims.get("ctx") != expected_context:
            raise HTTPException(status_code=401, detail="Blob Gateway ticket does not match Agent output")
        return agent_gateway.register_output(
            job_id,
            output_id,
            agent,
            expected_sha256=digest,
            expected_size=size_bytes,
        )

    @app.post(f"{API_PREFIX}/agent/jobs/{{job_id}}/output-upload-batches")
    def agent_output_upload_batch(
        job_id: str,
        payload: dict[str, Any],
        agent: Any = Depends(agent_identity),
    ) -> dict[str, Any]:
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        items = output_batch_items(payload, transfer_identity)
        if blob_gateway is None:
            return {"mode": "proxy"}
        manifest = agent_gateway.manifest(job_id, agent)
        project_id = str(manifest.project_id)
        tickets = []
        for output_id, digest, size_bytes, _item in items:
            ticket = blob_gateway.ticket(
                "upload",
                digest,
                size_bytes,
                context={
                    "agent": agent.token_id,
                    "claim": agent.lease_claim,
                    "job": job_id,
                    "output": output_id,
                    "project": project_id,
                },
            )
            if ticket.get("mode") != "gateway":
                # A blob gateway may decline to accelerate uploads and relay them through the
                # server instead. Negotiate a proxy batch then; the agent has no gateway URL/token.
                return {"mode": "proxy"}
            tickets.append({"output_id": output_id, **ticket})
        return {"mode": "gateway", "items": tickets}

    @app.post(f"{API_PREFIX}/agent/jobs/{{job_id}}/output-upload-batches/complete")
    def complete_agent_output_upload_batch(
        job_id: str,
        payload: dict[str, Any],
        agent: Any = Depends(agent_identity),
    ) -> dict[str, Any]:
        if agent_gateway is None or blob_gateway is None:
            raise HTTPException(status_code=503, detail="Blob Gateway is not configured")
        items = output_batch_items(payload, transfer_identity)
        manifest = agent_gateway.manifest(job_id, agent)
        project_id = str(manifest.project_id)
        staged: list[tuple[str, str, int]] = []
        for output_id, digest, size_bytes, item in items:
            try:
                claims = blob_gateway.signer.verify(str(item.get("upload_token", "")), operation="upload")
            except ValueError as exc:
                raise HTTPException(status_code=401, detail=str(exc)) from exc
            expected_context = {
                "agent": agent.token_id,
                "claim": agent.lease_claim,
                "job": job_id,
                "output": output_id,
                "project": project_id,
            }
            if claims.get("digest") != digest or claims.get("size") != size_bytes or claims.get("ctx") != expected_context:
                raise HTTPException(status_code=401, detail="Blob Gateway ticket does not match Agent output")
            staged.append((output_id, digest, size_bytes))
        return agent_gateway.register_outputs(job_id, agent, staged)

    @app.post(f"{API_PREFIX}/agent/jobs/{{job_id}}/complete")
    def complete_agent_job(
        job_id: str,
        agent: Any = Depends(agent_identity),
    ) -> dict[str, Any]:
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        from kraken_core.analysis_run_protocol import AnalysisPartitionJobManifest
        from kraken_core.plugin_protocol import PluginJobManifestV2
        manifest = agent_gateway.manifest(job_id, agent)
        native_analysis = isinstance(manifest, AnalysisPartitionJobManifest)
        native_stitch = isinstance(manifest, PluginJobManifestV2) and manifest.operation == "layer.stitch.v1"
        imported = agent_gateway.finish(
            job_id, agent, failed=False,
            import_result=lambda: (backend.import_analysis_result(job_id, agent) if native_analysis
                                   else backend.import_stitch_agent_result(job_id, agent) if native_stitch
                                   else backend.import_agent_result(job_id, agent)),
        )
        return {"state": "completed", "imported": imported}

    @app.post(f"{API_PREFIX}/agent/jobs/{{job_id}}/fail")
    def fail_agent_job(
        job_id: str,
        payload: dict[str, Any],
        agent: Any = Depends(agent_identity),
    ) -> dict[str, Any]:
        if agent_gateway is None:
            raise HTTPException(status_code=503, detail="Server agent queue is not configured")
        error = str(payload.get("error", ""))
        from kraken_core.analysis_run_protocol import AnalysisPartitionJobManifest
        from kraken_core.plugin_protocol import PluginJobManifestV2
        manifest = agent_gateway.manifest(job_id, agent)
        native_analysis = isinstance(manifest, AnalysisPartitionJobManifest)
        native_stitch = isinstance(manifest, PluginJobManifestV2) and manifest.operation == "layer.stitch.v1"
        only_if_unpublished = payload.get("only_if_unpublished", False)
        if type(only_if_unpublished) is not bool:
            raise ValidationError("only_if_unpublished must be a boolean")
        failed = agent_gateway.finish(
            job_id, agent, failed=True, error=error,
            **({"only_if_unpublished": True} if only_if_unpublished else {}),
            import_result=lambda: (backend.fail_analysis_job(job_id, error) if native_analysis
                                   else backend.fail_stitch_agent_job(job_id, error) if native_stitch
                                   else backend.fail_agent_job(job_id, error)),
        )
        return {"state": "failed", "imported": failed}
