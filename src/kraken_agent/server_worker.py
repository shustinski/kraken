"""Polling worker for the authenticated Kraken Server agent protocol."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
import json
import logging
import mimetypes
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from urllib.parse import unquote, urlparse
from pathlib import Path
from datetime import UTC, datetime
from time import monotonic
from typing import Any

from kraken_core.analysis_run_protocol import ANALYSIS_PARTITION_JOB_SCHEMA
from kraken_core.model_input import PinnedModelInput
from kraken_core.safe_files import (
    contained_path,
    make_contained_directories,
    open_exclusive_write,
    open_regular_read,
)
from kraken_core.plugin_protocol import (
    PLUGIN_JOB_SCHEMA,
    PLUGIN_JOB_SCHEMA_V2,
    PluginFrameInput,
    PluginJobManifest,
)
from kraken_manager.domain.project import FrameCoordinate
from kraken_manager.domain.workflows import PluginJobManifestV1
from kraken_manager.infrastructure.filesystem._codec import decode_model, encode_model
from kraken_manager.infrastructure.filesystem.locking import ProjectLockTimeout, kernel_file_gate

from .agent_http import request_json, retryable_transport_error, validate_server_url
from .jobs import DurableJobStore, StagingWorkspace
from .runner import PluginRegistry, SubprocessPluginRunner

LOGGER = logging.getLogger(__name__)
_OUTPUT_UPLOAD_BATCH = 64
_OUTPUT_UPLOAD_PARALLEL = 8

# Human-readable processing stages shown in the Hub progress dialog while the
# plugin runs. Only headless compute reports frame progress; interactive jobs
# display progress once the plugin starts writing its batch progress file.
_COMPUTE_LABELS = {
    "frames.binary-segment.v1": "Распознавание NeuralImage",
    "frames.binary-segment.v2": "Распознавание NeuralImage",
    "frames.confidence.v1": "Подсчёт уверенности NeuralImage",
    "frames.vectorize.v1": "Векторизация Contour",
    "frames.dataset.prepare.v1": "Подготовка выборки Contour",
    "dataset.model.train.v1": "Обучение модели NeuralImage",
}
_HEADLESS_COMPUTE_OPERATIONS = frozenset(
    {"frames.binary-segment.v1", "frames.binary-segment.v2", "frames.confidence.v1"}
)


@dataclass(frozen=True, slots=True)
class _PendingOutput:
    output_id: str
    sha256: str
    path: Path
    size_bytes: int


class ServerAgentWorker:
    def __init__(
        self,
        *,
        server_url: str,
        token: str,
        data_dir: Path,
        registry: PluginRegistry,
        lease_seconds: int = 60,
        headers: dict[str, str] | None = None,
        compute_host_id: str | None = None,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> None:
        self.server_url = validate_server_url(server_url)
        self.compute_host_id = compute_host_id
        self.progress = progress
        self.token = token
        self.headers = dict(headers or {})
        self.data_dir = data_dir.resolve()
        self.registry = registry
        self.lease_seconds = max(30, min(int(lease_seconds), 300))
        self.store = DurableJobStore(self.data_dir / "server-jobs.sqlite3")
        self.runner = SubprocessPluginRunner(
            self.store, self.data_dir / "staging", registry, environment={"KRAKEN_ASSET_TOKEN": token}
        )
        self._stop = threading.Event()
        self._lease_lock = threading.Lock()

    def stop(self) -> None:
        self._stop.set()
        self.runner.stop()

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None, *, timeout=30) -> dict[str, Any]:
        return request_json(self.server_url, self.token, self.headers, method, path, payload, timeout=timeout)

    def _download(
        self,
        path: str,
        destination: Path,
        *,
        expected_sha256: str,
        staging_root: Path | None = None,
    ) -> str:
        destination = destination.absolute()
        root = staging_root if staging_root is not None else Path(destination.anchor)
        parts = destination.relative_to(root).parts
        if not parts or any(part in {"..", "."} for part in parts):
            raise ValueError("Download target escapes staging")
        make_contained_directories(root, parts[:-1])
        destination = contained_path(root, parts)
        try:
            transfer = self._request("GET", path + "/download-ticket")
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            transfer = {"mode": "proxy"}
        mode = str(transfer.get("mode", "proxy"))
        url = str(transfer["url"]) if mode == "gateway" else self.server_url + path
        token = str(transfer["token"]) if mode == "gateway" else self.token
        request = urllib.request.Request(
            url,
            headers={**({} if mode == "gateway" else self.headers), "Authorization": f"Bearer {token}"},
        )
        digest = hashlib.sha256()
        created_identity: tuple[int, int] | None = None

        def remove_partial() -> None:
            if created_identity is None:
                return
            # A failed exclusive create owns nothing. Also refuse cleanup if a
            # plugin replaced an ancestor or the file after we created it.
            try:
                checked = contained_path(root, parts)
                current = checked.lstat()
                if (current.st_dev, current.st_ino) == created_identity:
                    checked.unlink()
            except OSError, ValueError:
                LOGGER.warning("Could not safely remove partial input %s", destination)

        try:
            with urllib.request.urlopen(request, timeout=60) as response, open_exclusive_write(destination) as output:
                opened = os.fstat(output.fileno())
                created_identity = (opened.st_dev, opened.st_ino)
                contained_path(root, parts)
                media_type = (
                    str(transfer.get("media_type") or response.headers.get_content_type())
                    .split(";", 1)[0]
                    .strip()
                    .lower()
                )
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
                if digest.hexdigest() != expected_sha256:
                    raise ValueError(f"Downloaded input hash mismatch: {destination.name}")
                contained_path(root, parts)
        except Exception:  # noqa: BLE001 - remove a partially downloaded untrusted blob
            remove_partial()
            raise
        if media_type == "application/octet-stream":
            # Older gateways describe raw blob bytes rather than artifact types.
            # Frame staging preserves the original extension; hashes are checked
            # above and the plugin still validates the actual image contents.
            media_type = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".tif": "image/tiff",
                ".tiff": "image/tiff",
                ".zip": "application/zip",
            }.get(destination.suffix.casefold(), media_type)
        return media_type

    def _upload(
        self,
        path: str,
        source: Path,
        *,
        staging_root: Path | None = None,
        transfer: Mapping[str, Any] | None = None,
    ) -> None:
        source = source.absolute()
        root = staging_root if staging_root is not None else Path(source.anchor)
        with open_regular_read(source, root=root) as stream:
            self._upload_stream(path, stream, transfer)

    def _upload_stream(self, path: str, stream: Any, transfer: Mapping[str, Any] | None) -> None:
        parsed = urllib.parse.urlsplit(path)
        query = urllib.parse.parse_qs(parsed.query)
        digest = str(query.get("sha256", [""])[0])
        endpoint = parsed.path
        if transfer is None:
            try:
                transfer = self._request(
                    "POST",
                    endpoint + "/upload-ticket",
                    {"sha256": digest, "size_bytes": os.fstat(stream.fileno()).st_size},
                )
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
                transfer = {"mode": "proxy"}
        mode = str(transfer.get("mode", "proxy"))
        request = urllib.request.Request(
            str(transfer["url"]) if mode == "gateway" else self.server_url + path,
            data=stream,
            method="PUT" if mode == "gateway" else "POST",
            headers={
                **({} if mode == "gateway" else self.headers),
                "Authorization": f"Bearer {transfer['token'] if mode == 'gateway' else self.token}",
                "Accept": "application/json",
                "Content-Type": "application/octet-stream",
            },
        )
        request.add_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
        with urllib.request.urlopen(request, timeout=120) as response:
            response.read()
        if mode == "gateway":
            self._request(
                "POST",
                endpoint + "/upload-complete",
                {
                    "sha256": digest,
                    "size_bytes": os.fstat(stream.fileno()).st_size,
                    "upload_token": str(transfer["token"]),
                },
            )

    def _publish_plugin_outputs(self, job_id: str, workspace: StagingWorkspace, outputs: Any) -> None:
        pending: list[_PendingOutput] = []
        for output in outputs:
            relative_path = getattr(output, "relative_path", None)
            sha256 = getattr(output, "sha256", None)
            output_id = getattr(output, "output_id", getattr(output, "asset_id", None))
            if not relative_path or not sha256 or not output_id:
                continue
            path = workspace.path / relative_path
            with open_regular_read(path, root=workspace.path) as stream:
                size_bytes = os.fstat(stream.fileno()).st_size
            pending.append(_PendingOutput(str(output_id), str(sha256), path, size_bytes))
        completed = 0

        def uploaded() -> None:
            nonlocal completed
            completed += 1
            self._report_progress(completed, len(pending), "Передача результатов на сервер")

        self._report_progress(0, len(pending), "Передача результатов на сервер")
        for start in range(0, len(pending), _OUTPUT_UPLOAD_BATCH):
            self._upload_output_batch(
                job_id, workspace, pending[start : start + _OUTPUT_UPLOAD_BATCH], uploaded=uploaded
            )

    def _upload_output_batch(
        self,
        job_id: str,
        workspace: StagingWorkspace,
        items: list[_PendingOutput],
        *,
        uploaded: Callable[[], None],
    ) -> None:
        endpoint = f"/api/v1/agent/jobs/{job_id}/output-upload-batches"
        payload = {
            "items": [
                {"output_id": item.output_id, "sha256": item.sha256, "size_bytes": item.size_bytes} for item in items
            ]
        }
        try:
            transfer = self._request("POST", endpoint, payload)
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            self._upload_outputs_individually(job_id, workspace, items, uploaded=uploaded)
            return
        if transfer.get("mode") != "gateway":
            # Older servers negotiate a ticket for each file. A current server's
            # explicit proxy reply applies to every output in this batch.
            known = transfer if transfer.get("mode") == "proxy" else None
            self._upload_outputs_individually(job_id, workspace, items, uploaded=uploaded, transfer=known)
            return
        tickets = {str(row["output_id"]): row for row in transfer.get("items", [])}
        if set(tickets) != {item.output_id for item in items}:
            raise RuntimeError("Server returned upload tickets for a different batch")

        def send(item: _PendingOutput) -> dict[str, Any]:
            ticket = tickets[item.output_id]
            self._put_gateway_blob(str(ticket["url"]), str(ticket["token"]), item, workspace.path)
            return {
                "output_id": item.output_id,
                "sha256": item.sha256,
                "size_bytes": item.size_bytes,
                "upload_token": str(ticket["token"]),
            }

        workers = min(_OUTPUT_UPLOAD_PARALLEL, len(items))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            completed = []
            for item in pool.map(send, items):
                completed.append(item)
                uploaded()
        self._request("POST", endpoint + "/complete", {"items": completed})

    def _upload_outputs_individually(
        self,
        job_id: str,
        workspace: StagingWorkspace,
        items: list[_PendingOutput],
        *,
        uploaded: Callable[[], None],
        transfer: Mapping[str, Any] | None = None,
    ) -> None:
        for item in items:
            self._upload(
                f"/api/v1/agent/jobs/{job_id}/outputs/{item.output_id}?"
                + urllib.parse.urlencode({"sha256": item.sha256}),
                item.path,
                staging_root=workspace.path,
                **({"transfer": transfer} if transfer is not None else {}),
            )
            uploaded()

    def _report_progress(self, completed: int, total: int, label: str) -> None:
        if self.progress is None:
            return
        try:
            self.progress(max(0, int(completed)), max(0, int(total)), label)
        except Exception:  # noqa: BLE001 - a UI callback must never abort a leased job
            LOGGER.exception("Progress callback failed for worker of %s", self.server_url)

    def _complete_job(self, job_id: str) -> dict[str, Any]:
        self._report_progress(0, 0, "Сохранение результатов в проекте")
        # The endpoint imports the entire result synchronously, like partial
        # confirmation. Large CIF sets need the same import timeout budget.
        return self._request("POST", f"/api/v1/agent/jobs/{job_id}/complete", {}, timeout=600)

    def _put_gateway_blob(self, url: str, token: str, item: _PendingOutput, root: Path) -> None:
        with open_regular_read(item.path, root=root) as stream:
            request = urllib.request.Request(
                url,
                data=stream,
                method="PUT",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(item.size_bytes),
                },
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                response.read()

    def _transport_manifest(self, manifest: PluginJobManifestV1, workspace: StagingWorkspace) -> PluginJobManifest:
        stream_inputs = manifest.parameters.get("input_transport") == "server"
        # NeuralImage checks that the two validation partitions are disjoint
        # using files from the same verified archive on the training machine.
        training = manifest.parameters.get("training")
        stage_dataset = (
            manifest.capability == "dataset.model.train.v1"
            and manifest.parameters.get("compute_host_ids")
            and isinstance(training, Mapping)
            and training.get("validation_relative_root")
        )
        if stage_dataset:
            stream_inputs = False
        if stream_inputs and manifest.capability not in {
            "frames.vectorize.v1",
            "frames.dataset.prepare.v1",
            "dataset.model.train.v1",
            "frames.binary-segment.v1",
            "frames.binary-segment.v2",
            "frames.confidence.v1",
        }:
            raise ValueError("This plugin operation does not support server input streams")
        coordinates = {
            str(FrameCoordinate(item.x_start, item.y).frame_id(manifest.project_id)): (item.x_start, item.y)
            for item in manifest.selection.row_ranges
            if item.x_start == item.x_end
        }
        inputs: list[PluginFrameInput] = []
        for item in manifest.inputs:
            coordinate = coordinates.get(str(item.frame_id))
            if coordinate is None:
                coordinate = next(
                    (
                        (candidate.x, candidate.y)
                        for candidate in manifest.selection.iter_coordinates()
                        if str(candidate.frame_id(manifest.project_id)) == str(item.frame_id)
                    ),
                    None,
                )
            if coordinate is None:
                raise ValueError(f"Cannot map input frame {item.frame_id} to a project coordinate")
            target = workspace.path / item.relative_path
            if stream_inputs:
                if item.external_uri is not None:
                    raise ValueError("Server stream jobs require managed server inputs")
                media_types = manifest.parameters.get("input_media_types", {})
                media_type = str(media_types.get(str(item.artifact_version_id)) or "application/octet-stream")
                if media_type == "application/octet-stream":
                    media_type = mimetypes.guess_type(item.relative_path)[0] or media_type
                if media_type == "application/octet-stream":
                    ticket = self._request(
                        "GET", f"/api/v1/agent/jobs/{manifest.job_id}/inputs/{item.artifact_version_id}/download-ticket"
                    )
                    media_type = str(ticket.get("media_type") or media_type)
            elif item.external_uri is None:
                media_type = self._download(
                    f"/api/v1/agent/jobs/{manifest.job_id}/inputs/{item.artifact_version_id}",
                    target,
                    expected_sha256=item.sha256,
                    staging_root=workspace.path,
                )
            else:
                parsed = urlparse(item.external_uri)
                if parsed.scheme != "file":
                    raise ValueError(f"Unsupported external input URI: {item.external_uri}")
                source = Path(unquote(parsed.path.lstrip("/") if os.name == "nt" else parsed.path))
                if os.name == "nt" and parsed.netloc:
                    source = Path(f"//{parsed.netloc}/{unquote(parsed.path.lstrip('/'))}")
                try:
                    source = source.resolve(strict=True)
                    workspace.stage_file(source, item.relative_path, expected_sha256=item.sha256)
                except OSError as exc:
                    raise FileNotFoundError(
                        f"External input is unavailable to the agent service account: {source}"
                    ) from exc
                media_type = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
            inputs.append(
                PluginFrameInput(
                    frame_id=str(item.frame_id),
                    x=coordinate[0],
                    y=coordinate[1],
                    artifact_version_id=str(item.artifact_version_id),
                    sha256=item.sha256,
                    media_type=media_type,
                    relative_path=item.relative_path,
                )
            )
        parameters = encode_model(manifest.parameters)
        if stage_dataset:
            parameters.pop("input_transport", None)
        if not stream_inputs:
            for vector in parameters.get("vector_inputs", ()):
                self._download(
                    f"/api/v1/agent/jobs/{manifest.job_id}/inputs/{vector['artifact_version_id']}",
                    workspace.resolve(vector["relative_path"]),
                    expected_sha256=vector["sha256"],
                    staging_root=workspace.path,
                )
        parameters.pop("input_media_types", None)
        if stream_inputs:
            parameters["server_url"] = self.server_url
        if parameters.get("execution_host") == "desktop":
            from kraken_manager.infrastructure.plugin.agent_gateway import _stage_model

            parameters = _stage_model(workspace, parameters)
        try:
            created_at = getattr(self.store.get(str(manifest.job_id)).manifest, "created_at", "")
        except KeyError:
            created_at = ""  # Domain V1 has no transport timestamp; do not invent one on each handoff.
        return PluginJobManifest(
            job_id=str(manifest.job_id),
            operation=manifest.capability,
            project_id=str(manifest.project_id),
            layer_id=str(manifest.layer_id),
            actor_id=str(manifest.actor_principal_id),
            target_representation_id=str(manifest.target_representation_id),
            inputs=tuple(inputs),
            parameters=parameters,
            protocol_version=manifest.protocol_version,
            created_at=created_at,
        )

    def _stage_model_input(self, transport, workspace):
        model = PinnedModelInput.from_parameters(getattr(transport, "parameters", {}))
        if model is None:
            return transport
        destination = workspace.resolve(model.relative_path)
        try:
            if workspace.digest(model.relative_path) != model.sha256:
                raise ValueError("Existing staged model does not match the pinned artifact")
            media_type = "application/octet-stream"
        except FileNotFoundError:
            media_type = self._download(
                f"/api/v1/agent/jobs/{transport.job_id}/inputs/{model.version_id}",
                destination,
                expected_sha256=model.sha256,
                staging_root=workspace.path,
            )
        parameters = dict(transport.parameters, model_relative_path=model.relative_path)
        if schema := getattr(transport, "schema", None):
            if schema == PLUGIN_JOB_SCHEMA_V2:
                from kraken_core.plugin_protocol import PluginAsset

                existing = [item for item in transport.inputs if item.asset_id == model.version_id]
                if existing:
                    if (
                        len(existing) != 1
                        or existing[0].role != "model"
                        or existing[0].scope != "layer"
                        or existing[0].relative_path != model.relative_path
                        or existing[0].sha256 != model.sha256
                    ):
                        raise ValueError("Conflicting V2 model asset binding")
                    return replace(transport, parameters=parameters)
                asset = PluginAsset(
                    asset_id=model.version_id,
                    role="model",
                    scope="layer",
                    relative_path=model.relative_path,
                    sha256=model.sha256,
                    media_type=media_type,
                )
                return replace(transport, parameters=parameters, inputs=(*transport.inputs, asset))
        return replace(transport, parameters=parameters)

    def _cancel_lost_lease(self, job_id: str, lost: threading.Event) -> None:
        from kraken_agent.jobs import AgentJobState, JobStateError

        lost.set()
        try:
            job = self.store.get(job_id)
            self.store.transition(job_id, AgentJobState.CANCELLED, expected_revision=job.revision)
        except KeyError:
            # Staging can precede the local queue entry. The caller observes
            # lost again after enqueue; keep the worker usable.
            pass
        except JobStateError:
            LOGGER.info("Job %s already finished when its lease ended", job_id)

    def _heartbeat(self, job_id: str, done: threading.Event, lost: threading.Event, deadline: float) -> None:
        from .telemetry import sample_host

        while not done.is_set():
            if monotonic() >= deadline:
                self._cancel_lost_lease(job_id, lost)
                return
            try:
                telemetry = sample_host()
                if self.compute_host_id:
                    telemetry["host_id"] = self.compute_host_id
                sent_at = monotonic()
                if sent_at >= deadline:
                    self._cancel_lost_lease(job_id, lost)
                    return
                self._request(
                    "POST",
                    f"/api/v1/agent/jobs/{job_id}/heartbeat",
                    {
                        "lease_seconds": self.lease_seconds,
                        "telemetry": telemetry,
                    },
                    timeout=min(5, deadline - sent_at),
                )
                # Reserve from send time, not response time, so latency never
                # extends the worker's local authority past its renewal budget.
                deadline = sent_at + self.lease_seconds
            except urllib.error.HTTPError as exc:
                if exc.code not in {403, 409}:
                    LOGGER.exception("Server heartbeat failed for job %s", job_id)
                else:
                    self._cancel_lost_lease(job_id, lost)
                    return
            except OSError, ValueError:
                LOGGER.exception("Server heartbeat failed for job %s", job_id)
            if done.wait(min(max(10, self.lease_seconds // 3), max(0, deadline - monotonic()))):
                return

    def run_once(self, *, job_id: str | None = None) -> bool:
        lease = self._request(
            "POST",
            "/api/v1/agent/lease" if job_id is None else f"/api/v1/agent/jobs/{job_id}/lease",
            {
                "capabilities": sorted(self.registry.operations()),
                "lease_seconds": self.lease_seconds,
            },
        ).get("job")
        if not isinstance(lease, dict):
            return False
        try:
            self.run_leased_job(lease)
        except Exception:
            LOGGER.exception("Server job %s failed", lease.get("job_id"))
        return True

    def _save_execution_state(self, job_id: str, workspace: StagingWorkspace, *, previous: str = "") -> str:
        from kraken_core.job_recovery import execution_state

        job = self.store.get(job_id)
        snapshot = execution_state({"progress": job.progress, "checkpoint": job.checkpoint})
        canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
        if canonical == previous:
            return previous
        previous_checkpoint = json.loads(previous).get("checkpoint") if previous else None
        files = (job.checkpoint or {}).get("files", []) if job.checkpoint != previous_checkpoint else []
        for item in files:
            if workspace.digest(item["relative_path"]) != item["sha256"]:
                raise ValueError("Checkpoint file changed after publication")
            self._upload(
                f"/api/v1/agent/jobs/{job_id}/outputs/checkpoint-{item['sha256']}?"
                + urllib.parse.urlencode({"sha256": item["sha256"]}),
                workspace.resolve(item["relative_path"]),
                staging_root=workspace.path,
            )
        self._request("POST", f"/api/v1/agent/jobs/{job_id}/execution-state", snapshot)
        return canonical

    def _sync_execution_state(
        self,
        job_id: str,
        workspace: StagingWorkspace,
        done: threading.Event,
        lost: threading.Event,
        *,
        label: str = "",
        total_hint: int = 0,
    ) -> None:
        previous = ""
        reported = (0, total_hint)
        while not done.is_set() and not lost.is_set():
            try:
                previous = self._save_execution_state(job_id, workspace, previous=previous)
                if label and self.progress is not None and not done.is_set():
                    # Frame progress arrives from the plugin's progress.json via
                    # the runner; forward each new frame count to the waiting UI.
                    progress = self.store.get(job_id).progress or {}
                    raw_completed = progress.get("completed")
                    raw_total = progress.get("total")
                    completed = int(raw_completed) if isinstance(raw_completed, (int, str)) else 0
                    total = (int(raw_total) if isinstance(raw_total, (int, str)) else 0) or total_hint
                    if 0 <= completed <= total and total > 0 and (completed, total) != reported and not done.is_set():
                        reported = (completed, total)
                        self._report_progress(completed, total, label)
            except OSError, ValueError, KeyError:
                LOGGER.exception("Could not persist execution state for job %s", job_id)
            done.wait(2)

    def _restore_execution_state(self, job_id: str, workspace: StagingWorkspace, payload: object) -> None:
        from kraken_core.job_recovery import execution_state

        snapshot = execution_state(payload or {})
        checkpoint = snapshot.get("checkpoint")
        for item in (checkpoint or {}).get("files", []):
            try:
                digest = workspace.digest(item["relative_path"])
            except FileNotFoundError:
                self._download(
                    f"/api/v1/agent/jobs/{job_id}/checkpoint-files/{item['sha256']}",
                    workspace.resolve(item["relative_path"]),
                    expected_sha256=item["sha256"],
                    staging_root=workspace.path,
                )
            else:
                if digest != item["sha256"]:
                    raise ValueError("Restored checkpoint hash mismatch")
        if snapshot.get("progress") is not None:
            self.store.record_progress(job_id, snapshot["progress"])
        if checkpoint is not None:
            self.store.record_checkpoint(job_id, checkpoint)

    def run_leased_job(self, lease: dict[str, Any]) -> dict[str, Any]:
        """Execute a specific lease, including staging and result publication."""
        with self._lease_lock:
            if self._stop.is_set():
                raise RuntimeError("Agent worker has stopped")
            job_id = str(lease["job_id"])
            gates = make_contained_directories(self.data_dir, ("execution-gates",))
            gate = gates / f"{hashlib.sha256(job_id.encode()).hexdigest()}.gate"
            with ExitStack() as stack:
                try:
                    stack.enter_context(kernel_file_gate(gate))
                except ProjectLockTimeout as exc:
                    # Only a live process holds the gate; the OS drops it when
                    # that process dies, so busy really means "still running".
                    raise RuntimeError("This job is already running in another Kraken window") from exc
                return self._run_leased_job(lease)

    def _run_leased_job(self, lease: dict[str, Any]) -> dict[str, Any]:
        job_id = str(lease["job_id"])
        claim = lease.get("lease_claim")
        if not isinstance(claim, str) or not claim:
            raise RuntimeError("Server lease has no claim token: update the Server and acquire a new lease")
        remaining = float(self.lease_seconds)
        if lease.get("lease_until") is not None:
            expires = datetime.fromisoformat(str(lease["lease_until"]))
            if expires.tzinfo is None:
                raise ValueError("Server lease expiry requires a timezone")
            remaining = max(0, min(remaining, (expires - datetime.now(UTC)).total_seconds()))
        deadline = monotonic() + remaining
        attempt_key = hashlib.sha256(claim.encode()).hexdigest()
        previous_staging = self.runner.staging_root
        self.runner.staging_root = self.data_dir / "staging" / attempt_key
        previous_claim = self.headers.get("X-Kraken-Lease-Claim")
        previous_environment_claim = self.runner.environment.get("KRAKEN_ASSET_LEASE_CLAIM")
        self.headers["X-Kraken-Lease-Claim"] = claim
        self.runner.environment["KRAKEN_ASSET_LEASE_CLAIM"] = claim
        self.runner.environment["KRAKEN_ASSET_TOKEN"] = self.token
        done = threading.Event()
        lost = threading.Event()
        heartbeat = threading.Thread(target=self._heartbeat, args=(job_id, done, lost, deadline), daemon=True)
        compute_done = threading.Event()
        state_sync = None
        try:
            heartbeat.start()
            if lease.get("result_ready"):
                # Publication and output blobs already live on the server.
                # Finish an interrupted import without running computation again.
                return self._complete_job(job_id)
            raw_manifest = lease["manifest"]
            schema = str(raw_manifest.get("schema", "")) if isinstance(raw_manifest, dict) else ""
            if schema in {ANALYSIS_PARTITION_JOB_SCHEMA, PLUGIN_JOB_SCHEMA_V2, PLUGIN_JOB_SCHEMA}:
                from kraken_agent.protocols import parse_manifest_payload

                transport = parse_manifest_payload(raw_manifest)
                workspace = StagingWorkspace(self.runner.staging_root, job_id)
                workspace.create()
                if schema == ANALYSIS_PARTITION_JOB_SCHEMA:
                    for frame in transport.frames:
                        for artifact in frame.artifacts:
                            destination = workspace.resolve(artifact.relative_path)
                            try:
                                if workspace.digest(artifact.relative_path) != artifact.sha256:
                                    raise ValueError("Existing analysis input does not match the pinned version")
                            except FileNotFoundError:
                                self._download(
                                    f"/api/v1/agent/jobs/{job_id}/inputs/{artifact.artifact_version_id}",
                                    destination,
                                    expected_sha256=artifact.sha256,
                                    staging_root=workspace.path,
                                )
                elif schema == PLUGIN_JOB_SCHEMA_V2:
                    for asset in transport.inputs:
                        destination = workspace.resolve(asset.relative_path)
                        try:
                            if workspace.digest(asset.relative_path) != asset.sha256:
                                raise ValueError("Existing V2 input does not match the pinned version")
                        except FileNotFoundError:
                            self._download(
                                f"/api/v1/agent/jobs/{job_id}/inputs/{asset.asset_id}",
                                destination,
                                expected_sha256=asset.sha256,
                                staging_root=workspace.path,
                            )
            else:
                manifest = decode_model(PluginJobManifestV1, raw_manifest)
                workspace = StagingWorkspace(self.runner.staging_root, job_id)
                workspace.create()
                transport = self._transport_manifest(manifest, workspace)
            transport = self._stage_model_input(transport, workspace)
            workspace.write_manifest(transport)
            if isinstance(transport, PluginJobManifest) and transport.operation == "frames.vectorize.v1":
                from .contour_recovery import recover_contour_attempt_safely

                recover_contour_attempt_safely(workspace.root.parent, workspace, transport)
            # Holding the execution gate proves no live process owns an
            # earlier attempt, e.g. Kraken closed while Contour was open.
            self.store.retire_orphaned_execution(job_id, attempt_key=attempt_key)
            self.store.enqueue(transport, attempt_key=attempt_key)
            self._restore_execution_state(job_id, workspace, lease.get("execution_state"))
            if lost.is_set():
                from kraken_agent.jobs import AgentJobState, JobStateError

                job = self.store.get(job_id)
                try:
                    self.store.transition(job_id, AgentJobState.CANCELLED, expected_revision=job.revision)
                except JobStateError:
                    pass
                return {"imported": {"job": {"state": "cancelled"}}}
            operation = str(getattr(transport, "operation", "") or "")
            label = _COMPUTE_LABELS.get(operation, "")
            if (
                operation in _HEADLESS_COMPUTE_OPERATIONS
                and transport.parameters.get("execution_mode") != "interactive"
            ):
                total_hint = sum(1 for item in transport.inputs if getattr(item, "frame_id", None))
                # The person waits in Hub for headless compute, so the progress
                # dialog must appear before the plugin finishes loading its model.
                self._report_progress(0, total_hint, label)
            else:
                total_hint = 0
            state_sync = threading.Thread(
                target=self._sync_execution_state,
                args=(job_id, workspace, compute_done, lost),
                kwargs={"label": label, "total_hint": total_hint},
                daemon=True,
                name="kraken-agent-state-sync",
            )
            state_sync.start()
            self.runner.run_once(job_id=job_id, cancel_event=lost)
            compute_done.set()
            job = self.store.get(job_id)
            if self._stop.is_set():
                # Keep the lease reclaimable. Stopping a process is not a failed task.
                return {"imported": {"job": {"state": "interrupted"}}}
            if lost.is_set() or job.state.value == "cancelled":
                return {"imported": {"job": {"state": "cancelled"}}}
            if job.result is None:
                raise RuntimeError(job.error or "Plugin finished without a result")
            result = job.result
            from kraken_core.analysis_run_protocol import AnalysisPartitionResultManifest

            if isinstance(result, AnalysisPartitionResultManifest):
                if result.rendered_map is not None:
                    self._upload(
                        f"/api/v1/agent/jobs/{job_id}/outputs/analysis-map?"
                        + urllib.parse.urlencode({"sha256": result.rendered_map.sha256}),
                        workspace.resolve(result.rendered_map.relative_path),
                        staging_root=workspace.path,
                    )
                if result.bundle is not None:
                    self._upload(
                        f"/api/v1/agent/jobs/{job_id}/outputs/analysis-bundle?"
                        + urllib.parse.urlencode({"sha256": result.bundle.sha256}),
                        workspace.resolve(result.bundle.relative_path),
                        staging_root=workspace.path,
                    )
                self._request("POST", f"/api/v1/agent/jobs/{job_id}/publications", result.to_payload())
                return self._complete_job(job_id)
            outputs = getattr(result, "outputs", getattr(result, "results", ()))
            self._publish_plugin_outputs(job_id, workspace, outputs)
            self._request(
                "POST",
                f"/api/v1/agent/jobs/{job_id}/publications",
                result.to_dict(),
            )
            return self._complete_job(job_id)
        except Exception as exc:  # Keep desktop and pool results reclaimable after connection loss.
            if self._stop.is_set():
                return {"imported": {"job": {"state": "interrupted"}}}
            if retryable_transport_error(exc):
                raise
            try:
                self._request(
                    "POST",
                    f"/api/v1/agent/jobs/{job_id}/fail",
                    {"error": str(exc)[:10_000]},
                )
            except Exception:  # noqa: BLE001 - preserve the original failure after best-effort reporting
                LOGGER.exception("Could not report failure for server job %s", job_id)
            raise
        finally:
            compute_done.set()
            done.set()
            if heartbeat.is_alive():
                heartbeat.join(timeout=7)
                if heartbeat.is_alive():
                    LOGGER.error("Heartbeat did not stop; retire this worker before another lease")
                    self.stop()
            if state_sync is not None:
                state_sync.join(timeout=7)
                if state_sync.is_alive():
                    LOGGER.error("State sync did not stop; retire worker before another lease")
                    self.stop()
            self.runner.staging_root = previous_staging
            if previous_environment_claim is None:
                self.runner.environment.pop("KRAKEN_ASSET_LEASE_CLAIM", None)
            else:
                self.runner.environment["KRAKEN_ASSET_LEASE_CLAIM"] = previous_environment_claim
            if previous_claim is None:
                self.headers.pop("X-Kraken-Lease-Claim", None)
            else:
                self.headers["X-Kraken-Lease-Claim"] = previous_claim

    def run_forever(self, *, idle_seconds: float = 2.0) -> None:
        self.store.recover_interrupted()
        while not self._stop.is_set():
            try:
                worked = self.run_once()
            except OSError, TimeoutError, urllib.error.URLError, json.JSONDecodeError:
                worked = False
            if not worked:
                self._stop.wait(idle_seconds)


__all__ = ["ServerAgentWorker"]
