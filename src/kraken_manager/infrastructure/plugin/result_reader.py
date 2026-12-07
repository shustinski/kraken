"""Translate Agent V1 results and stream their staging-only output bytes."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from kraken_agent.jobs import StagingWorkspace
from kraken_core.plugin_protocol import PluginJobOutcome, PluginResultManifest, safe_relative_path
from kraken_core.safe_files import open_regular_read
from kraken_manager.domain.common import FrameId, PluginJobId
from kraken_manager.application.ports import BlobStore
from kraken_manager.domain.artifacts import ArtifactVersion, BlobRef
from kraken_manager.domain.workflows import (
    PluginFrameOutcome,
    PluginFrameResultV1,
    PluginResultManifestV1,
    PluginResultOutcome,
)


def domain_result_from_transport(transport: PluginResultManifest) -> PluginResultManifestV1:
    """Normalize plugin-controlled identifiers at the trust boundary."""
    outcome = PluginResultOutcome(PluginJobOutcome(transport.outcome).value)
    results = tuple(
        PluginFrameResultV1(
            output_id=str(
                uuid5(
                    NAMESPACE_URL,
                    f"kraken:plugin-output:{transport.job_id}:{output.output_id}",
                )
            ),
            frame_id=FrameId(output.frame_id),
            outcome=PluginFrameOutcome.SUCCEEDED,
            relative_path=output.relative_path,
            sha256=output.sha256,
            media_type=output.media_type,
            role=output.role,
            warning="; ".join(output.warnings) or None,
        )
        for output in transport.outputs
    )
    parameters = dict(transport.applied_parameters)
    if transport.errors:
        parameters["transport_errors"] = list(transport.errors)
    return PluginResultManifestV1(
        job_id=PluginJobId(transport.job_id),
        plugin_name=transport.plugin_id,
        plugin_version=transport.plugin_version,
        results=results,
        parameters_applied=parameters,
        outcome=outcome,
        protocol_version=transport.protocol_version,
    )


class AgentStagingResultContentReader:
    """PluginResultContentReader over one Agent staging root."""

    def __init__(
        self, staging_root: Path | str, *, chunk_size: int = 1024 * 1024,
        job_directory: Path | str | None = None,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.staging_root = Path(staging_root)
        self.chunk_size = chunk_size
        self.job_directory = None if job_directory is None else Path(job_directory)

    def iter_output(self, manifest: PluginResultManifestV1, relative_path: str) -> Iterator[bytes]:
        normalized = safe_relative_path(relative_path)
        if not normalized.startswith("outputs/"):
            raise ValueError("Plugin result content must be below outputs/")
        if self.job_directory is None:
            workspace = StagingWorkspace(self.staging_root, str(manifest.job_id))
            root = workspace.path
            candidate = workspace.resolve(normalized)
        else:
            root = self.job_directory
            candidate = root / normalized
        with open_regular_read(candidate, root=root) as stream:
            while chunk := stream.read(self.chunk_size):
                yield chunk


class ImportedResultContentReader:
    """Read committed output versions independently of disposable Agent staging."""

    def __init__(self, blobs: BlobStore, manifest: PluginResultManifestV1, versions: Sequence[ArtifactVersion]) -> None:
        self._blobs = blobs
        by_id = {str(version.id): version for version in versions}
        self._references: dict[str, BlobRef] = {}
        for output in manifest.results:
            if output.outcome is not PluginFrameOutcome.SUCCEEDED:
                continue
            version = by_id.get(str(output.output_id))
            if version is None or version.blob is None or version.sha256 != output.sha256 or output.relative_path is None:
                raise ValueError("Plugin result does not match its committed managed version")
            if output.relative_path in self._references:
                raise ValueError("Plugin result contains duplicate output paths")
            self._references[output.relative_path] = version.blob

    def iter_output(self, manifest: PluginResultManifestV1, relative_path: str) -> Iterator[bytes]:
        yield from self._blobs.iter_bytes(self._references[relative_path])


__all__ = ["AgentStagingResultContentReader", "ImportedResultContentReader", "domain_result_from_transport"]
