"""File and authenticated server streams for immutable plugin inputs."""

from __future__ import annotations

import hashlib
import io
import os
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import BinaryIO, Protocol
from urllib.parse import quote, urlparse

from .plugin_protocol import PluginFrameInput
from .safe_files import contained_path, open_regular_read


class AssetSource(Protocol):
    def open(self, relative_path: str) -> AbstractContextManager[BinaryIO]:
        """Return a context manager yielding a readable, seekable stream."""
        ...


@dataclass(frozen=True)
class FileAssetSource:
    root: Path
    inputs: Mapping[str, PluginFrameInput]

    @contextmanager
    def open(self, relative_path: str) -> Iterator[BinaryIO]:
        item = self.inputs[relative_path]
        path = contained_path(self.root, tuple(Path(item.relative_path).parts))
        with open_regular_read(path, root=self.root) as stream:
            digest = hashlib.sha256()
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
            if digest.hexdigest() != item.sha256:
                raise ValueError(f"Input checksum mismatch: {relative_path}")
            stream.seek(0)
            yield stream


@dataclass(slots=True)
class AssetDownloadProfile:
    relative_path: str = ""
    transfer_id: str = ""
    headers_ms: float = 0.0
    body_ms: float = 0.0
    read_ms: float = 0.0
    hash_ms: float = 0.0
    verify_ms: float = 0.0
    decode_ms: float = 0.0
    server_prepare_ms: float | None = None
    server_auth_ms: float | None = None
    server_manifest_ms: float | None = None
    server_metadata_ms: float | None = None
    server_stream_setup_ms: float | None = None
    bytes_received: int = 0
    error: str = ""


@dataclass(frozen=True)
class ServerAssetSource:
    base_url: str
    job_id: str
    inputs: Mapping[str, PluginFrameInput]
    token: str = field(repr=False)
    timeout: float = 60
    maximum_input_bytes: int = 512 * 1024 * 1024
    lease_claim: str | None = field(default_factory=lambda: os.environ.get("KRAKEN_ASSET_LEASE_CLAIM"), repr=False)

    def __post_init__(self) -> None:
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Server asset streams require an HTTP or HTTPS server URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Server asset URL must not contain credentials, query or fragment")
        if not self.token or not self.job_id or self.maximum_input_bytes <= 0:
            raise ValueError("Server asset access requires a token, job and positive size limit")

    @contextmanager
    def open(self, relative_path: str, *, profile: AssetDownloadProfile | None = None) -> Iterator[BinaryIO]:
        if profile is not None:
            profile.relative_path = relative_path
        item = self.inputs[relative_path]
        version_id = item.artifact_version_id
        expected_sha256 = item.sha256
        if not version_id or not expected_sha256:
            raise ValueError("Server input requires an artifact version and checksum")
        endpoint = (
            f"{self.base_url.rstrip('/')}/api/v1/agent/jobs/{quote(self.job_id, safe='')}"
            f"/inputs/{quote(version_id, safe='')}"
        )
        headers = {"Authorization": f"Bearer {self.token}"}
        if self.lease_claim:
            headers["X-Kraken-Lease-Claim"] = self.lease_claim
        if profile is not None:
            headers["X-Kraken-Profile-Input"] = "1"
        request = urllib.request.Request(endpoint, headers=headers)
        digest = hashlib.sha256()
        # Image decoders and archive readers need seek; this is a temporary
        # memory cache of one verified input, never a local project directory.
        try:
            with io.BytesIO() as cached:
                headers_started = perf_counter() if profile is not None else 0.0
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    if profile is not None:
                        profile.headers_ms = (perf_counter() - headers_started) * 1000.0
                        response_headers = getattr(response, "headers", {})
                        profile.transfer_id = response_headers.get("X-Kraken-Transfer-Id", "")
                        for name, header in (
                            ("server_prepare_ms", "X-Kraken-Input-Prepare-Ms"),
                            ("server_auth_ms", "X-Kraken-Input-Auth-Ms"),
                            ("server_manifest_ms", "X-Kraken-Input-Manifest-Ms"),
                            ("server_metadata_ms", "X-Kraken-Input-Metadata-Ms"),
                            ("server_stream_setup_ms", "X-Kraken-Input-Stream-Setup-Ms"),
                        ):
                            raw_value = response_headers.get(header)
                            if raw_value is not None:
                                try:
                                    setattr(profile, name, float(raw_value))
                                except ValueError:
                                    pass
                    body_started = perf_counter() if profile is not None else 0.0
                    try:
                        while True:
                            read_started = perf_counter() if profile is not None else 0.0
                            chunk = response.read(1024 * 1024)
                            if profile is not None:
                                profile.read_ms += (perf_counter() - read_started) * 1000.0
                            if not chunk:
                                break
                            if profile is not None:
                                profile.bytes_received += len(chunk)
                            if cached.tell() + len(chunk) > self.maximum_input_bytes:
                                raise ValueError(f"Input exceeds stream size limit: {relative_path}")
                            hash_started = perf_counter() if profile is not None else 0.0
                            digest.update(chunk)
                            if profile is not None:
                                profile.hash_ms += (perf_counter() - hash_started) * 1000.0
                            cached.write(chunk)
                    finally:
                        if profile is not None:
                            profile.body_ms = (perf_counter() - body_started) * 1000.0
                verify_started = perf_counter() if profile is not None else 0.0
                if digest.hexdigest() != expected_sha256:
                    raise ValueError(f"Input checksum mismatch: {relative_path}")
                if profile is not None:
                    profile.verify_ms = (perf_counter() - verify_started) * 1000.0
                cached.seek(0)
                yield cached
        except Exception as exc:
            if profile is not None:
                profile.error = type(exc).__name__
            raise
