"""Server-owned storage profile catalog.

Kept in a neutral module (outside the persistence parts) so HTTP routes may import
it without depending on the database layer; persistence/configuration may replace it.
"""

from __future__ import annotations

from kraken_manager.application.dto import StorageBackendKind, StorageScope
from kraken_manager.application.ports import StorageCapabilities, StorageProfile


class ServerStorageProfiles:
    """Server-owned profile catalog; persistence/configuration may replace it."""

    def __init__(self, *, profile_id: str = "server-postgres", max_frames: int | None = None) -> None:
        self.profile = StorageProfile(
            id=profile_id,
            name="Kraken Server PostgreSQL",
            metadata_backend=StorageBackendKind.POSTGRESQL,
            blob_backend="filesystem",
            scope=StorageScope.SHARED,
            capabilities=StorageCapabilities(
                multi_writer=True,
                transactions=True,
                snapshots=True,
                streaming=True,
                external_references=True,
                max_frames=max_frames,
            ),
        )

    def get(self, profile_id: str) -> StorageProfile | None:
        return self.profile if profile_id == self.profile.id else None

    def list(self) -> tuple[StorageProfile, ...]:
        return (self.profile,)
