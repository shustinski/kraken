"""remote_client: register local."""
from __future__ import annotations
from typing import TYPE_CHECKING
from collections.abc import Callable, Mapping
from pathlib import Path
from kraken_manager.application.ports import StorageProfile
from kraken_manager.domain.identity import (
    Performer,
    Principal,
)
from kraken_manager.infrastructure.filesystem._codec import decode_model
from kraken_hub.application.workspace import (
    REMOTE_STORAGE_PROFILE,
    ProjectEventWake,
)

from kraken_hub.infrastructure.remote.parts.extract_review_archive import (
    RemoteAuth,
    RemoteServerError,
)

from kraken_hub.infrastructure.remote.parts.principal_server_payload import _principal_from_server_payload


def _remote_http_client():
    from kraken_hub.infrastructure.remote.client import RemoteHttpClient

    return RemoteHttpClient


class RegisterLocalMixin:
    def __init__(
        self,
        base_url: str,
        *,
        auth: RemoteAuth,
        data_dir: Path | str | None = None,
        http: RemoteHttpClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.auth = auth
        self.data_dir = Path(data_dir or Path.home() / ".kraken").resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.profile = REMOTE_STORAGE_PROFILE
        self._http = http or _remote_http_client()(self.base_url)
        self._remote_ids: set[str] = set()
        self._sync: RemoteSyncClient | None = None
        self._wake_handlers: list[Callable[[ProjectEventWake], None]] = []
        self._catalog_handlers: list[Callable[[], None]] = []
        self._status_handlers: list[Callable[[str], None]] = []
        from kraken_manager.application.backend_contract import validate_project_operations
        validate_project_operations(self)

    @classmethod
    def authenticate_local(
        cls,
        base_url: str,
        *,
        username: str,
        password: str,
        data_dir: Path | str | None = None,
        http: RemoteHttpClient | None = None,
    ) -> RemoteServerProjectService:
        client = http or _remote_http_client()(base_url)
        payload = client.request(
            "POST",
            "/api/v1/auth/sessions",
            token="",
            payload={"username": username, "password": password},
        )
        return cls._from_local_session(
            base_url,
            payload,
            username=username,
            data_dir=data_dir,
            http=client,
        )

    @classmethod
    def register_local(
        cls,
        base_url: str,
        *,
        username: str,
        password: str,
        display_name: str = "",
        data_dir: Path | str | None = None,
        http: RemoteHttpClient | None = None,
    ) -> RemoteServerProjectService:
        client = http or _remote_http_client()(base_url)
        payload = client.request(
            "POST",
            "/api/v1/auth/accounts",
            token="",
            payload={
                "username": username,
                "password": password,
                "display_name": display_name or username,
            },
        )
        return cls._from_local_session(
            base_url,
            payload,
            username=username,
            data_dir=data_dir,
            http=client,
        )

    @classmethod
    def _from_local_session(
        cls,
        base_url: str,
        payload: object,
        *,
        username: str,
        data_dir: Path | str | None,
        http: RemoteHttpClient,
    ) -> RemoteServerProjectService:
        if not isinstance(payload, Mapping) or not str(payload.get("access_token", "")):
            raise RemoteServerError("Kraken Server returned an invalid local session")
        raw = payload.get("principal", {})
        principal_data = raw if isinstance(raw, Mapping) else {}
        principal = Principal.local(
            principal_id=str(principal_data.get("id", "")),
            subject=str(principal_data.get("username") or username),
            display_name=str(principal_data.get("display_name") or username),
        )
        return cls(
            base_url,
            auth=RemoteAuth(str(payload["access_token"]), principal),
            data_dir=data_dir,
            http=http,
        )

    @property
    def supports_workspace_roots(self) -> bool:
        return False

    @property
    def supports_live_sync(self) -> bool:
        return True

    def list_storage_profiles(self) -> tuple[StorageProfile, ...]:
        return (self.profile,)

    def current_principal(self) -> Principal:
        payload = self._call("GET", "/api/v1/session")
        if not isinstance(payload, Mapping):
            raise RemoteServerError("Kraken Server returned an invalid session")
        return _principal_from_server_payload(payload)

    def personal_identity(self) -> dict:
        return self._call("GET", "/api/v1/principals/me/identity")

    def principal_names(self, project_id, identifiers) -> dict[str, str]:
        from urllib.parse import urlencode

        names = {}
        authors = sorted(set(identifiers))
        for offset in range(0, len(authors), 80):
            query = urlencode({"id": authors[offset:offset + 80]}, doseq=True)
            try:
                names.update(self._call("GET", f"/api/v1/principals/names?{query}"))
            except RemoteServerError as exc:
                if exc.status == 404:  # Older servers have no name lookup.
                    break
                raise
        return names

    def list_principals(
        self,
        *,
        include_inactive: bool = False,
    ) -> tuple[Principal, ...]:
        suffix = "?include_inactive=true" if include_inactive else ""
        payload = self._call("GET", f"/api/v1/principals{suffix}")
        values = payload.get("items", ()) if isinstance(payload, Mapping) else ()
        return tuple(
            _principal_from_server_payload(item)
            for item in values
            if isinstance(item, Mapping)
        )

    def list_project_principals(
        self,
        project_id: object,
        *,
        include_inactive: bool = False,
    ) -> tuple[Principal, ...]:
        suffix = "?include_inactive=true" if include_inactive else ""
        payload = self._call("GET", f"/api/v1/projects/{project_id}/principals{suffix}")
        values = payload.get("items", ()) if isinstance(payload, Mapping) else ()
        return tuple(
            _principal_from_server_payload(item)
            for item in values
            if isinstance(item, Mapping)
        )

    def list_performers(
        self, *, include_archived: bool = False,
        principal_ids: tuple[str, ...] | None = None, performer_ids: tuple[str, ...] | None = None,
    ) -> tuple[Performer, ...]:
        from itertools import product
        from urllib.parse import urlencode

        if principal_ids == () or performer_ids == ():
            return ()
        def batches(identifiers):
            return (None,) if identifiers is None else tuple(
                identifiers[offset:offset + 80] for offset in range(0, len(identifiers), 80)
            )
        found = {}
        for principals, performers in product(batches(principal_ids), batches(performer_ids)):
            query = {"include_archived": "true"} if include_archived else {}
            if principals is not None:
                query["principal_id"] = principals
            if performers is not None:
                query["performer_id"] = performers
            suffix = "?" + urlencode(query, doseq=True) if query else ""
            payload = self._call("GET", f"/api/v1/performers{suffix}")
            values = payload.get("items", ()) if isinstance(payload, Mapping) else ()
            for item in values:
                if isinstance(item, Mapping):
                    performer = decode_model(Performer, item)
                    found[str(performer.id)] = performer
        return tuple(sorted(found.values(), key=lambda item: (item.name.casefold(), str(item.id))))

    def get_performer(self, performer_id: object) -> Performer | None:
        try:
            payload = self._call("GET", f"/api/v1/performers/{performer_id}")
        except RemoteServerError as exc:
            if exc.status == 404:
                return None
            raise
        return decode_model(Performer, payload)

    def add_wake_handler(self, handler: Callable[[ProjectEventWake], None]) -> None:
        self._wake_handlers.append(handler)

    def add_catalog_handler(self, handler: Callable[[], None]) -> None:
        self._catalog_handlers.append(handler)

    def add_status_handler(self, handler: Callable[[str], None]) -> None:
        self._status_handlers.append(handler)

if TYPE_CHECKING:
    from kraken_hub.infrastructure.remote.client import RemoteHttpClient, RemoteServerProjectService
    from kraken_hub.infrastructure.remote.parts.remote_sync_client import RemoteSyncClient
