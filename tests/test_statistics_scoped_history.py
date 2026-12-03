"""Statistics scope and cutoff reach storage before events are copied or decoded."""

import copy
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

from kraken_hub.composition.catalog import DualCatalogService
from kraken_hub.composition.parts.plugin_jobs import PluginJobsMixin
from kraken_hub.infrastructure.remote.parts.submit_plugin_job import SubmitPluginJobMixin
from kraken_manager.infrastructure.filesystem.event_store import FilesystemEventStore, StoredEvent
from kraken_manager.infrastructure.filesystem import event_store


def test_local_statistics_scope_and_cutoff_precede_copy_and_decode(tmp_path, monkeypatch):
    cutoff = datetime(2026, 1, 2, tzinfo=UTC)
    store = FilesystemEventStore(tmp_path, "chosen")
    store.append(
        "activity",
        expected_revision=0,
        events=[
            {
                "event_id": "prior",
                "event_type": "artifact.imported",
                "payload": {},
                "recorded_at": (cutoff - timedelta(days=1)).isoformat(),
            },
            {
                "event_id": "future",
                "event_type": "artifact.imported",
                "payload": {"large": [0] * 1000},
                "recorded_at": (cutoff + timedelta(days=1)).isoformat(),
            },
            {
                "event_id": "boundary",
                "event_type": "artifact.imported",
                "payload": {},
                "recorded_at": cutoff.isoformat(),
            },
        ],
    )
    service = PluginJobsMixin()
    service.catalog_root = tmp_path
    service.list_projects = lambda **kw: (_ for _ in ()).throw(AssertionError("global project catalog"))
    copied, decoded = [], []
    deepcopy = copy.deepcopy
    decode = event_store.decode_event_envelope

    def track_copy(value, *args, **kwargs):
        if isinstance(value, StoredEvent):
            copied.append(value.event_id)
        return deepcopy(value, *args, **kwargs)

    def track_decode(stored):
        decoded.append(stored.event_id)
        return decode(stored)

    monkeypatch.setattr(copy, "deepcopy", track_copy)
    monkeypatch.setattr(event_store, "decode_event_envelope", track_decode)
    records = service.activity_records(project_id="chosen", as_of=cutoff)
    assert [record.event_id for record in records] == ["prior", "boundary"]
    assert copied == decoded == ["prior", "boundary"]


def test_dual_statistics_and_activity_propagate_scope_and_cutoff():
    cutoff = datetime(2026, 1, 2, tzinfo=UTC)
    calls = []
    local = SimpleNamespace(activity_records=lambda **kw: calls.append(("local", kw)) or ())
    remote = SimpleNamespace(activity_records=lambda **kw: calls.append(("remote", kw)) or ())
    catalog = object.__new__(DualCatalogService)
    catalog.local, catalog.remote = local, remote
    catalog.is_remote_project = lambda project: project == "remote"
    catalog._backend = lambda project: remote if project == "remote" else local
    catalog.statistics("chosen", start=cutoff - timedelta(days=1), end=cutoff, timezone=UTC)
    assert calls == [("local", {"project_id": "chosen", "as_of": cutoff})]
    calls.clear()
    assert catalog.activity_records(as_of=cutoff) == ()
    assert calls == [("local", {"as_of": cutoff}), ("remote", {"as_of": cutoff})]
    calls.clear()
    assert catalog.activity_records(project_id="remote", as_of=cutoff) == ()
    assert calls == [("remote", {"project_id": "remote", "as_of": cutoff})]


def test_remote_activity_cutoff_survives_every_page_and_legacy_response():
    cutoff = datetime(2026, 1, 2, tzinfo=UTC)
    calls = []

    class Remote(SubmitPluginJobMixin):
        def list_projects(self, **kw):
            raise AssertionError("selected project must not list the catalog")

        def _call(self, method, path):
            calls.append((method, path))
            # A legacy server ignores as_of; the client must still filter its response.
            at = cutoff + timedelta(days=1) if len(calls) == 1 else cutoff
            return {
                "items": [
                    {
                        "event_id": str(len(calls)),
                        "event_type": "artifact.imported",
                        "recorded_at": at.isoformat(),
                        "payload": {},
                    }
                ],
                "next_cursor": "next" if len(calls) == 1 else None,
            }

    result = Remote().activity_records(project_id="chosen", as_of=cutoff)
    assert [record.event_id for record in result] == ["2"]
    assert len(calls) == 2
    assert all(parse_qs(urlsplit(path).query)["as_of"] == [cutoff.isoformat()] for _, path in calls)
