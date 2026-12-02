from types import SimpleNamespace

from kraken_hub.presentation.qt.parts.my_work_panel import _principal_ids_for_work


def test_remote_work_uses_authenticated_server_principal():
    service = SimpleNamespace(remote=SimpleNamespace(auth=SimpleNamespace(principal=SimpleNamespace(id="server-id"))))
    session = SimpleNamespace(principal=SimpleNamespace(id="local-id"))

    assert _principal_ids_for_work(service, session) == {"local-id", "server-id"}


def test_local_work_uses_desktop_principal():
    service = SimpleNamespace(remote=None)
    session = SimpleNamespace(principal=SimpleNamespace(id="local-id"))

    assert _principal_ids_for_work(service, session) == {"local-id"}
