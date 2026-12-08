import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from kraken_core.updater import parse_update_payload, select_platform_release
from kraken_server.interface.http.routes import updates


@pytest.mark.parametrize(("product", "channel"), [("kraken-hub", "stable"), ("cartograph", "beta")])
def test_publish_is_served_and_understood_by_client(tmp_path, monkeypatch, product, channel):
    from fastapi import FastAPI
    from kraken_admin.infrastructure.update_publication import publish_update

    root = tmp_path / "updates"
    source = tmp_path / "Установщик отдела.exe"
    source.write_bytes(b"test installer")
    notes = "Исправлено открытие проекта.\nДобавлен фильтр."
    publish_update(root, product, channel, "1.2.3", source, notes)
    app = FastAPI()
    updates.register(app)
    monkeypatch.setenv("KRAKEN_UPDATES_ROOT", str(root))
    with TestClient(app) as client:
        url = f"/api/v1/updates/{product}/{channel}/"
        response = client.get(url + "version.json")
        assert response.status_code == 200
        info = parse_update_payload(response.json())
        assert (info.channel, info.version, info.release_notes) == (channel, "1.2.3", notes)
        release = select_platform_release(info, "windows")
        downloaded = client.get(url + release.download_url)
        assert downloaded.content == source.read_bytes()
        assert hashlib.sha256(downloaded.content).hexdigest() == release.sha256
        assert client.get(url.replace(channel, "absent") + "version.json").status_code == 404


def test_failed_or_conflicting_publication_keeps_previous_download(tmp_path, monkeypatch):
    from kraken_admin.infrastructure import update_publication as publisher

    source = tmp_path / "setup.exe"
    source.write_bytes(b"first")
    root = tmp_path / "updates"
    args = (root, "contour", "beta", "2.0", source, "Первый выпуск")
    manifest = publisher.publish_update(*args)
    previous = manifest.read_bytes()
    filename = json.loads(previous)["releases"][0]["download_url"]
    assert publisher.publish_update(*args) == manifest
    source.write_bytes(b"changed")
    with pytest.raises(ValueError):
        publisher.publish_update(*args)

    def disk_full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(publisher, "atomic_write_json", disk_full)
    with pytest.raises(OSError, match="disk full"):
        publisher.publish_update(root, "contour", "beta", "2.1", source, "Следующий")
    assert manifest.read_bytes() == previous
    assert (manifest.parent / filename).read_bytes() == b"first"


def test_admin_form_publishes_from_selected_installer(qtbot, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog, QTabWidget
    from kraken_admin.presentation.qt.window import AdminWindow

    admin = AdminWindow()
    qtbot.addWidget(admin.window)
    panel = admin.updates_panel
    tabs = admin.window.findChild(QTabWidget)
    tabs.setCurrentWidget(panel)
    admin.show()
    root = tmp_path / "updates"
    config = tmp_path / "server.toml"
    config.write_text(
        "[database]\nurl_secret='local.secret'\n[storage]\nblob_root='blobs'\nsource_root='src'\n"
        "derived_root='derived'\n[updates]\nroot='updates'\n"
    )
    monkeypatch.setattr(admin, "_remember_config", lambda path: None)
    monkeypatch.setattr("kraken_admin.presentation.qt.window.connect_local_admin", lambda path: (None, None))
    assert not panel.publish.isEnabled()
    admin.open_config(config)
    assert panel.root == root
    source = tmp_path / "KrakenDesktopSetup-1.3.0.exe"
    source.write_bytes(b"demo")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(source), ""))
    panel.browse.click()
    assert panel.version.text() == "1.3.0"
    panel.channel.setCurrentIndex(panel.channel.findData("beta"))
    panel.notes.setPlainText("Исправлен экспорт")
    panel.publish.click()
    qtbot.waitUntil(lambda: "Опубликовано" in panel.status.text())
    assert (root / "kraken-hub/beta/version.json").is_file()
    assert not (root / "kraken-hub/stable").exists()


def test_stable_promotion_keeps_beta_and_previous_installer(tmp_path):
    from kraken_admin.infrastructure.update_publication import publish_update

    source = tmp_path / "setup.exe"
    source.write_bytes(b"original")
    root = tmp_path / "updates"
    stable = publish_update(root, "contour", "stable", "1.0", source, "Первый")
    previous_file = stable.parent / json.loads(stable.read_bytes())["releases"][0]["download_url"]
    source.write_bytes(b"pilot")
    beta = publish_update(root, "contour", "beta", "1.1", source, "Пилот")
    assert json.loads(stable.read_bytes())["version"] == "1.0"
    publish_update(root, "contour", "stable", "1.1", source, "Для отдела")
    assert previous_file.read_bytes() == b"original"
    assert json.loads(beta.read_bytes())["release_notes"] == "Пилот"
    assert json.loads(stable.read_bytes())["release_notes"] == "Для отдела"


def test_preserves_existing_other_platform(tmp_path):
    from kraken_admin.infrastructure.update_publication import publish_update

    source = tmp_path / "setup.exe"
    source.write_bytes(b"installer")
    root = tmp_path / "updates"
    folder = root / "kraken-hub/stable"
    folder.mkdir(parents=True)
    (folder / "linux.AppImage").write_bytes(b"linux")
    digest = hashlib.sha256(b"linux").hexdigest()
    linux = {"version": "1.0", "platform": "linux", "download_url": "linux.AppImage"}
    (folder / "version.json").write_text(json.dumps({"version": "1.0", "releases": [linux], "sha256": digest}))
    manifest = publish_update(root, "kraken-hub", "stable", "1.1", source, "Выпуск Windows")
    info = parse_update_payload(json.loads(manifest.read_bytes()))
    assert select_platform_release(info, "linux").sha256 == digest
    assert select_platform_release(info, "windows").version == "1.1"


@pytest.mark.parametrize(("channel", "version"), [("../stable", "1.0"), ("stable", "../setup")])
def test_invalid_target_creates_no_files(tmp_path, channel, version):
    from kraken_admin.infrastructure.update_publication import publish_update

    root = tmp_path / "updates"
    with pytest.raises(ValueError):
        publish_update(root, "contour", channel, version, tmp_path / "setup.exe", "Изменения")
    assert not root.exists()
