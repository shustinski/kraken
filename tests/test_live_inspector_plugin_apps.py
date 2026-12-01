"""Real plugin entry points register their visible Qt windows in a live session."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMainWindow

from kraken_inspector.live_client import LiveClient
from kraken_inspector.live_host import LiveControlHost


_SCRIPTS = {
    "contour": (
        "from PyQt6.QtCore import QTimer\n"
        "from contour.application import bootstrap\n"
        "original=bootstrap.build_application\n"
        "def build(args):\n"
        " app,window=original(args)\n"
        " QTimer.singleShot(5000,app.quit)\n"
        " return app,window\n"
        "bootstrap.build_application=build\n"
        "from contour.application.cli import main\n"
        "main(['--no-qss'])\n"
    ),
    "neuralimage": (
        "import os\n"
        "from PyQt6.QtCore import QTimer\n"
        "from neuralimage import controller\n"
        "original=controller.AppController\n"
        "def build(*args,**kwargs):\n"
        " instance=original(*args,**kwargs)\n"
        " original_exec=instance.exec\n"
        " def run():\n"
        "  QTimer.singleShot(3000,lambda: os._exit(0))\n"
        "  return original_exec()\n"
        " instance.exec=run\n"
        " return instance\n"
        "controller.AppController=build\n"
        "from neuralimage.main import main\n"
        "main(['--ui-only'])\n"
    ),
}


@pytest.mark.parametrize("kind", ["contour", "neuralimage"])
def test_interactive_plugin_entrypoint_registers_real_window(kind, tmp_path, qtbot) -> None:
    app = QApplication.instance()
    hub_window = QMainWindow()
    hub_window.setWindowTitle("Test Hub")
    qtbot.addWidget(hub_window)
    hub_window.show()
    hub = LiveControlHost("hub", tmp_path)
    hub.enable()
    log_path = tmp_path / f"{kind}.log"
    environment = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        VIALANET_SETTINGS_DIR=str(tmp_path / "contour-settings"),
        NEURALIMAGE_SETTINGS_DIR=str(tmp_path / "neuralimage-settings"),
        KRAKEN_DATA_DIR=str(tmp_path / "kraken-data"),
        **hub.environment(),
    )
    try:
        with log_path.open("wb") as log:
            process = subprocess.Popen([sys.executable, "-c", _SCRIPTS[kind]], env=environment, stdout=log, stderr=log)
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(LiveClient(tmp_path).list_targets)
                    deadline = time.monotonic() + 30
                    found = False
                    while time.monotonic() < deadline:
                        app.processEvents()
                        if future.done():
                            targets = future.result()
                            if any(target["kind"] == kind and target["windows"] for target in targets):
                                found = True
                                break
                            future = pool.submit(LiveClient(tmp_path).list_targets)
                        QTest.qWait(50)
                    assert found, log_path.read_text(encoding="utf-8", errors="replace")
                process.wait(timeout=12)
                assert process.returncode == 0, log_path.read_text(encoding="utf-8", errors="replace")
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=5)
    finally:
        hub.close()
