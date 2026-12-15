from __future__ import annotations

import argparse
import multiprocessing as mp
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Mapping
from urllib import parse as urlparse

from kraken_core.plugins import (
    PluginInventoryItem,
    PluginMetadata,
    build_plugin_inventory,
    is_plugin_launchable,
    load_plugin_catalog,
    merge_plugin_sources,
    scan_plugin_directory,
    scan_windows_plugin_registry,
)
from kraken_core.frame_matrix import profiling
from kraken_core.qt import configure_application_identity
from kraken_core.runtime import workspace_root
from kraken_core.version import application_version
from kraken_hub.infrastructure.agent.launch import build_launch_command


def bundled_catalog_path() -> Path:
    return Path(__file__).resolve().parents[1] / "resources" / "plugins.json"


def default_plugins_dir() -> Path:
    return Path(os.getenv("KRAKEN_PLUGINS_DIR", "")).expanduser().resolve() if os.getenv("KRAKEN_PLUGINS_DIR") else workspace_root() / "plugins"


def registered_plugins_dir() -> Path:
    explicit = os.getenv("KRAKEN_REGISTERED_PLUGINS_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.name == "nt":
        base = os.getenv("LOCALAPPDATA", "").strip() or os.getenv("APPDATA", "").strip()
        if base:
            return Path(base).resolve() / "Kraken" / "plugins"
    data_home = os.getenv("XDG_DATA_HOME", "").strip()
    base = Path(data_home).expanduser() if data_home else Path.home() / ".local" / "share"
    return base.resolve() / "Kraken" / "plugins"


def source_plugins_only() -> bool:
    """Serve plugins from the checkout and ignore machine-wide registrations.

    Windows installers register a plugin under ``Software\\Kraken\\Plugins``, and
    that registration normally outranks the sources in ``plugins/<id>``. Set
    ``KRAKEN_SOURCE_PLUGINS_ONLY=1`` while debugging a plugin so the desktop and
    the Agent launch the working copy with the interpreter that runs Kraken.
    """
    return os.environ.get("KRAKEN_SOURCE_PLUGINS_ONLY") == "1"


def discover_catalog(explicit_path: str | None = None) -> str:
    if explicit_path:
        return explicit_path
    root = workspace_root()
    neuralimage_catalog = discover_neuralimage_channel_catalog(root)
    if neuralimage_catalog:
        return neuralimage_catalog
    local = root / "src" / "kraken_hub" / "resources" / "plugins.json"
    return str(local if local.exists() else bundled_catalog_path())


def discover_neuralimage_channel_catalog(root: Path) -> str:
    config_path = root / "plugins" / "neuralimage" / "resources" / "update_client.json"
    if not config_path.is_file():
        return ""
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return ""
    channels = payload.get("channels", {})
    default_channel = str(payload.get("default_channel", "stable") or "stable")
    manifest = ""
    if isinstance(channels, dict):
        manifest = str(channels.get(default_channel, "") or next(iter(channels.values()), "") or "")
    manifest = manifest or str(payload.get("manifest_url", "") or "")
    if not manifest:
        return ""
    if manifest.startswith(("http://", "https://")):
        return urlparse.urljoin(manifest, "plugins.json")
    return str((Path(manifest).expanduser().resolve().parent / "plugins.json"))


def launch_plugin(
    plugin: PluginMetadata,
    *,
    arguments: tuple[str, ...] = (),
    live_environment: Mapping[str, str] | None = None,
) -> subprocess.Popen:
    profile = profiling.begin_region("plugin_launch", label=plugin.id)
    started = False
    try:
        root = workspace_root()
        plugin_root = root / "plugins" / plugin.id
        executable_path = plugin.executable_for().path
        cwd = (
            Path(executable_path).expanduser().resolve(strict=False).parent
            if executable_path
            else plugin_root if plugin_root.exists() else root
        )
        env = None
        if not executable_path:
            env = dict(**os.environ)
            python_paths = [str(root / "src"), str(root / "plugins" / plugin.id / "src")]
            env["PYTHONPATH"] = os.pathsep.join(python_paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        if live_environment and plugin.id in {"contour", "neuralimage"}:
            env = dict(os.environ) if env is None else env
            env.update(live_environment)
        command = build_launch_command(plugin, root=root, arguments=arguments)
        if profile is not None:
            profile.checkpoint("command_ready")
        process = subprocess.Popen(command, cwd=str(cwd), env=env)
        started = True
        if profile is not None:
            profile.checkpoint("process_started")
        return process
    finally:
        if profile is not None:
            profile.finish(ready=None if started else False)


def build_install_command(plugin: PluginMetadata) -> list[str]:
    if not plugin.source_dir:
        return []
    plugin_root = Path(plugin.source_dir)
    if not plugin_root.is_dir():
        return []
    return [sys.executable, "-m", "pip", "install", "-e", str(plugin_root)]


def install_plugin(plugin: PluginMetadata) -> subprocess.CompletedProcess[str]:
    command = build_install_command(plugin)
    if not command:
        raise ValueError(f"Plugin {plugin.display_name} has no local source directory.")
    return subprocess.run(command, cwd=str(workspace_root()), text=True, capture_output=True, check=False)


def open_plugin_folder(plugin: PluginMetadata) -> None:
    if not plugin.source_dir:
        return
    path = Path(plugin.source_dir)
    if not path.exists():
        return
    if os.name == "nt":
        os.startfile(path)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def print_catalog(plugins: list[PluginMetadata]) -> None:
    for plugin in plugins:
        state = "disabled" if not plugin.enabled else "enabled"
        print(f"{plugin.id}\t{plugin.version}\t{state}\t{plugin.display_name}")


def print_inventory(items: list[PluginInventoryItem]) -> None:
    for item in items:
        plugin = item.metadata
        enabled = "disabled" if not plugin.enabled else "enabled"
        installed = "installed" if item.installed else "not-installed"
        print(f"{plugin.id}\t{plugin.version}\t{enabled}\t{installed}\t{plugin.display_name}")


def run_legacy_gui(items: list[PluginInventoryItem], *, update_url: str = "") -> int:
    from PyQt6.QtCore import QTimer, Qt
    from kraken_core.settings import QSettings
    from PyQt6.QtWidgets import (
        QApplication,
        QFrame,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QScrollArea,
        QTextEdit,
        QVBoxLayout,
        QWidget,
        QInputDialog,
    )
    from kraken_core.update_ui import QtUpdateController
    from kraken_core.updater import UpdateService

    app = QApplication(sys.argv)
    configure_application_identity(app, app_id="Kraken.Hub", icon_name="kraken")
    app.setApplicationVersion(application_version())
    from kraken_core.theme import THEME_SYSTEM, apply_app_theme

    apply_app_theme(str(QSettings("Kraken", "KrakenHub").value("appearance/theme", THEME_SYSTEM)), app)
    window = QMainWindow()
    window.setWindowTitle(f"Kraken Hub {app.applicationVersion()}")
    central = QWidget()
    layout = QVBoxLayout(central)
    layout.setSpacing(10)

    settings = QSettings("Kraken", "KrakenHub")
    from kraken_hub.presentation.qt.preferences_dialog import program_server_url

    server_url = os.getenv("KRAKEN_SERVER_URL", "") or program_server_url(settings)
    configured_update_url = (
        update_url or os.getenv("KRAKEN_UPDATE_URL", "") or str(settings.value("updates/url", ""))
        or (f"{server_url.rstrip('/')}/api/v1/updates/kraken-hub/stable/version.json" if server_url else "")
    )
    update_service = UpdateService(configured_update_url, current_version=application_version(), app_id="kraken-hub")
    update_controller = QtUpdateController(window, update_service, application_name="Kraken Hub")
    update_row = QWidget()
    update_layout = QHBoxLayout(update_row)
    update_layout.setContentsMargins(0, 0, 0, 0)
    update_status = QLabel("Updates are ready" if configured_update_url else "Update source is not configured")
    update_layout.addWidget(update_status, 1)
    update_controller.status_changed.connect(update_status.setText)
    check_updates_button = QPushButton("Check for updates")
    check_updates_button.clicked.connect(lambda: update_controller.check(include_dismissed=True))
    update_layout.addWidget(check_updates_button)
    source_button = QPushButton("Update source…")

    def configure_update_source() -> None:
        value, accepted = QInputDialog.getText(
            window,
            "Update source",
            "Manifest URL or local path:",
            text=update_service.manifest_url,
        )
        if not accepted:
            return
        update_service.manifest_url = value.strip()
        settings.setValue("updates/url", update_service.manifest_url)
        update_status.setText("Update source saved" if update_service.manifest_url else "Update source is not configured")

    source_button.clicked.connect(configure_update_source)
    update_layout.addWidget(source_button)
    layout.addWidget(update_row)

    def refresh_after_install() -> None:
        QMessageBox.information(window, "Kraken Hub", "Plugin installation finished. Restart Kraken Hub to refresh status.")

    for item in items:
        plugin = item.metadata
        row = QFrame()
        row.setObjectName("pluginInventoryRow")
        row_layout = QVBoxLayout(row)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)

        title = QLabel(f"{plugin.display_name} ({plugin.version})")
        title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        header_layout.addWidget(title, 2)

        status_text = "Disabled" if not plugin.enabled else ("Installed" if item.installed else "Available")
        status = QLabel(status_text)
        status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header_layout.addWidget(status, 1)

        open_button = QPushButton("Open")
        open_button.setEnabled(plugin.enabled and is_plugin_launchable(item))
        open_button.clicked.connect(lambda _checked=False, selected=plugin: launch_plugin(selected))
        header_layout.addWidget(open_button)

        install_button = QPushButton("Install")
        install_button.setEnabled(plugin.enabled and not item.installed and bool(build_install_command(plugin)))

        def run_install(_checked: bool = False, selected: PluginMetadata = plugin) -> None:
            result = install_plugin(selected)
            if result.returncode == 0:
                refresh_after_install()
                return
            details = result.stderr.strip() or result.stdout.strip() or "Unknown installation error."
            QMessageBox.warning(window, "Kraken Hub", f"Failed to install {selected.display_name}.\n\n{details[:1200]}")

        install_button.clicked.connect(run_install)
        header_layout.addWidget(install_button)

        folder_button = QPushButton("Folder")
        folder_button.setEnabled(bool(plugin.source_dir))
        folder_button.clicked.connect(lambda _checked=False, selected=plugin: open_plugin_folder(selected))
        header_layout.addWidget(folder_button)
        row_layout.addWidget(header)

        description = QLabel(plugin.description or "No description provided.")
        description.setWordWrap(True)
        description.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row_layout.addWidget(description)

        history = QTextEdit()
        history.setReadOnly(True)
        history.setMinimumHeight(92)
        history.setMaximumHeight(150)
        history.setPlainText(format_version_history(plugin))
        row_layout.addWidget(history)
        layout.addWidget(row)
    layout.addStretch(1)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(central)
    window.setCentralWidget(scroll)
    window.resize(920, 540)
    window.show()
    if update_service.manifest_url:
        QTimer.singleShot(0, lambda: update_controller.check(quiet=True))
    return app.exec()


def run_gui(
    items: list[PluginInventoryItem],
    *,
    update_url: str = "",
    thumbnail_store_uri: str = "",
    inspector_socket: str = "",
) -> int:
    """Launch the project manager while retaining the old launcher by flag."""

    from kraken_hub.presentation.qt.manager_app import run_manager_gui

    from kraken_hub.composition.catalog import build_workspace_service

    return run_manager_gui(
        items,
        service=build_workspace_service(),
        application_version=application_version(),
        plugin_launcher=launch_plugin,
        update_url=update_url,
        thumbnail_store_uri=thumbnail_store_uri,
        inspector_socket=inspector_socket,
    )


def format_version_history(plugin: PluginMetadata) -> str:
    if not plugin.version_history:
        return f"Current version: {plugin.version}"
    chunks: list[str] = []
    for entry in plugin.version_history:
        chunks.append(entry.version)
        if entry.notes:
            chunks.append(entry.notes)
        chunks.append("")
    return "\n".join(chunks).strip()


def load_plugins(catalog_path: str, plugins_dir: Path) -> list[PluginMetadata]:
    catalog_plugins = load_plugin_catalog(catalog_path)
    if not catalog_plugins and catalog_path != str(bundled_catalog_path()):
        catalog_plugins = load_plugin_catalog(bundled_catalog_path())
    scanned_plugins = scan_plugin_directory(plugins_dir)
    discovered = merge_plugin_sources(scanned_plugins, catalog_plugins)
    if source_plugins_only():
        return discovered
    registered_plugins = merge_plugin_sources(
        scan_plugin_directory(registered_plugins_dir()),
        scan_windows_plugin_registry(),
    )
    return merge_plugin_sources(registered_plugins, discovered)


def configure_settings_directory(directory: str | Path) -> Path:
    """Explicit CLI isolation for parallel profiles, demos and acceptance runs."""
    from kraken_core.settings import configure_settings_directory as configure

    return configure(directory)


def main(argv: list[str] | None = None) -> None:
    from kraken_core.process_lifetime import bind_child_process_lifetime

    bind_child_process_lifetime()
    mp.freeze_support()
    parser = argparse.ArgumentParser(prog="kraken-hub")
    parser.add_argument("--version", action="version", version=f"%(prog)s {application_version()}")
    parser.add_argument("--catalog", help="Path to plugins.json catalog.")
    parser.add_argument("--plugins-dir", help="Folder where Kraken plugins are stored.")
    parser.add_argument("--list", action="store_true", help="Print plugin catalog and exit.")
    parser.add_argument("--settings-dir", help="Isolate normal GUI settings in this directory; default settings stay unchanged when omitted.")
    parser.add_argument("--inspector-socket", help=argparse.SUPPRESS)
    parser.add_argument("--self-test-dir", help="Run an isolated deployment probe and save JSON/screenshots in a new child directory.")
    parser.add_argument("--self-test-reference-manifest", help="Read up to 16 real JPEG/CIF pairs for the isolated deployment probe; requires --self-test-dir.")
    parser.add_argument("--self-test-reopen-report", help=argparse.SUPPRESS)
    parser.add_argument(
        "--update-url",
        help="URL or local path of the Kraken Hub update manifest (also KRAKEN_UPDATE_URL).",
    )
    parser.add_argument("--legacy-launcher", action="store_true", help="Open the deprecated standalone plugin hub.")
    parser.add_argument(
        "--thumbnail-store-uri",
        help="Thumbnail cache backend: sqlite:///path, files:///path or memory://.",
    )
    args = parser.parse_args(argv)
    if args.inspector_socket:
        if not args.settings_dir or not os.environ.get("KRAKEN_DATA_DIR") or not os.environ.get("KRAKEN_INSPECTOR_TOKEN"):
            parser.error("Inspector requires isolated settings, KRAKEN_DATA_DIR, and KRAKEN_INSPECTOR_TOKEN")
    if args.settings_dir and args.self_test_dir:
        parser.error("--settings-dir applies to the normal GUI; self-tests already isolate their settings")
    if args.self_test_dir:
        if args.self_test_reopen_report:
            from kraken_hub.presentation.probes.deployment_upgrade_probe import run_reopen_probe
            raise SystemExit(run_reopen_probe(args.self_test_dir, args.self_test_reopen_report))
        from kraken_hub.presentation.probes.self_test import run_self_test
        raise SystemExit(run_self_test(args.self_test_dir, reference_manifest=args.self_test_reference_manifest))
    if args.self_test_reference_manifest:
        parser.error("--self-test-reference-manifest requires --self-test-dir")
    if args.self_test_reopen_report:
        parser.error("--self-test-reopen-report requires --self-test-dir")
    if args.settings_dir:
        configure_settings_directory(args.settings_dir)
    catalog = discover_catalog(args.catalog)
    plugins_dir = Path(args.plugins_dir).expanduser().resolve() if args.plugins_dir else default_plugins_dir()
    plugins = load_plugins(catalog, plugins_dir)
    inventory = build_plugin_inventory(plugins)
    if args.list:
        print_inventory(inventory)
        return
    if args.legacy_launcher:
        raise SystemExit(run_legacy_gui(inventory, update_url=args.update_url or ""))
    raise SystemExit(
        run_gui(
            inventory,
            update_url=args.update_url or "",
            thumbnail_store_uri=args.thumbnail_store_uri or "",
            inspector_socket=args.inspector_socket or "",
        )
    )
