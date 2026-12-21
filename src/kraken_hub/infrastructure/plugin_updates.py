"""Release discovery and installation for the local Hub plugin inventory."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from kraken_core.plugins import (
    PluginMetadata,
    load_plugin_metadata_from_directory,
    merge_plugin_metadata,
    scan_plugin_directory,
    scan_windows_plugin_registry,
)
from kraken_core.runtime import current_platform
from kraken_core.updater import (
    ReleaseInfo,
    compare_versions,
    download_update_installer,
    fetch_update_info,
    select_platform_release,
)
from kraken_hub.infrastructure.plugin_paths import registered_plugins_dir, source_plugins_only


@dataclass(frozen=True)
class LocalPlugin:
    plugin: PluginMetadata
    installed: bool
    version: str = ""
    from_source: bool = False


def local_plugin(plugin: PluginMetadata) -> LocalPlugin:
    if source_plugins_only():
        registrations: list[PluginMetadata] = []
    else:
        registrations = scan_windows_plugin_registry() + scan_plugin_directory(registered_plugins_dir())
    for entry in registrations:
        if entry.id == plugin.id and Path(entry.executable_for().path).is_file():
            return LocalPlugin(
                merge_plugin_metadata(entry, plugin), True, entry.version if entry.version != "0.0.0" else ""
            )
    if plugin.executable_for().path:
        return LocalPlugin(plugin, Path(plugin.executable_for().path).is_file())
    if getattr(sys, "frozen", False) and not source_plugins_only():
        # Python packages included with Desktop are not standalone applications.
        return LocalPlugin(plugin, False)
    if plugin.source_dir:
        source = load_plugin_metadata_from_directory(Path(plugin.source_dir))
        if source and source.id == plugin.id and source.version != "0.0.0":
            return LocalPlugin(plugin, True, source.version, from_source=True)
    try:
        return LocalPlugin(plugin, True, metadata.version(plugin.id))
    except metadata.PackageNotFoundError:
        return LocalPlugin(plugin, False)


@dataclass(frozen=True)
class PluginRelease:
    local: LocalPlugin
    source: str
    release: ReleaseInfo | None
    status: str

    @property
    def selectable(self) -> bool:
        return bool(
            self.release
            and self.local.plugin.enabled
            and (
                not self.local.installed
                or self.local.version
                and compare_versions(self.release.version, self.local.version) > 0
            )
        )


def check_release(plugin: PluginMetadata, server_url: str) -> PluginRelease:
    local = local_plugin(plugin)
    source = plugin.update_manifest_for()
    if not source and server_url and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", plugin.id):
        source = f"{server_url.rstrip('/')}/api/v1/updates/{plugin.id}/stable/version.json"
    if not source:
        return PluginRelease(local, "", None, "Источник не настроен")
    info = fetch_update_info(source)
    if info is None:
        return PluginRelease(local, source, None, "Нет сведений о выпуске. Проверьте публикацию и доступ к серверу.")
    release = select_platform_release(info)
    if not release or current_platform() not in plugin.platforms:
        return PluginRelease(local, source, None, "Нет выпуска для этой системы")
    if not release.download_url or not re.fullmatch("[0-9a-f]{64}", release.sha256):
        return PluginRelease(local, source, None, "В манифесте отсутствует установщик или SHA-256")
    if not plugin.enabled:
        status = "Плагин отключён в каталоге"
    elif not local.installed:
        status = "Доступна установка"
    elif not local.version:
        status = "Установленная версия неизвестна"
    else:
        order = compare_versions(release.version, local.version)
        status = (
            "Есть обновление" if order > 0 else "Установлена более новая версия" if order < 0 else "Актуальная версия"
        )
    return PluginRelease(local, source, release, status)


def run_installer(path: Path) -> None:
    try:
        subprocess.run([str(path)], check=True)
    except OSError as exc:
        if os.name != "nt" or getattr(exc, "winerror", None) != 740:
            raise
        # Invoke Windows elevation only when requested by the installer's manifest.
        powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        subprocess.run(
            [
                str(powershell),
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "$ErrorActionPreference='Stop'; $p=Start-Process -FilePath $env:KRAKEN_INSTALL_FILE "
                "-Verb RunAs -Wait -PassThru; exit $p.ExitCode",
            ],
            env={**os.environ, "KRAKEN_INSTALL_FILE": str(path)},
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )


def install_release(state: PluginRelease) -> LocalPlugin:
    release = state.release
    if not state.selectable or release is None:
        raise ValueError("Версия недоступна для установки")
    with tempfile.TemporaryDirectory(prefix="kraken-plugin-") as directory:
        installer = download_update_installer(
            release,
            app_id=state.local.plugin.id,
            manifest_url=state.source,
            target_dir=Path(directory),
        )
        current = local_plugin(state.local.plugin)
        if (current.installed, current.version) != (state.local.installed, state.local.version):
            raise ValueError("Локальная установка изменилась. Проверьте обновления ещё раз.")
        run_installer(installer)
    local = local_plugin(state.local.plugin)
    if not local.installed or not local.version or compare_versions(local.version, release.version) != 0:
        raise ValueError(
            f"После установки ожидалась версия {release.version}, обнаружена {local.version or 'неизвестная'}"
        )
    return local
