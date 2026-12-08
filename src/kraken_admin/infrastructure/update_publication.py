"""Publish a Windows installer to the configured read-only distribution endpoint."""

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from kraken_core.safe_files import contained_path, replace_atomic_with_retry
from kraken_core.update_products import UPDATE_PRODUCTS, valid_distribution_manifest
from kraken_manager.infrastructure.filesystem._atomic import atomic_write_json, fsync_directory
from kraken_manager.infrastructure.filesystem.locking import ProjectLockTimeout, kernel_file_gate


def _manifest(path: Path, release: dict[str, str], channel: str, notes: str) -> dict:
    retained = []
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8-sig"))
        if not valid_distribution_manifest(previous, path.parent):
            raise ValueError(f"Некорректный опубликованный манифест: {path}")
        entries = previous.get("releases", [])
        for item in entries or [previous]:
            digest = item.get("sha256", previous.get("sha256", ""))
            if str(item.get("platform", "")).lower() not in ("", "windows"):
                retained.append({**item, "sha256": digest})
            elif item.get("version", previous["version"]) == release["version"] and digest.lower() != release["sha256"]:
                raise ValueError("Для этой версии уже опубликован другой установщик. Укажите новый номер версии.")
    return {"version": release["version"], "channel": channel, "release_notes": notes, "releases": [release, *retained]}


def publish_update(root: Path, product: str, channel: str, version: str, installer: Path, notes: str) -> Path:
    version, notes = version.strip(), notes.strip()
    if product not in UPDATE_PRODUCTS or channel not in ("stable", "beta"):
        raise ValueError("Выберите продукт и канал публикации.")
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}", version) or len(version) > 60:
        raise ValueError("Введите номер версии, например 1.2.3. Канал выбирается отдельно.")
    if not notes:
        raise ValueError("Введите список изменений.")
    if installer.suffix.lower() != ".exe" or not installer.is_file():
        raise ValueError("Выберите существующий установщик Windows (.exe).")
    base = root.resolve()
    base.mkdir(parents=True, exist_ok=True)
    directory = contained_path(base, (product, channel))
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with (
            kernel_file_gate(directory / ".publication.lock"),
            TemporaryDirectory(dir=directory, prefix=".publish-") as tmp,
        ):
            manifest = contained_path(directory, ("version.json",))
            target = contained_path(directory, (f"{product}-{version}-windows.exe",))
            staged = Path(tmp) / "installer.exe"
            digest = hashlib.sha256()
            with installer.open("rb") as src, staged.open("wb") as dst:
                while block := src.read(1024 * 1024):
                    dst.write(block)
                    digest.update(block)
                if dst.tell() == 0:
                    raise ValueError("Установщик пуст.")
                dst.flush()
                os.fsync(dst.fileno())
            release = {
                "version": version,
                "platform": "windows",
                "download_url": target.name,
                "sha256": digest.hexdigest(),
            }
            payload = _manifest(manifest, release, channel, notes)
            if target.exists():
                with target.open("rb") as existing:
                    if hashlib.file_digest(existing, "sha256").digest() != digest.digest():
                        raise ValueError("Для этой версии уже существует другой установщик.")
            else:
                replace_atomic_with_retry(staged, target)
                fsync_directory(directory)
            atomic_write_json(manifest, payload)
    except ProjectLockTimeout as error:
        raise ValueError("Для этого продукта и канала уже выполняется публикация.") from error
    return manifest
