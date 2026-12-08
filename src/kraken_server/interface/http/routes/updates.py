"""Public read-only distribution of operator-published update files."""

from __future__ import annotations

import os
import json
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse

from kraken_core.update_products import UPDATE_FILENAME, UPDATE_PRODUCTS, valid_distribution_manifest
from kraken_server.interface.http.prefix import API_PREFIX

def _valid_manifest(path: Path, directory: Path) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, UnicodeError):
        return False
    return valid_distribution_manifest(payload, directory)


def _valid_plugin_catalog(path: Path) -> bool:
    """A published plugins.json must be the catalog shape Hub reads: plugin objects with an id."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, UnicodeError):
        return False
    plugins = payload.get("plugins") if isinstance(payload, dict) else None
    if not isinstance(plugins, list):
        return False
    return all(isinstance(item, dict) and str(item.get("id", "")).strip() for item in plugins)


_JSON_FILES = {"version.json": _valid_manifest, "plugins.json": lambda path, _directory: _valid_plugin_catalog(path)}


def register(app: object) -> None:
    @app.get(f"{API_PREFIX}/updates/{{product}}/{{channel}}/{{filename}}")
    def read_update_file(product: str, channel: str, filename: str) -> FileResponse:
        root = os.getenv("KRAKEN_UPDATES_ROOT", "").strip()
        if not root or product not in UPDATE_PRODUCTS or not UPDATE_FILENAME.fullmatch(channel) or not UPDATE_FILENAME.fullmatch(filename):
            raise HTTPException(status_code=404)
        resolved_root = Path(root).resolve()
        directory = (resolved_root / product / channel).resolve()
        target = (directory / filename).resolve()
        if not directory.is_relative_to(resolved_root) or not target.is_relative_to(directory) or not target.is_file():
            raise HTTPException(status_code=404)
        validate = _JSON_FILES.get(filename)
        if validate is not None and not validate(target, directory):
            raise HTTPException(status_code=404)
        return FileResponse(
            target, media_type="application/json" if validate is not None else "application/octet-stream"
        )
