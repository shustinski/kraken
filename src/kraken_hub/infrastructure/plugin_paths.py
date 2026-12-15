"""Machine-wide plugin registration paths and the source-only debug switch.

These are OS environment/path adapters. They live in infrastructure so the plugin
release logic can read them without reaching into the composition root, while
``kraken_hub.composition.app`` re-exports them to keep its historical import path.
"""

from __future__ import annotations

import os
from pathlib import Path

from kraken_core.runtime import workspace_root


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
