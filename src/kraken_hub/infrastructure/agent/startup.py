"""Bring this PC's configured compute workers online when the interface launches."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

# Plugins that can run headless background compute on this PC.
COMPUTE_PLUGINS: tuple[str, ...] = ("contour", "neuralimage")


def compute_profile_path(agent_data_dir: Path, plugin_id: str) -> Path:
    """The saved compute profile for one plugin under the agent data directory."""
    return Path(agent_data_dir) / "compute" / plugin_id / "profile.json"


def start_configured_compute_daemons(
    agent_data_dir: Path,
    *,
    plugins: Sequence[str] = COMPUTE_PLUGINS,
    profile_loader: Callable[[Path, str], Any] | None = None,
    start: Callable[[str, Path, Path], int] | None = None,
) -> list[dict[str, Any]]:
    """Start one daemon per valid plugin profile; skip plugins without one.

    A profile exists only after the user configures "Вычисления на этом ПК" in the
    Performers page, so its presence is the opt-in for background compute. Each
    profile is validated and its machine token checked before launch, so a broken
    profile is reported instead of spawning a daemon that only fails on announce.
    The daemon owns a machine-wide gate, so launching one that already runs (for
    example from Windows sign-in autostart) is harmless.

    Returns one entry per plugin that had a profile: ``{"plugin_id", "pid"}`` when
    a daemon was launched, or ``{"plugin_id", "error"}`` when it could not start.
    """
    from kraken_agent.compute_daemon import DaemonProfile, start_daemon

    load = profile_loader or (lambda path, plugin: DaemonProfile.load(path, plugin))
    launch = start or start_daemon
    agent_data_dir = Path(agent_data_dir)
    outcomes: list[dict[str, Any]] = []
    for plugin_id in plugins:
        path = compute_profile_path(agent_data_dir, plugin_id)
        if not path.is_file():
            continue
        try:
            load(path, plugin_id).token()
        except (OSError, ValueError, KeyError) as exc:
            outcomes.append({"plugin_id": plugin_id, "error": str(exc)})
            continue
        try:
            outcomes.append({"plugin_id": plugin_id, "pid": launch(plugin_id, path, agent_data_dir)})
        except (OSError, ValueError, RuntimeError) as exc:
            outcomes.append({"plugin_id": plugin_id, "error": str(exc)})
    return outcomes


__all__ = ["COMPUTE_PLUGINS", "compute_profile_path", "start_configured_compute_daemons"]
