"""Startup of configured compute workers when the interface launches."""

from pathlib import Path

from kraken_hub.infrastructure.agent.startup import (
    compute_profile_path,
    start_configured_compute_daemons,
)


class _FakeProfile:
    def __init__(self, *, token: str = "tok") -> None:
        self._token = token

    def token(self) -> str:
        if not self._token:
            raise ValueError("no machine token")
        return self._token


def _touch_profile(root: Path, plugin: str) -> Path:
    path = compute_profile_path(root, plugin)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}", encoding="utf-8")
    return path


def test_profile_path_layout(tmp_path: Path) -> None:
    assert compute_profile_path(tmp_path, "neuralimage") == tmp_path / "compute" / "neuralimage" / "profile.json"


def test_no_profiles_starts_nothing(tmp_path: Path) -> None:
    started: list[tuple[str, Path, Path]] = []
    outcomes = start_configured_compute_daemons(
        tmp_path,
        profile_loader=lambda path, plugin: _FakeProfile(),
        start=lambda plugin, path, data: started.append((plugin, path, data)) or 1,
    )
    assert outcomes == []
    assert started == []


def test_only_existing_profiles_start(tmp_path: Path) -> None:
    contour = _touch_profile(tmp_path, "contour")
    started: list[tuple[str, Path]] = []

    def start(plugin: str, path: Path, data: Path) -> int:
        started.append((plugin, path))
        return 4242

    outcomes = start_configured_compute_daemons(
        tmp_path,
        profile_loader=lambda path, plugin: _FakeProfile(),
        start=start,
    )
    assert started == [("contour", contour)]
    assert outcomes == [{"plugin_id": "contour", "pid": 4242}]


def test_invalid_profile_reported_not_started(tmp_path: Path) -> None:
    _touch_profile(tmp_path, "contour")
    _touch_profile(tmp_path, "neuralimage")

    def loader(path: Path, plugin: str) -> _FakeProfile:
        # A profile whose machine token cannot be resolved must not launch a worker.
        return _FakeProfile(token="" if plugin == "neuralimage" else "tok")

    started: list[str] = []
    outcomes = start_configured_compute_daemons(
        tmp_path,
        profile_loader=loader,
        start=lambda plugin, path, data: started.append(plugin) or 1,
    )
    assert started == ["contour"]
    by_plugin = {entry["plugin_id"]: entry for entry in outcomes}
    assert by_plugin["contour"]["pid"] == 1
    assert "error" in by_plugin["neuralimage"]


def test_launch_failure_is_captured(tmp_path: Path) -> None:
    _touch_profile(tmp_path, "contour")

    def start(plugin: str, path: Path, data: Path) -> int:
        raise RuntimeError("daemon already running")

    outcomes = start_configured_compute_daemons(
        tmp_path,
        profile_loader=lambda path, plugin: _FakeProfile(),
        start=start,
    )
    assert outcomes == [{"plugin_id": "contour", "error": "daemon already running"}]
