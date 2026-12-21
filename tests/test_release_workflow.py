import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "release.py"


@pytest.fixture
def checkout(tmp_path):
    (tmp_path / "changes").mkdir()
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "kraken"\nversion = "0.1.1"  # product\n[tool.other]\nversion = "0.1.1"\n'
    )
    (tmp_path / "uv.lock").write_text(
        'version = 1\n[[package]]\nname = "plugin"\nversion = "0.1.1"\n'
        '[[package]]\nname = "kraken"\nversion = "0.1.1"\nsource = { editable = "." }\n'
    )
    (tmp_path / "CHANGELOG.md").write_text("# Kraken\n\n## 0.1.1\n\nEarlier release.\n")
    return tmp_path


def release(root, *args, ok=True):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert (result.returncode == 0) == ok, result.stderr or result.stdout
    return result.stdout + result.stderr


def snapshot(root):
    return {f.relative_to(root): f.read_bytes() for f in root.rglob("*") if f.is_file()}


@pytest.mark.parametrize(("kind", "expected"), [("feature", "0.2.0"), ("fix", "0.1.2")])
def test_preview_and_repeatable_prepare(checkout, kind, expected):
    notes = checkout / "changes"
    (notes / "42.fix.md").write_text("Contour показывает первый кадр.", encoding="utf-8")
    (notes / f"work-filter.{kind}.md").write_text("Фильтр списка работ.", encoding="utf-8")
    before = snapshot(checkout)
    preview = release(checkout, "preview")
    assert expected in preview and "№42" in preview
    assert snapshot(checkout) == before
    release(checkout, "prepare")
    project = tomllib.loads((checkout / "pyproject.toml").read_text())
    assert project["project"]["version"] == expected
    assert project["tool"]["other"]["version"] == "0.1.1"
    packages = tomllib.loads((checkout / "uv.lock").read_text())["package"]
    assert [p["version"] for p in packages] == ["0.1.1", expected]
    history = (checkout / "CHANGELOG.md").read_text(encoding="utf-8")
    assert history.index(expected) < history.index("Earlier release.")
    assert history.count("Contour показывает") == 1 and "№42" in history
    assert not list(notes.glob("*.md"))
    prepared = snapshot(checkout)
    release(checkout, "prepare")
    assert snapshot(checkout) == prepared


def test_invalid_fragment_leaves_checkout_untouched(checkout):
    (checkout / "changes" / "41.featre.md").write_text("New thing")
    before = snapshot(checkout)
    assert "41.featre.md" in release(checkout, "prepare", ok=False)
    assert snapshot(checkout) == before


def test_breaking_release_requires_explicit_pre_1_policy(checkout):
    (checkout / "changes" / "db.breaking.md").write_text("Migrate first.")
    assert "Migrate first" in release(checkout, "preview")
    before = snapshot(checkout)
    release(checkout, "prepare", ok=False)
    assert snapshot(checkout) == before
    release(checkout, "prepare", "--bump", "major")
    assert 'version = "1.0.0"' in (checkout / "pyproject.toml").read_text()


def test_public_runtime_version_matches_project():
    from kraken_hub.composition.app import application_version
    from kraken_manager import __version__

    expected = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert __version__ == application_version() == expected


def test_frozen_version_uses_current_bundle_even_with_previous_install_metadata(tmp_path, monkeypatch):
    from kraken_core import version

    package = tmp_path / "kraken_core"
    package.mkdir()
    (package / "pyproject.toml").write_text('[project]\nversion = "0.3.1"\n')
    monkeypatch.setattr(version, "__file__", str(package / "version.py"))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(version, "version", lambda _: "0.2.0")
    assert version.application_version() == "0.3.1"


def test_prepare_rolls_back_if_fragment_cannot_be_removed(checkout, monkeypatch):
    from scripts.release import main

    note = checkout / "changes" / "43.fix.md"
    note.write_text("First frame.")
    before = snapshot(checkout)
    original_unlink = Path.unlink

    def fail_for_note(path, *args, **kwargs):
        if path == note:
            raise PermissionError("File is in use")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_for_note)
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(sys, "argv", ["release.py", "prepare"])
    assert main() == 1
    assert snapshot(checkout) == before


def test_partial_release_or_concurrent_writer_blocks_prepare(checkout):
    (checkout / ".kraken-release").mkdir()
    before = snapshot(checkout)
    assert ".kraken-release" in release(checkout, "prepare", ok=False)
    assert snapshot(checkout) == before


def test_branch_check_requires_own_note_or_reason(checkout):
    def git(*args):
        subprocess.run(["git", *args], cwd=checkout, check=True, capture_output=True)

    (checkout / "changes" / "other.fix.md").write_text("Earlier change.")
    git("init", "-b", "main")
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@localhost", "commit", "-m", "Base")
    release(checkout, "check", "--base", "main", ok=False)
    release(checkout, "check", "--base", "main", "--internal-reason", "Tests only")
    (checkout / "changes" / "new.fix.md").write_text("Another change.")
    release(checkout, "check", "--base", "main")
    git("add", "changes/new.fix.md")
    release(checkout, "check", "--base", "main")


def test_stale_lock_fails_without_changing_the_release(checkout):
    (checkout / "changes" / "43.fix.md").write_text("First frame.")
    lock = checkout / "uv.lock"
    lock.write_text(lock.read_text().replace('version = "0.1.1"', 'version = "0.1.0"'))
    before = snapshot(checkout)
    release(checkout, "prepare", ok=False)
    assert snapshot(checkout) == before
