"""Preview or prepare a Kraken product release from the repository root."""

import argparse
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path

GROUPS = {"breaking": "Несовместимые изменения", "feature": "Добавлено", "fix": "Исправлено"}
FRAGMENT = re.compile(r"([a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*)\.(breaking|feature|fix)\.md")
VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


@dataclass(frozen=True)
class Note:
    path: Path
    kind: str
    line: str


def read_notes(directory: Path) -> list[Note]:
    notes = []
    for path in sorted(directory.iterdir()):
        if path.name == ".gitkeep":
            continue
        match = FRAGMENT.fullmatch(path.name)
        if not match or not path.is_file() or path.is_symlink():
            raise ValueError(f"Неверное имя записи: {path}. Пример: 42.fix.md")
        message = " ".join(path.read_text(encoding="utf-8-sig").split())
        if not message:
            raise ValueError(f"Пустая запись: {path}")
        identifier, kind = match.groups()
        reference = f" (№{identifier})" if identifier.isdecimal() else ""
        notes.append(Note(path, kind, f"- {message}{reference}"))
    return notes


def next_version(current: str, notes: list[Note], bump: str | None) -> str:
    major, minor, patch = map(int, current.split("."))
    kinds = {note.kind for note in notes}
    if bump == "major" or ("breaking" in kinds and major > 0):
        return f"{major + 1}.0.0"
    if kinds.intersection({"breaking", "feature"}):
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def render(version: str, notes: list[Note]) -> str:
    lines = [f"## {version} — {date.today().isoformat()}"]
    for kind, title in GROUPS.items():
        entries = [note.line for note in notes if note.kind == kind]
        if entries:
            lines.extend(["", f"### {title}", "", *entries])
    return "\n".join(lines) + "\n"


def update_version_field(block: str, old: str, new: str) -> str:
    pattern = rf"""(?m)^([ \t]*version[ \t]*=[ \t]*["']){re.escape(old)}(["'][ \t]*(?:\#[^\r\n]*)?\r?$)"""
    result, count = re.subn(pattern, lambda m: m[1] + new + m[2], block)
    if count != 1:
        raise ValueError(f"Ожидалось одно поле version со значением {old}.")
    return result


def release_files(root: Path, current: str, target: str, section: str) -> dict[Path, bytes]:
    # Edit only the owning TOML tables, preserving formatting, other packages and the resolution.
    project = root / "pyproject.toml"
    source = project.read_bytes().decode()
    tables = re.split(r"(?m)(?=^[ \t]*\[)", source)
    for index, table in enumerate(tables):
        if re.match(r"^[ \t]*\[project\][ \t]*(?:#.*)?\r?\n", table):
            tables[index] = update_version_field(table, current, target)
            break
    project_text = "".join(tables)
    if tomllib.loads(project_text)["project"]["version"] != target:
        raise ValueError("Не удалось обновить [project].version.")

    lock = root / "uv.lock"
    lock_text = lock.read_bytes().decode()
    root_packages = [p for p in tomllib.loads(lock_text)["package"] if p["name"] == "kraken"]
    if (
        len(root_packages) != 1
        or root_packages[0]["source"] != {"editable": "."}
        or root_packages[0]["version"] != current
    ):
        raise ValueError("Версия или источник корневого пакета kraken в uv.lock расходится с pyproject.toml.")
    packages = re.split(r"(?m)(?=^\[\[package\]\])", lock_text)
    for index, block in enumerate(packages[1:], start=1):
        fields, separator, subtables = block.partition("\n[")
        if re.search(r'(?m)^name = "kraken"\r?$', fields):
            packages[index] = update_version_field(fields, current, target) + separator + subtables
            break
    else:
        raise ValueError("В uv.lock отсутствует пакет kraken.")
    history = root / "CHANGELOG.md"
    old_history = history.read_bytes().decode()
    heading, sep, body = old_history.partition("\n")
    if not sep or not heading.startswith("# "):
        raise ValueError("CHANGELOG.md должен начинаться с заголовка Markdown.")
    if re.search(rf"(?m)^## {re.escape(target)}(?:\s|$)", body):
        raise ValueError(f"В CHANGELOG.md уже есть версия {target}.")
    newline = "\r\n" if heading.endswith("\r") else "\n"
    updated = heading + sep + newline + section.replace("\n", newline)
    if body.strip():
        updated += newline + body.lstrip("\r\n")
    return {project: project_text.encode(), lock: "".join(packages).encode(), history: updated.encode()}


@contextmanager
def prepare_directory(root: Path) -> Iterator[Path]:
    # Exclusive across processes. A killed process leaves its originals for manual recovery.
    work = root / ".kraken-release"
    try:
        work.mkdir()
    except FileExistsError:
        raise ValueError(f"Подготовка уже выполняется или прервана. Проверьте резервные копии в {work}.") from None
    try:
        yield work
    finally:
        # If restoring originals failed, keep the directory and block a second release.
        if not (work / "applying").exists():
            shutil.rmtree(work)


def apply_release(work: Path, files: dict[Path, bytes], notes: list[Note]) -> None:
    originals = work / "originals"
    root = work.parent
    for path in [*files, *(note.path for note in notes)]:
        backup = originals / path.relative_to(root)
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)
    for path, content in files.items():
        (work / path.name).write_bytes(content)
    marker = work / "applying"
    marker.touch()
    modified = []
    try:
        for path in files:
            (work / path.name).replace(path)
            modified.append(path)
        for note in notes:
            note.path.unlink()
            modified.append(note.path)
    except BaseException:
        for path in reversed(modified):
            shutil.copy2(originals / path.relative_to(root), path)
        marker.unlink()
        raise
    marker.unlink()


def check_branch(root: Path, notes: list[Note], base: str, internal_reason: str) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=root).decode("utf-8")

    ancestor = git("merge-base", "HEAD", base).strip()
    changed = git("diff", "--name-only", "--diff-filter=A", ancestor, "--", "changes")
    untracked = git("ls-files", "--others", "--exclude-standard", "--", "changes")
    if not ({n.path.relative_to(root).as_posix() for n in notes} & set((changed + untracked).splitlines())):
        if not internal_reason.strip():
            raise ValueError("Добавьте запись в changes/ или укажите --internal-reason с пояснением.")


def run(args: argparse.Namespace, root: Path, work: Path | None = None) -> None:
    with (root / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]
    current = project["version"]
    if project["name"] != "kraken" or not VERSION.fullmatch(current):
        raise ValueError("Запустите команду из корня Kraken с версией X.Y.Z.")
    notes = read_notes(root / "changes")
    if args.command == "check":
        if args.base:
            check_branch(root, notes, args.base, args.internal_reason)
        print(f"Записей проверено: {len(notes)}")
        return
    if not notes:
        print(f"Новых записей нет. Текущая версия {current}.")
        return
    breaking = any(note.kind == "breaking" for note in notes)
    if args.bump and not (current.startswith("0.") and breaking):
        raise ValueError("--bump применяется к несовместимому изменению в серии 0.x.")
    target = next_version(current, notes, args.bump)
    section = render(target, notes)
    files = release_files(root, current, target, section)
    print(f"{current} → {target}\n\n{section}")
    if current.startswith("0.") and breaking and not args.bump:
        message = "Для несовместимого изменения в 0.x выберите --bump minor или --bump major."
        if work is not None:
            raise ValueError(message)
        print(message)
    if work is not None:
        apply_release(work, files, notes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preview", "prepare"):
        commands.add_parser(name).add_argument("--bump", choices=("minor", "major"))
    check = commands.add_parser("check")
    check.add_argument("--base", help="Проверить новую запись относительно ветки Git")
    check.add_argument("--internal-reason", default="", help="Причина внутреннего изменения")
    args = parser.parse_args()
    root = Path.cwd()
    try:
        if args.command == "prepare":
            with prepare_directory(root) as work:
                run(args, root, work)
        else:
            run(args, root)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    if sys.platform == "win32" and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.platform == "win32" and not sys.stderr.isatty():
        sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
