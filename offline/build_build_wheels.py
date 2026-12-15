"""Rebuild build-dependency wheels (wheel, pybind11, setuptools) from the UV cache.

``uv.lock`` records runtime dependencies only: ``[build-system] requires`` of the
workspace members are resolved by the PEP 517 build isolation, so ``offline\\build_wheelhouse.py``
never downloads them.  Without those distributions an offline machine cannot build
``kraken``, ``contour`` or ``neuralimage`` from sources.

The UV cache stores unpacked wheels together with the original ``RECORD`` metadata, so the
wheel can be repacked from the cache contents and verified against the same hashes PyPI
published.  Files are written next to the wheelhouse of the offline kit.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
import sys
import zipfile
from pathlib import Path

DIST_INFO_RE = re.compile(r"^(?P<name>[A-Za-z0-9_.]+)-(?P<version>[^-]+)\.dist-info$")


def sha256_urlsafe(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode()


def find_archives(cache: Path, wanted: set[str]) -> dict[str, Path]:
    """Возвращает {нормализованное имя: каталог распакованного колеса} (максимальная версия)."""
    best: dict[str, tuple[tuple[int, ...], Path]] = {}
    for archive in sorted((cache / "archive-v0").iterdir()):
        if not archive.is_dir():
            continue
        for child in sorted(archive.iterdir()):
            match = DIST_INFO_RE.match(child.name)
            if not match or not child.is_dir():
                continue
            name = re.sub(r"[-_.]+", "-", match.group("name")).lower()
            if name not in wanted:
                continue
            version = tuple(int(part) if part.isdigit() else 0 for part in
                            re.findall(r"\d+", match.group("version")))
            if name not in best or version > best[name][0]:
                best[name] = (version, archive)
    return {name: archive for name, (version, archive) in best.items()}


def wheel_tag(archive: Path, dist_info: Path) -> str:
    for line in (dist_info / "WHEEL").read_text(encoding="utf-8").splitlines():
        if line.lower().startswith("tag:"):
            return line.split(":", 1)[1].strip()
    raise SystemExit(f"В {dist_info / 'WHEEL'} нет тега сборки")


def repack(archive: Path, dist_info: Path, out_dir: Path) -> Path:
    entries: list[tuple[str, Path]] = []
    for record_line in (dist_info / "RECORD").read_text(encoding="utf-8").splitlines():
        if not record_line.strip():
            continue
        path = record_line.split(",", 1)[0]
        source = archive / Path(path.replace("/", "\\"))
        if not source.is_file():
            raise SystemExit(f"В кэше нет файла, указанного в RECORD: {source}")
        entries.append((path, source))

    if not any(path.endswith("RECORD") for path, _ in entries):
        raise SystemExit(f"RECORD не перечисляет собственный файл: {dist_info}")

    for path, source in entries:
        declared = next(
            (part for part in
             (dist_info / "RECORD").read_text(encoding="utf-8").splitlines()
             if part.split(",", 1)[0] == path),
            "",
        )
        fields = declared.split(",")
        if len(fields) == 3 and fields[1]:
            expected_hash, expected_size = fields[1], int(fields[2])
            actual_hash = sha256_urlsafe(source)
            actual_size = source.stat().st_size
            if expected_hash != f"sha256={actual_hash}" or expected_size != actual_size:
                raise SystemExit(
                    f"Содержимое не совпадает с RECORD: {path} "
                    f"(ожидалось {expected_hash}/{expected_size}, "
                    f"фактически sha256={actual_hash}/{actual_size})"
                )

    name = re.sub(r"-\d[^-]*\.dist-info$", "", dist_info.name)
    name = re.sub(r"[-_.]+", "_", name)
    version = DIST_INFO_RE.match(dist_info.name)["version"]
    target = out_dir / f"{name}-{version}-{wheel_tag(archive, dist_info)}.whl"
    out_dir.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()

    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as wheel:
        for path, source in entries:
            wheel.write(source, path)

    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    print(f"{target.name}\t{target.stat().st_size}\tsha256:{digest.hexdigest()}")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="каталог кэша UV")
    parser.add_argument("--out-dir", type=Path, required=True, help="куда записать колёса")
    parser.add_argument("--package", action="append", required=True,
                        help="имя пакета сборки, повторяется несколько раз")
    args = parser.parse_args()

    wanted = {re.sub(r"[-_.]+", "-", name).lower() for name in args.package}
    cache = args.cache.resolve()
    if not (cache / "archive-v0").is_dir():
        raise SystemExit(f"В кэше нет archive-v0: {cache}")

    archives = find_archives(cache, wanted)
    missing = sorted(wanted - set(archives))
    if missing:
        raise SystemExit(f"В кэше нет распакованных колёс для: {', '.join(missing)}")

    for name in sorted(archives):
        archive = archives[name]
        dist_info = next(child for child in archive.iterdir() if DIST_INFO_RE.match(child.name))
        repack(archive, dist_info, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
