"""Products distributed by the Kraken update server and local publisher."""

import re
from pathlib import Path

UPDATE_FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")

UPDATE_PRODUCTS = {
    "kraken-hub": "Kraken Hub (Desktop)",
    "contour": "Contour",
    "neuralimage": "NeuralImage",
    "karakal": "Karakal",
    "krona": "Krona",
    "csliser": "CSliser",
    "kategb": "KateGB",
    "cartograph": "Cartograph",
}


def valid_distribution_manifest(payload: object, directory: Path) -> bool:
    if not isinstance(payload, dict) or not str(payload.get("version", "")).strip():
        return False
    releases = payload.get("releases", [])
    if not isinstance(releases, list):
        return False
    candidates = [payload, *releases] if releases else [payload]
    for release in candidates:
        if not isinstance(release, dict):
            return False
        filename = release.get("download_url")
        if not filename:
            if release is payload and releases:
                continue
            return False
        digest = release.get("sha256", payload.get("sha256"))
        if (
            not isinstance(filename, str)
            or not UPDATE_FILENAME.fullmatch(filename)
            or not isinstance(digest, str)
            or not _SHA256.fullmatch(digest)
        ):
            return False
        installer = (directory / filename).resolve()
        if not installer.is_relative_to(directory) or not installer.is_file():
            return False
    return True
