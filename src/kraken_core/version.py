"""Product version for a source checkout, an installed wheel or a frozen app."""

import sys
import tomllib
from importlib.metadata import version
from pathlib import Path


def application_version() -> str:
    package = Path(__file__).resolve().parent
    if getattr(sys, "frozen", False):
        # In-place upgrades can leave several kraken-*.dist-info directories.
        # The Desktop and Server bundles overwrite this one fixed path.
        project = package / "pyproject.toml"
    elif package.parent.name == "src":
        project = package.parent.parent / "pyproject.toml"
    else:
        return version("kraken")
    if project.is_file():
        with project.open("rb") as file:
            return tomllib.load(file)["project"]["version"]
    return version("kraken")


if __name__ == "__main__":
    product = application_version()
    if version("kraken") != product:
        sys.exit("Kraken package metadata is stale. Sync the build environment with uv sync before packaging.")
    print(product)
