"""Product version for a source checkout, an installed wheel or a frozen app."""

import sys
import tomllib
from importlib.metadata import version
from pathlib import Path


def application_version() -> str:
    package = Path(__file__).resolve().parent
    if not getattr(sys, "frozen", False) and package.parent.name == "src":
        project = package.parent.parent / "pyproject.toml"
        if project.is_file():
            with project.open("rb") as file:
                return tomllib.load(file)["project"]["version"]
    # Both PyInstaller specs include the distribution metadata from the build environment.
    return version("kraken")


if __name__ == "__main__":
    product = application_version()
    if version("kraken") != product:
        sys.exit("Kraken package metadata is stale. Sync the build environment with uv sync before packaging.")
    print(product)
