"""Build the same locked native library for editable development and wheels."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def build_backend(destination: Path) -> None:
    manifest = ROOT / "rust" / "Cargo.toml"
    local_tools = ROOT.parents[1] / ".cargo" / "kraken-rust" / "bin"
    env = {**os.environ, "PYO3_PYTHON": sys.executable}
    if (local_tools / "cargo.exe").is_file():
        env["PATH"] = str(local_tools) + os.pathsep + env.get("PATH", "")
        env["RUSTC"] = str(local_tools / "rustc.exe")
    cargo = shutil.which("cargo", path=env.get("PATH"))
    if not cargo:
        raise RuntimeError("Building Contour requires Cargo. Install the Kraken Rust toolchain.")
    command = [
        cargo,
        "build",
        "--manifest-path",
        str(manifest),
        "--release",
        "--locked",
        "--message-format=json-render-diagnostics",
    ]
    result = subprocess.run(command, cwd=ROOT, env=env, check=True, stdout=subprocess.PIPE)
    artifacts = [json.loads(line) for line in result.stdout.splitlines()]
    (binary,) = [
        Path(name)
        for item in artifacts
        if item.get("reason") == "compiler-artifact" and item["target"]["name"] == "contour_backend"
        for name in item["filenames"]
        if name.endswith((".dll", ".so", ".dylib"))
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / destination.name
        shutil.copy2(binary, staged)
        staged.replace(destination)


if __name__ == "__main__":
    build_backend(ROOT / "src" / "contour" / "_native" / f"backend{sysconfig.get_config_var('EXT_SUFFIX')}")
