# ruff: noqa: F821 - PyInstaller injects its build API and DISTPATH into spec files

import os
import shutil
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

kraken_icon = "../src/kraken_core/resources/icons/kraken.ico"

common_hidden = (
    collect_submodules("kraken_server")
    + collect_submodules("kraken_admin")
    + collect_submodules("kraken_manager")
    + collect_submodules("sqlalchemy.dialects.postgresql")
    + collect_submodules("psycopg")
    + collect_submodules("alembic")
    + ["contour.resources", "contour._native.backend"]
)
common_datas = copy_metadata("kraken") + [("../migrations", "migrations")] + collect_data_files("kraken_core") + collect_data_files("kraken_manager") + collect_data_files("kraken_admin")
common_datas += collect_data_files("contour", includes=["resources/ui_texts_*.json"])
common_datas += [("../pyproject.toml", "kraken_core"), ("../plugins/contour/THIRD_PARTY_NOTICES.md", "contour")]
# Keep the reachable headless Contour CIF codec for native vector stitching.
worker_packages = ["torch", "torchvision", "timm", "tensorflow", "jax", "jaxlib",
                   "cv2", "matplotlib", "pandas", "sklearn",
                   "neuralimage", "karakal", "krona", "csliser", "kategb",
                   "contour.widget", "contour.application", "contour.view", "contour.presentation"]

server_analysis = Analysis(
    ["entries/server_entry.py"],
    pathex=[".."],
    binaries=[],
    datas=common_datas,
    hiddenimports=common_hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=["PyQt6", *worker_packages],
    noarchive=False,
)
server_pyz = PYZ(server_analysis.pure)
server_exe = EXE(
    server_pyz,
    server_analysis.scripts,
    [],
    exclude_binaries=True,
    name="KrakenServer",
    icon=kraken_icon,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
)

admin_analysis = Analysis(
    ["entries/admin_entry.py"],
    pathex=[".."],
    binaries=[],
    datas=common_datas,
    hiddenimports=common_hidden,
    hookspath=[],
    runtime_hooks=[],
    # The local administrator opens its Qt application when no CLI command is
    # supplied. Its UI must ship even though the Server process is headless.
    excludes=worker_packages,
    noarchive=False,
)
admin_pyz = PYZ(admin_analysis.pure)
admin_exe = EXE(
    admin_pyz,
    admin_analysis.scripts,
    [],
    exclude_binaries=True,
    name="KrakenAdmin",
    icon=kraken_icon,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
)

admin_gui = EXE(
    admin_pyz,
    admin_analysis.scripts,
    [],
    exclude_binaries=True,
    name="KrakenAdminGUI",
    icon=kraken_icon,
    console=False,
)

coll = COLLECT(
    server_exe,
    server_analysis.binaries,
    server_analysis.datas,
    admin_exe,
    admin_gui,
    admin_analysis.binaries,
    admin_analysis.datas,
    strip=False,
    upx=True,
    name="KrakenServer",
)

portable_root = Path(DISTPATH) / "KrakenServer"
cargo_target = Path(os.environ.get("CARGO_TARGET_DIR", "../blob_gateway/target"))
blob_gateway = cargo_target / "release" / "kraken-blob-gateway.exe"
if not blob_gateway.is_file():
    raise FileNotFoundError("Build blob_gateway with cargo --release before packaging Kraken Server")
shutil.copy2(blob_gateway, portable_root / "KrakenBlobGateway.exe")
shutil.copytree("scripts", portable_root / "scripts", dirs_exist_ok=True)
shutil.copytree("config", portable_root / "config", dirs_exist_ok=True)
