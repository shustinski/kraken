# -*- mode: python ; coding: utf-8 -*-

import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

block_cipher = None
_SPEC_DIR = Path(SPECPATH).resolve()
ROOT = next(
    parent
    for parent in (_SPEC_DIR, *_SPEC_DIR.parents)
    if (parent / "pyproject.toml").is_file() and (parent / "plugins").is_dir()
)
_version_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
APP_VERSION = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', _version_text).group(1)
BUILD_NAME = f"KrakenAdmin-{APP_VERSION}"
ICON = ROOT / "src" / "kraken_core" / "resources" / "icons" / "kraken.ico"

datas = (
    copy_metadata("kraken")
    + collect_data_files("kraken_core")
    + collect_data_files("kraken_admin")
    + collect_data_files("kraken_manager")
    + collect_data_files("kraken_server")
)
datas += [(str(ROOT / "migrations"), "migrations")]

a = Analysis(
    [str(ROOT / "packaging" / "entries" / "admin_entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=datas,
    hiddenimports=["kraken_admin"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "torchvision", "torchaudio", "timm"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=BUILD_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[str(ICON)],
)
gui = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=f"KrakenAdminGUI-{APP_VERSION}",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[str(ICON)],
)
coll = COLLECT(
    exe,
    gui,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name=BUILD_NAME,
)
