# -*- mode: python ; coding: utf-8 -*-

import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

block_cipher = None
_SPEC_DIR = Path(SPECPATH).resolve()
ROOT = next(
    parent
    for parent in (_SPEC_DIR, *_SPEC_DIR.parents)
    if (parent / "pyproject.toml").is_file() and (parent / "plugins").is_dir()
)
PLUGIN = ROOT / "plugins" / "karakal"
_version_text = (PLUGIN / "src" / "karakal" / "version.py").read_text(encoding="utf-8")
APP_VERSION = re.search(r'(?m)^__version__\s*=\s*"([^"]+)"\s*$', _version_text).group(1)
BUILD_NAME = f"karakal-{APP_VERSION}"
ICON = PLUGIN / "src" / "karakal" / "resources" / "icons" / "karakal_light.ico"

datas = collect_data_files("karakal") + collect_data_files("kraken_core")
datas += [(str(PLUGIN / "resources" / "update_client.json"), "resources")]

a = Analysis(
    [str(PLUGIN / "src" / "karakal" / "__main__.py")],
    pathex=[str(PLUGIN / "src"), str(ROOT / "src")],
    binaries=[],
    datas=datas,
    hiddenimports=["karakal"],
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
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name=BUILD_NAME,
)
