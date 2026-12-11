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
PLUGIN = ROOT / "plugins" / "neuralimage"
_version_text = (PLUGIN / "src" / "neuralimage" / "lib" / "version.py").read_text(encoding="utf-8")
APP_VERSION = re.search(r'(?m)^APP_VERSION\s*=\s*"([^"]+)"\s*$', _version_text).group(1)
BUILD_NAME = f"NeuralImageClient-{APP_VERSION}"

datas = collect_data_files("kraken_core")
datas += [
    (str(PLUGIN / "resources" / "internal"), "."),
    (str(PLUGIN / "resources"), "resources"),
]

a = Analysis(
    [str(PLUGIN / "src" / "neuralimage" / "remote" / "client_main.py")],
    pathex=[str(PLUGIN / "src")],
    binaries=[],
    datas=datas,
    hiddenimports=["neuralimage"],
    hookspath=[str(PLUGIN / "packaging" / "hooks")],
    hooksconfig={},
    runtime_hooks=[str(PLUGIN / "packaging" / "hooks" / "rth_set_workdir.py")],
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
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[str(PLUGIN / "resources" / "internal" / "icon.ico")],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=BUILD_NAME,
)
