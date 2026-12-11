# -*- mode: python ; coding: utf-8 -*-

import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

block_cipher = None
_SPEC_DIR = Path(SPECPATH).resolve()
ROOT = next(
    parent
    for parent in (_SPEC_DIR, *_SPEC_DIR.parents)
    if (parent / "pyproject.toml").is_file() and (parent / "plugins").is_dir()
)
PLUGIN = ROOT / "plugins" / "cartograph"
_version_text = (PLUGIN / "pyproject.toml").read_text(encoding="utf-8")
APP_VERSION = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', _version_text).group(1)
BUILD_NAME = f"Cartograph-{APP_VERSION}"

import cv2

_cv2_dir = Path(cv2.__file__).resolve().parent
binaries = collect_dynamic_libs("cv2")
binaries += [(str(path), "cv2") for path in sorted(_cv2_dir.glob("cv2*.pyd"))]

datas = collect_data_files("cartograph") + collect_data_files("kraken_core") + collect_data_files("cv2")
datas += [(str(PLUGIN / "resources" / "plugin.json"), "plugins/cartograph/resources")]

a = Analysis(
    [str(PLUGIN / "__main__.py")],
    pathex=[str(PLUGIN / "src"), str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=["cartograph", "cv2"],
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
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=["cv2.pyd", "opencv_videoio_ffmpeg*.dll"],
    name=BUILD_NAME,
)
