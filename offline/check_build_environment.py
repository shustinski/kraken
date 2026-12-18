"""Контроль готовности окружения сборки ПК 4_1_4_6.

Проверяет, что пакеты изделия установлены, нативное расширение Contour собрано,
а PyInstaller и компилятор доступны для сборки дистрибутивов. Завершается с нулевым
кодом, если окружение пригодно для сборки.
"""

from __future__ import annotations

import importlib.metadata as metadata
import shutil
import sys
from pathlib import Path

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    print(("  ok   " if condition else "  ОШИБК") + " " + message)
    if not condition:
        FAILURES.append(message)


def version_of(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return ""


print(f"Python {sys.version.split()[0]}: {sys.executable}")
if sys.version_info < (3, 14) or sys.version_info >= (3, 15):
    check(False, "требуется интерпретатор CPython 3.14")
else:
    check(True, "интерпретатор CPython 3.14")

for distribution in ("kraken", "contour", "neuralimage", "PyQt6", "numpy",
                     "opencv-python", "scikit-image", "torch", "torchvision"):
    found = version_of(distribution)
    check(bool(found), f"{distribution}: {found or 'НЕ УСТАНОВЛЕН'}")

try:
    from contour._native import multi_separator  # noqa: F401
except ImportError as error:
    check(False, f"нативное расширение contour._native.multi_separator: {error}")
else:
    check(True, "contour._native.multi_separator импортируется")

try:
    from contour._native import backend
except ImportError as error:
    check(False, f"contour._native.backend: {error}")
else:
    check(backend.chunk_ranges(1, 1, 1) == [(0, 1)], "Contour Rust backend")


def tool_path(command: str) -> str:
    """Путь к исполняемому файлу инструмента сборки.

    Инструмент ищется сначала в PATH, затем в каталоге запуска Python (для Windows —
    рядом с python.exe окружения сборки). Это нужно, потому что контроль допустимо
    запускать прямо окружением (`...\\.venv\\Scripts\\python.exe контроль`), не активируя
    окружение: в этом случае каталог Scripts в PATH отсутствует, а pyinstaller.exe там.
    """
    found = shutil.which(command)
    if found:
        return found
    suffix = ".exe" if sys.platform.startswith("win") else ""
    candidate = Path(sys.executable).resolve().parent / f"{command}{suffix}"
    return str(candidate) if candidate.is_file() else ""


for command in ("pyinstaller", "python"):
    location = tool_path(command)
    check(bool(location), f"команда '{command}' доступна{': ' + location if location else ' — НЕ НАЙДЕНА'}")

try:
    import torch
except ImportError as error:
    check(False, f"torch не импортируется: {error}")
else:
    available = bool(torch.cuda.is_available())
    print(f"  torch {torch.__version__}: сборка CUDA {torch.version.cuda}, CUDA доступна: {available}")
    if available:
        for index in range(torch.cuda.device_count()):
            device = torch.cuda.get_device_properties(index)
            print(f"    GPU {index}: {device.name}, {device.total_memory / 2**30:.1f} ГиБ, "
                  f"вычислительная способность {device.major}.{device.minor}")
    else:
        print("    примечание: без доступного CUDA NeuralImage работает в режиме ЦП")

if FAILURES:
    print(f"\nОкрушение НЕ готово: проблем {len(FAILURES)}")
    sys.exit(1)
print("\nОкружение сборки готово")
