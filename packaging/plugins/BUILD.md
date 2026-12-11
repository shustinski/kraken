# Сборка плагинов: PyInstaller и Inno Setup

Команды ниже полные, с абсолютными путями. Их можно вставлять в PowerShell целиком. Каждый spec сам читает номер версии из исходника и называет каталог приложения `Имя-<версия>`.

PyTorch входит только в `NeuralImage.spec`. Остальные spec его исключают.

Локальные `plugins/<плагин>/packaging/*.spec` перенаправляют на файлы из этого каталога.

## Contour

Версия: `plugins/contour/src/contour/__version__.py`

```powershell
$version = [regex]::Match((Get-Content -Raw D:\code\kraken\plugins\contour\src\contour\__version__.py), '(?m)^__version__\s*=\s*"([^"]+)"').Groups[1].Value
python -m PyInstaller --noconfirm --clean --distpath D:\code\kraken\plugins\contour\dist --workpath D:\code\kraken\plugins\contour\build D:\code\kraken\packaging\plugins\Contour.spec
& "C:\Program Files\Inno Setup 7\ISCC.exe" /DMyAppVersion=$version "/DMyAppDistDir=D:\code\kraken\plugins\contour\dist\Contour-$version" D:\code\kraken\plugins\contour\packaging\Contour.iss
```

Приложение: `D:\code\kraken\plugins\contour\dist\Contour-<версия>\Contour-<версия>.exe`.

Установщик: `D:\code\kraken\plugins\contour\dist\installer\Contour-setup-<версия>.exe`. Он забирает каталог `Contour-<версия>`. Старый `dist\Contour\Contour.exe` и копия в `C:\Program Files\Contour\Polygon Widget` Pillow не содержат: там остаётся только папка `PIL` с `.pyd`, и запуск падает с `cannot import name 'Image' from 'PIL'`.

## CSliser

Версия: `plugins/csliser/src/csliser/__init__.py`

```powershell
$version = [regex]::Match((Get-Content -Raw D:\code\kraken\plugins\csliser\src\csliser\__init__.py), '(?m)^__version__\s*=\s*"([^"]+)"').Groups[1].Value
python -m PyInstaller --noconfirm --clean --distpath D:\code\kraken\plugins\csliser\dist --workpath D:\code\kraken\plugins\csliser\build D:\code\kraken\packaging\plugins\CSliser.spec
& "C:\Program Files\Inno Setup 7\ISCC.exe" /DMyAppVersion=$version "/DMyAppDistDir=D:\code\kraken\plugins\csliser\dist\CSliser-$version" D:\code\kraken\plugins\csliser\packaging\CSliser.iss
```

В каталоге `CSliser-<версия>` два файла: `CSliser-<версия>.exe` и `CSliserCli-<версия>.exe`. Установщик пишется рядом со сценарием Inno Setup.

## NeuralImage

Версия: `plugins/neuralimage/src/neuralimage/lib/version.py` (`APP_VERSION`). В эту сборку входит PyTorch.

```powershell
$version = [regex]::Match((Get-Content -Raw D:\code\kraken\plugins\neuralimage\src\neuralimage\lib\version.py), '(?m)^APP_VERSION\s*=\s*"([^"]+)"').Groups[1].Value
python -m PyInstaller --noconfirm --clean --distpath D:\code\kraken\plugins\neuralimage\dist --workpath D:\code\kraken\plugins\neuralimage\build D:\code\kraken\packaging\plugins\NeuralImage.spec
& "C:\Program Files\Inno Setup 7\ISCC.exe" /DAppVersion=$version "/DBuildDir=D:\code\kraken\plugins\neuralimage\dist\NeuralImage-$version" D:\code\kraken\plugins\neuralimage\packaging\NeuralImageInstaller.iss
```

## NeuralImage Client

Та же версия, без PyTorch.

```powershell
$version = [regex]::Match((Get-Content -Raw D:\code\kraken\plugins\neuralimage\src\neuralimage\lib\version.py), '(?m)^APP_VERSION\s*=\s*"([^"]+)"').Groups[1].Value
python -m PyInstaller --noconfirm --clean --distpath D:\code\kraken\plugins\neuralimage\dist --workpath D:\code\kraken\plugins\neuralimage\build\client D:\code\kraken\packaging\plugins\NeuralImageClient.spec
& "C:\Program Files\Inno Setup 7\ISCC.exe" /DAppVersion=$version "/DBuildDir=D:\code\kraken\plugins\neuralimage\dist\NeuralImageClient-$version" D:\code\kraken\plugins\neuralimage\packaging\NeuralImageClientInstaller.iss
```

## Validation Gradient Widget Lite

Та же версия, без PyTorch. Отдельного сценария Inno Setup нет.

```powershell
python -m PyInstaller --noconfirm --clean --distpath D:\code\kraken\plugins\neuralimage\dist --workpath D:\code\kraken\plugins\neuralimage\build\lite D:\code\kraken\packaging\plugins\ValidationGradientWidgetLite.spec
```

Каталог: `D:\code\kraken\plugins\neuralimage\dist\ValidationGradientWidgetLite-<версия>`.

## Krona

Версия: `plugins/krona/src/krona/version.py`. Отдельного сценария Inno Setup нет.

```powershell
python -m PyInstaller --noconfirm --clean --distpath D:\code\kraken\plugins\krona\dist --workpath D:\code\kraken\plugins\krona\build D:\code\kraken\packaging\plugins\Krona.spec
```

## Karakal

Версия: `plugins/karakal/src/karakal/version.py`. Отдельного сценария Inno Setup нет.

```powershell
python -m PyInstaller --noconfirm --clean --distpath D:\code\kraken\plugins\karakal\dist --workpath D:\code\kraken\plugins\karakal\build D:\code\kraken\packaging\plugins\Karakal.spec
```

## KateGB

Версия: `plugins/kategb/src/kategb/__init__.py`. Отдельного сценария Inno Setup нет.

```powershell
python -m PyInstaller --noconfirm --clean --distpath D:\code\kraken\plugins\kategb\dist --workpath D:\code\kraken\plugins\kategb\build D:\code\kraken\packaging\plugins\KateGB.spec
```

## Cartograph

Версия: `plugins/cartograph/pyproject.toml`. Отдельного сценария Inno Setup нет.

```powershell
python -m PyInstaller --noconfirm --clean --distpath D:\code\kraken\plugins\cartograph\dist --workpath D:\code\kraken\plugins\cartograph\build D:\code\kraken\packaging\plugins\Cartograph.spec
```

## Kraken Admin

Версия: `pyproject.toml` комплекта Kraken. В каталоге консольный `KrakenAdmin-<версия>.exe` и оконный `KrakenAdminGUI-<версия>.exe`. Установщик сервера по-прежнему собирается из `packaging/KrakenServer.spec`.

```powershell
python -m PyInstaller --noconfirm --clean --distpath D:\code\kraken\dist\windows --workpath D:\code\kraken\build\kraken-admin D:\code\kraken\packaging\plugins\KrakenAdmin.spec
```
