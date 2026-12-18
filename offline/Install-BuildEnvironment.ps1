#Requires -Version 5.1
<#
.SYNOPSIS
    Развёртывание среды сборки ПК 4_1_4_6 (Contour, NeuralImage) на компьютере без доступа в сеть.

.DESCRIPTION
    Скрипт устанавливает тулчейн из каталога toolchains и собирает окружение Python из каталога
    dependencies\wheelhouse без обращений к внешним репозиториям пакетов.

    Требуется Microsoft C++ Build Tools (MSVC) с Windows SDK: из исходников Contour собирается
    нативное расширение contour._native.multi_separator. Требование проверяется до установки пакетов.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\Install-BuildEnvironment.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\Install-BuildEnvironment.ps1 -SkipToolchain
#>
[CmdletBinding()]
param(
    # Каталог комплекта: в нём лежат «Исходники» и «Сборка».
    [string]$KitRoot,

    # Каталог исходников внутри комплекта.
    [string]$SourceRoot,

    # Тулчейн уже установлен — выполнить только создание окружения Python.
    [switch]$SkipToolchain
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Invoke-Checked {
    param([string]$FilePath, [string[]]$Arguments, [string]$Purpose)

    Write-Host "  $FilePath $($Arguments -join ' ')"
    # Консольные средства (python, uv, pyinstaller) вызывают оператором «&»: он ожидает
    # завершения процесса, размещает вывод в текущем потоке и устанавливает $LASTEXITCODE.
    & $FilePath @Arguments
    $code = 0
    if (Test-Path -LiteralPath 'Variable:\LASTEXITCODE') { $code = $LASTEXITCODE }
    if ($code -ne 0) {
        throw "$Purpose : команда завершилась с кодом $code"
    }
}

function Invoke-Installer {
    param([string]$FilePath, [string[]]$Arguments, [string]$Purpose)

    Write-Host "  $FilePath $($Arguments -join ' ')"
    # Установщики Python и Git — приложения графической подсистемы: оператор «&» для них не
    # ожидает завершения и не устанавливает $LASTEXITCODE, а при Set-StrictMode обращение
    # к неустановленной переменной прерывало скрипт до создания окружения. Процесс запускают
    # с ожиданием и берут код возврата у объекта процесса. Аргументы заключают в кавычки:
    # Start-Process соединяет элементы массива без экранирования, а путь комплекта содержит
    # пробелы, из-за которых аргументы разбились бы на несколько.
    $commandLine = (@($Arguments | ForEach-Object { '"' + $_ + '"' }) -join ' ')
    $process = Start-Process -FilePath $FilePath -ArgumentList $commandLine -Wait -PassThru
    if ($null -eq $process) {
        throw "$Purpose : не удалось запустить установщик $FilePath"
    }
    if ($process.ExitCode -ne 0) {
        throw "$Purpose : команда завершилась с кодом $($process.ExitCode)"
    }
}

function Find-ToolchainFile {
    param([string]$Directory, [string]$Pattern, [string]$Role)

    $item = Get-ChildItem -LiteralPath $Directory -File -Filter $Pattern -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending |
        Select-Object -First 1
    if ($null -eq $item) {
        throw "В каталоге toolchains нет установщика роли '$Role' по шаблону '$Pattern'."
    }
    return $item.FullName
}

function Get-EstablishedPython {
    <#
    Возвращает путь к python.exe установленной в системе старшей версии (вид '3.14') или $null.
    Нужен для повторного запуска скрипта: установщик Python возвращает код 1638 («другая версия
    продукта уже установлена»), когда та же старшая версия уже стоит в другом выпуске (например
    3.14.2 вместо входящего в комплект 3.14.7). Сборка на таких выпусках выполнима, но её
    результат отличается, о чём скрипт предупреждает отдельно.
    #>
    param([string]$FeatureVersion)

    if ([string]::IsNullOrWhiteSpace($FeatureVersion)) { return $null }

    # Установщик Python записывает расположение интерпретатора в раздел PythonCore реестра.
    foreach ($root in @('HKLM:\SOFTWARE\Python\PythonCore',
                        'HKLM:\SOFTWARE\WOW6432Node\Python\PythonCore',
                        'HKCU:\SOFTWARE\Python\PythonCore')) {
        $installPathKey = Join-Path (Join-Path $root $FeatureVersion) 'InstallPath'
        if (-not (Test-Path -LiteralPath $installPathKey)) { continue }
        $directory = (Get-Item -LiteralPath $installPathKey).GetValue('')
        if ([string]::IsNullOrWhiteSpace($directory)) { continue }
        $candidate = Join-Path $directory 'python.exe'
        if (Test-Path -LiteralPath $candidate) { return $candidate }
    }

    # Версию берут из свойств файла: запускать python.exe для этого не нужно, а PowerShell 5.1
    # при передаче аргументов средству теряет кавычки внутри -c, и контрольный код не выполняется.
    # Заглушку каталога WindowsApps отбрасывают: вместо версии она открывает окно «Параметры».
    foreach ($command in @(Get-Command 'python.exe' -CommandType Application -ErrorAction SilentlyContinue)) {
        if ($command.Source -like '*\WindowsApps\*') { continue }
        $item = Get-Item -LiteralPath $command.Source -ErrorAction SilentlyContinue
        if ($null -eq $item) { continue }
        $productVersion = $item.VersionInfo.ProductVersion
        if (-not [string]::IsNullOrWhiteSpace($productVersion) -and
            $productVersion.Trim() -like "$FeatureVersion.*") { return $command.Source }
    }
    return $null
}

function Get-RuntimePath {
    return (
        [Environment]::GetEnvironmentVariable("Path", "Machine"),
        [Environment]::GetEnvironmentVariable("Path", "User"),
        $env:Path
    ) -join ";"
}

# --- каталоги комплекта ---------------------------------------------------------------------------
# Скрипт лежит в «Сборка»; «Исходники» и «Документация» — рядом с ней в корне комплекта.

$BuildRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$KitBase = Split-Path -Parent $BuildRoot

if ([string]::IsNullOrWhiteSpace($KitRoot)) {
    $KitRoot = $KitBase
}
$KitRoot = (Resolve-Path -LiteralPath $KitRoot).Path

# Тулчейн, списки зависимостей и wheelhouse лежат в каталоге «Сборка» комплекта.
if (Test-Path -LiteralPath (Join-Path $KitRoot "Сборка")) {
    $BuildRoot = Join-Path $KitRoot "Сборка"
}
$BuildRoot = (Resolve-Path -LiteralPath $BuildRoot).Path

$toolchainDirectory = Join-Path $BuildRoot "toolchains"
$wheelhouse = Join-Path $BuildRoot "dependencies\wheelhouse"
$requirements = @(
    (Join-Path $BuildRoot "dependencies\requirements-contour.txt"),
    (Join-Path $BuildRoot "dependencies\requirements-neuralimage.txt")
)

if ([string]::IsNullOrWhiteSpace($SourceRoot)) {
    $SourceRoot = Join-Path $KitRoot "Исходники"
}
$SourceRoot = (Resolve-Path -LiteralPath $SourceRoot).Path

foreach ($required in (@($toolchainDirectory, $wheelhouse) + $requirements + @($SourceRoot))) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "Элемент комплекта не найден: $required"
    }
}

Write-Host "Комплект  : $KitRoot"
Write-Host "Исходники : $SourceRoot"

foreach ($project in @("pyproject.toml", "src\kraken_core", "plugins\contour", "plugins\neuralimage")) {
    if (-not (Test-Path -LiteralPath (Join-Path $SourceRoot $project))) {
        throw "В составе исходников не найдено: $project"
    }
}

# --- 1. тулчейн -----------------------------------------------------------------------------------

if ($SkipToolchain) {
    Write-Host "Установка тулчейна пропущена (-SkipToolchain)."
} else {
    $principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw "Установка тулчейна требует прав администратора."
    }

    Write-Step "1/3 Python 3.14"
    $pythonInstaller = Find-ToolchainFile $toolchainDirectory "python-*-amd64.exe" "python"
    $pythonFeature = ''
    if ((Split-Path -Leaf $pythonInstaller) -match '^python-(\d+\.\d+)\.') { $pythonFeature = $Matches[1] }
    $establishedPython = Get-EstablishedPython -FeatureVersion $pythonFeature
    if ($establishedPython) {
        # Выпуски одного старшего выпуска (3.14.x) собирают те же пакеты из wheelhouse, а
        # установщик при наличии любого из них возвращает 1638, поэтому установку не повторяют.
        Write-Host "  Python $pythonFeature уже установлен: $establishedPython"
        Write-Host "  установку из комплекта пропускают"
        # Версию сообщают явно: дистрибутивы, собранные на разных выпусках 3.14.x, различаются
        # байт-кодом стандартной библиотеки и DLL интерпретатора, поэтому их контрольные суммы
        # не совпадают с приведёнными в Инструкции по сборке.
        $establishedVersion = ''
        $establishedItem = Get-Item -LiteralPath $establishedPython -ErrorAction SilentlyContinue
        if ($null -ne $establishedItem) { $establishedVersion = $establishedItem.VersionInfo.ProductVersion.Trim() }
        $kitPythonVersion = ''
        if ((Split-Path -Leaf $pythonInstaller) -match '^python-(\d+\.\d+\.\d+)-') { $kitPythonVersion = $Matches[1] }
        if ($establishedVersion -and $kitPythonVersion -and -not $establishedVersion.StartsWith($kitPythonVersion)) {
            Write-Warning ("Установлен Python $establishedVersion, в комплекте поставки - Python $kitPythonVersion. " +
                "Собранные приложения будут иметь контрольные суммы, отличные от приведённых в Инструкции по сборке. " +
                "Чтобы получить именно их, удалите установленный Python $pythonFeature и повторите установку тулчейна из комплекта.")
        }
    } else {
        Invoke-Installer $pythonInstaller @(
            "/passive", "InstallAllUsers=1", "PrependPath=1", "Include_test=0", "AssociateFiles=0", "Shortcuts=0"
        ) "Установка Python"
    }

    Write-Step "2/3 Git"
    $establishedGit = @(Get-Command 'git.exe' -CommandType Application -ErrorAction SilentlyContinue) |
        Select-Object -First 1
    if ($establishedGit) {
        Write-Host "  Git уже установлен: $($establishedGit.Source)"
        Write-Host "  установку из комплекта пропускают"
    } else {
        Invoke-Installer (Find-ToolchainFile $toolchainDirectory "Git-*-64-bit.exe" "git") @(
            "/VERYSILENT", "/NORESTART", "/NOCANCEL", "/SP-", "/CLOSEAPPLICATIONS",
            "/COMPONENTS=icons,ext\reg\shellhere,assoc,assoc_sh"
        ) "Установка Git"
    }
}

Write-Step "3/3 uv"
$uvTargetDirectory = Join-Path $env:USERPROFILE ".local\bin"
New-Item -ItemType Directory -Force -Path $uvTargetDirectory | Out-Null
$uvSource = Find-ToolchainFile $toolchainDirectory "uv.*" "uv"
if ($uvSource -like "*.zip") {
    Expand-Archive -LiteralPath $uvSource -DestinationPath $uvTargetDirectory -Force
} else {
    Copy-Item -LiteralPath $uvSource -Destination (Join-Path $uvTargetDirectory "uv.exe") -Force
}
$uv = Join-Path $uvTargetDirectory "uv.exe"
if (-not (Test-Path -LiteralPath $uv)) { throw "uv.exe не установлен в $uvTargetDirectory" }

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath -notlike "*$uvTargetDirectory*") {
    [Environment]::SetEnvironmentVariable(
        "Path", ("$($userPath.TrimEnd(';'));$uvTargetDirectory"), "User")
}
# PATH текущего процесса дополняется каталогом uv без пересборки из машинного и
# пользовательского значений: склейка трёх значений многократно удлиняет PATH, а при
# длинном PATH vcvarsall.bat отказывает («The input line is too long») и сборка
# нативного расширения Contour не выполняется.
if (($env:Path -split ';') -notcontains $uvTargetDirectory) {
    $env:Path = $env:Path.TrimEnd(';') + ";$uvTargetDirectory"
}

foreach ($tool in @("python", "git")) {
    if ($null -eq (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "После установки тулчейна команда '$tool' не найдена в PATH. Откройте новый терминал и повторите запуск."
    }
}

Write-Host ""
Invoke-Checked python @("--version") "Проверка Python"
Invoke-Checked git @("--version") "Проверка Git"
Invoke-Checked $uv @("--version") "Проверка uv"

# --- 2. компилятор C++ -----------------------------------------------------------------------------

Write-Step "Проверка компилятора C++ (нужен для нативного расширения Contour)"
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$msvcInstalled = $false
if (Test-Path -LiteralPath $vswhere) {
    $installationPath = & $vswhere -products * -requires Microsoft.VisualCpp.Tools.HostX64.TargetX64 `
        -property installationPath 2>$null
    $msvcInstalled = -not [string]::IsNullOrWhiteSpace(($installationPath | Out-String).Trim())
}
if (-not $msvcInstalled) {
    throw @"
Не обнаружен Microsoft C++ Build Tools с компонентами VC.Tools.x86.x64 и Windows SDK.
Установите их отдельно: среда сборки входит в требования к компьютеру и в комплект поставки не входит.
После установки откройте новый терминал и повторите запуск скрипта с ключом -SkipToolchain.
"@
}
Write-Host "  MSVC обнаружен: $installationPath"

# --- 3. окружение Python из wheelhouse ---------------------------------------------------------------

Write-Step "Окружение Python из wheelhouse (без сети)"
$environment = Join-Path $SourceRoot ".venv"
if (Test-Path -LiteralPath $environment) {
    Write-Host "  Удаляется ранее созданное окружение: $environment"
    Remove-Item -LiteralPath $environment -Recurse -Force
}

. (Join-Path $PSScriptRoot "ContourRust.ps1")
Install-KrakenRust -Kit $BuildRoot -SourceRoot $SourceRoot

$env:UV_PYTHON_DOWNLOADS = "never"
$env:UV_OFFLINE = "1"
Invoke-Checked $uv @("venv", $environment, "--python", "3.14") "Создание окружения"

$python = Join-Path $environment "Scripts\python.exe"

# Списки зависимостей объединяются в одном разрешении: версии общие для обоих изделий (один uv.lock).
$requirementsArgument = @()
foreach ($requirementsFile in $requirements) {
    $requirementsArgument += @("-r", $requirementsFile)
}
Invoke-Checked $uv @(
    @("pip", "install", "--python", $python, "--no-index", "--find-links", $wheelhouse) +
    $requirementsArgument
) "Установка зависимостей из wheelhouse"

# Пакеты собираются из исходников. Для Contour вызывается компилятор MSVC.
Invoke-Checked $uv @(
    "pip", "install", "--python", $python,
    "--no-index", "--find-links", $wheelhouse,
    $SourceRoot,
    (Join-Path $SourceRoot "plugins\contour"),
    (Join-Path $SourceRoot "plugins\neuralimage")
) "Сборка пакетов kraken, Contour, NeuralImage из исходников"

Write-Step "Контроль"
# Каталог скриптов окружения добавляется в PATH: им пользуется и последующая сборка
# (PyInstaller вызывается по имени), и проверка доступности команд.
$environmentScripts = Join-Path $environment "Scripts"
if (($env:Path -split ';') -notcontains $environmentScripts) {
    $env:Path = "$environmentScripts;$($env:Path.TrimEnd(';'))"
}

$controlScript = Join-Path $PSScriptRoot "check_build_environment.py"
if (-not (Test-Path -LiteralPath $controlScript)) {
    throw "Скрипт контроля не найден: $controlScript"
}
& $python $controlScript
if ($LASTEXITCODE -ne 0) { throw "Контроль окружения не пройден." }

Write-Host ""
Write-Host "Среда сборки готова: $environment" -ForegroundColor Green
Write-Host "Сборка дистрибутивов (по «Инструкции по сборке»):"
Write-Host "  powershell -ExecutionPolicy Bypass -File $PSScriptRoot\Build-Products.ps1"
