#Requires -Version 5.1
<#
.SYNOPSIS
    Сборка дистрибутивов Contour и NeuralImage из исходников комплекта ПК 4_1_4_6.

.DESCRIPTION
    Скрипт выполняет сборку офлайн в окружении, созданном Install-BuildEnvironment.ps1:
    сначала Contour (PyInstaller, при наличии Inno Setup — установщик), затем NeuralImage.
    Показывает пути к полученным приложениям и контрольные суммы исполняемых файлов.

    Сборка не обращается к внешним репозиториям пакетов: используются исходники комплекта
    и окружение .venv в каталоге исходников.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\Build-Products.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\Build-Products.ps1 -SourceRoot D:\Работа\Исходники
#>
[CmdletBinding()]
param(
    [string]$SourceRoot,

    # Не собирать установщик Contour (по умолчанию установщик пропускается, если Inno Setup не найден).
    [switch]$WithInstaller
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

if ([string]::IsNullOrWhiteSpace($SourceRoot)) {
    $SourceRoot = Join-Path (Split-Path -Parent $PSScriptRoot) "Исходники"
}
$SourceRoot = (Resolve-Path -LiteralPath $SourceRoot).Path

$environment = Join-Path $SourceRoot ".venv"
$environmentScripts = Join-Path $environment "Scripts"
$python = Join-Path $environmentScripts "python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw @"
Окружение сборки не найдено: $environment
Сначала выполните Install-BuildEnvironment.ps1 (шаг 2 «Инструкции по сборке»).
"@
}

if (($env:Path -split ';') -notcontains $environmentScripts) {
    $env:Path = "$environmentScripts;$($env:Path.TrimEnd(';'))"
}

Write-Host "Исходники : $SourceRoot"
Write-Host "Окружение : $environment"

$skipInstaller = $true
if ($WithInstaller) {
    $skipInstaller = $false
} elseif ($null -eq (Get-Command iscc -ErrorAction SilentlyContinue)) {
    Write-Host "Inno Setup (ISCC) не найден: установщик Contour не собирается, приложение получается." -ForegroundColor Yellow
}

# --- Contour ----------------------------------------------------------------------------------------

Write-Step "Сборка Contour"
$contourBuild = Join-Path $SourceRoot "plugins\contour\scripts\build_windows.ps1"
if (-not (Test-Path -LiteralPath $contourBuild)) {
    throw "Скрипт сборки Contour не найден: $contourBuild"
}

if ($skipInstaller) {
    & $contourBuild -SkipSync -SkipTests -SkipInstaller
} else {
    & $contourBuild -SkipSync -SkipTests
}
if ($LASTEXITCODE -ne 0) {
    throw "Сборка Contour завершилась с кодом $LASTEXITCODE"
}

# --- NeuralImage ------------------------------------------------------------------------------------

Write-Step "Сборка NeuralImage"
$neuralImageBuild = Join-Path $SourceRoot "plugins\neuralimage\scripts\build_windows.ps1"
if (-not (Test-Path -LiteralPath $neuralImageBuild)) {
    throw "Скрипт сборки NeuralImage не найден: $neuralImageBuild"
}
& $neuralImageBuild -SkipTests
if ($LASTEXITCODE -ne 0) {
    throw "Сборка NeuralImage завершилась с кодом $LASTEXITCODE"
}

# --- контроль результата -------------------------------------------------------------------------------

Write-Step "Контроль результата"
$found = @()
foreach ($plugin in @("contour", "neuralimage")) {
    $distDirectory = Join-Path $SourceRoot "plugins\$plugin\dist"
    if (-not (Test-Path -LiteralPath $distDirectory)) {
        Write-Host "  каталог выпуска не найден: $distDirectory" -ForegroundColor Yellow
        continue
    }
    # Дистрибутив — исполняемый файл приложения в каталоге выпуска. Файлы внутри
    # _internal (например, protoc.exe из состава torch) к дистрибутиву не относятся.
    $executables = @(Get-ChildItem -LiteralPath $distDirectory -File -Recurse -Filter *.exe |
        Where-Object { $_.Directory.Parent.FullName -eq $distDirectory })
    if ($executables.Count -eq 0) {
        Write-Host "  в $distDirectory нет исполняемых файлов" -ForegroundColor Yellow
        continue
    }
    foreach ($exe in $executables) {
        $hash = (Get-FileHash -LiteralPath $exe.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        $found += [pscustomobject]@{
            Product  = $plugin
            Path     = $exe.FullName.Substring($SourceRoot.Length).TrimStart('\')
            Megabytes = [Math]::Round($exe.Length / 1MB, 1)
            Sha256   = $hash
        }
    }
}

if ($found.Count -eq 0) {
    throw "Дистрибутивы не обнаружены в каталогах plugins\*\dist — сборку проверить по журналу выше."
}

Write-Host ""
foreach ($item in $found) {
    Write-Host ("  {0,-12} {1,8:N1} МБ  {2}" -f $item.Product, $item.Megabytes, $item.Path)
    Write-Host ("               SHA-256 {0}" -f $item.Sha256)
}
Write-Host ""
Write-Host "Сборка завершена. Запуск приложений — из каталогов plugins\contour\dist и plugins\neuralimage\dist." -ForegroundColor Green
