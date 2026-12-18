#Requires -Version 5.1
<#
.SYNOPSIS
    Сборка комплекта поставки ПК 4_1_4_6 (Contour, NeuralImage) на один носитель DVD-R.

.DESCRIPTION
    Формирует дерево комплекта:

        <ProductCode>\Исходники\      файлы указанного коммита: корневой пакет kraken, Contour, NeuralImage
        <ProductCode>\Сборка\         установщики тулчейна, wheelhouse, списки зависимостей, скрипт установки
        Документация\                 документы поставки - рядом с архивом, в архив не входят

    В архив попадают только исходники и средства сборки: поставка на НДЗ содержит архив,
    файл его контрольной суммы и документы отдельными файлами (каталог «Документация»).

    Затем создаёт архив методом хранения (без сжатия) и вычисляет SHA-256 архива.
    Контрольные суммы каждого файла записываются в ВЕДОМОСТЬ.csv в корне комплекта.

    Исходники извлекаются из объектов git указанного коммита (-Commit), а не из рабочего каталога:
    незакоммиченные правки и правки других веток в комплект не попадают. Списки зависимостей
    формирует uv по рабочему каталогу, поэтому перед сборкой скрипт проверяет, что файлы
    зависимостей в рабочем каталоге совпадают с коммитом.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\New-AcceptanceKit.ps1 `
        -OutputPath D:\Комплект -ToolchainSource D:\Programs `
        -ExtraWheelPath C:\code\kraken\offline\build-wheels\wheel-0.48.0-py3-none-any.whl,
                        C:\code\kraken\offline\build-wheels\pybind11-3.1.0-py3-none-any.whl

.EXAMPLE
    ... -Commit 6729cdd6    собрать комплект из указанного коммита, а не из HEAD

.EXAMPLE
    ... -SkipWheelhouse    пересобрать дерево, ведомость и архив без повторного копирования пакетов
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$OutputPath,

    [string]$RepositoryRoot,

    # Коммит, состояние которого попадает в комплект: имя, тег или хеш. По умолчанию - HEAD.
    [string]$Commit = "HEAD",

    # Каталог с колёсами, полученными offline\build_wheelhouse.py по uv.lock.
    [string]$WheelhouseSource,

    # Колёса инструментов сборки (wheel, pybind11), отсутствующие в uv.lock: их восстанавливают
    # offline\build_build_wheels.py. Без них на компьютере приёмки не собрать плагины из исходников.
    [string[]]$ExtraWheelPath = @(),

    # Каталог с установщиками тулчейна: python-*-amd64.exe, Git-*-64-bit.exe, uv.exe.
    [Parameter(Mandatory)]
    [string]$ToolchainSource,

    [string[]]$DocumentationPath = @(),

    # Каталог для документов поставки. По умолчанию - «Документация» рядом с архивом: документы
    # размещают на НДЗ отдельными файлами, в архив исходников и средств сборки они не входят.
    [string]$DocumentationOutputPath,

    [string]$ProductCode = "ПК 4_1_4_6",

    [switch]$SkipWheelhouse,
    [switch]$SkipArchive
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Invoke-Checked {
    param([string]$FilePath, [string[]]$Arguments, [string]$Purpose)

    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = & $FilePath @Arguments 2>&1 | ForEach-Object { $_.ToString() }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($code -ne 0) {
        ($output | Select-Object -Last 20 | Out-String) | Write-Host
        throw "$Purpose : код $code"
    }
    return $output
}

function Get-TextFromGitCommit {
    param([string]$Rev, [string]$Path, [string]$Pattern, [string]$Purpose)

    # Значения читают из объекта коммита (git show), а не из файла рабочего каталога:
    # рабочее дерево может содержать незакоммиченные правки другой работы.
    $lines = Invoke-Checked "git" @("show", "${Rev}:$Path") "git show $Path"
    $match = @($lines | Select-String -Pattern $Pattern | Select-Object -First 1)
    if ($match.Count -eq 0) {
        throw "Не удалось определить $Purpose по коммиту '${Rev}:$Path' (шаблон '$Pattern')."
    }
    return $match[0].Matches.Groups[1].Value
}

function Get-CommitBlobHash {
    param([string]$Rev, [string]$Path)

    return @(Invoke-Checked "git" @("rev-parse", "${Rev}:$Path") "git rev-parse $Path")[0].Trim()
}

function Get-WorkingCopyBlobHash {
    param([string]$Path)

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Файл не найден: $Path"
    }
    return @(Invoke-Checked "git" @("hash-object", "--", $Path) "git hash-object $Path")[0].Trim()
}

function Get-FileSha256 {
    param([string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Copy-FileTo {
    param([string]$SourceFile, [string]$DestinationFile)

    $parent = Split-Path -Parent $DestinationFile
    if ($parent) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    Copy-Item -LiteralPath $SourceFile -Destination $DestinationFile -Force
}

function Write-Utf8Text {
    param([string]$Path, [string]$Content, [switch]$Signature)

    $encoding = New-Object System.Text.UTF8Encoding([bool]$Signature)
    [System.IO.File]::WriteAllText($Path, $Content, $encoding)
}

# --- исходные каталоги ------------------------------------------------------------------------------

if ([string]::IsNullOrWhiteSpace($RepositoryRoot)) {
    $RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}
$RepositoryRoot = (Resolve-Path -LiteralPath $RepositoryRoot).Path

if ([string]::IsNullOrWhiteSpace($WheelhouseSource)) {
    $WheelhouseSource = Join-Path $RepositoryRoot ".offline\wheelhouse"
}
$WheelhouseSource = (Resolve-Path -LiteralPath $WheelhouseSource).Path
$ToolchainSource = (Resolve-Path -LiteralPath $ToolchainSource).Path

$archiveName = $ProductCode.Replace(" ", "_")
$kitDirectory = Join-Path $OutputPath $ProductCode
$sourceDirectory = Join-Path $kitDirectory "Исходники"
$buildDirectory = Join-Path $kitDirectory "Сборка"
$toolchainDirectory = Join-Path $buildDirectory "toolchains"
$dependencyDirectory = Join-Path $buildDirectory "dependencies"
$wheelhouseDirectory = Join-Path $dependencyDirectory "wheelhouse"
# Документация поставки размещается вне дерева комплекта (рядом с архивом) и в архив не входит.
if ([string]::IsNullOrWhiteSpace($DocumentationOutputPath)) {
    $documentationDirectory = Join-Path $OutputPath "Документация"
} else {
    $documentationDirectory = $DocumentationOutputPath
}
$documentationDirectory = [System.IO.Path]::GetFullPath($documentationDirectory)
$kitDocumentationDirectory = Join-Path $kitDirectory "Документация"
$inventoryPath = Join-Path $kitDirectory "ВЕДОМОСТЬ.csv"
$kitManifestPath = Join-Path $kitDirectory "manifest.json"
$toolchainManifestPath = Join-Path $toolchainDirectory "toolchain-manifest.json"
$archivePath = Join-Path $OutputPath "$archiveName.zip"

New-Item -ItemType Directory -Force -Path $OutputPath | Out-Null
# Каталог документов поставки очищается перед копированием: он не должен быть каталогом,
# где эти документы созданы.
foreach ($document in $DocumentationPath) {
    $documentDirectory = [System.IO.Path]::GetFullPath((Split-Path -Parent (Resolve-Path -LiteralPath $document).Path))
    if ($documentDirectory.Equals($documentationDirectory, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Каталог документов поставки совпадает с каталогом исходных документов: $documentationDirectory"
    }
}
Write-Host "Репозиторий : $RepositoryRoot"
Write-Host "Комплект    : $kitDirectory"
Write-Host "Архив       : $archivePath"
Write-Host "Документы   : $documentationDirectory"

Push-Location $RepositoryRoot
try {
    # --- 1. обозначение и версии поставляемой сборки ---------------------------------------------------

    Write-Step "1/8 Обозначение поставляемой сборки"
    $commit = @(Invoke-Checked "git" @("rev-parse", "--verify", ($Commit + '^{commit}')) "git rev-parse $Commit")[0].Trim()
    # Ветку берут справочную: поставляют состояние коммита, а не ветки, и коммит может быть
    # достигним из нескольких веток (или из HEAD в состоянии detached).
    $branch = @(git branch --contains $commit --format="%(refname:short)") |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Select-Object -First 1
    if (-not $branch) {
        $branch = "(срез коммита)"
    }
    $dirty = @(git status --porcelain --untracked-files=no)
    if ($dirty.Count -gt 0) {
        Write-Warning "В рабочем каталоге есть незакоммиченные изменения; в комплект они не войдут: исходники берут из коммита $commit."
        $dirty | Select-Object -First 5 | ForEach-Object { Write-Host "    $_" }
    }

    # Списки зависимостей формирует uv по рабочему каталогу, поэтому они годятся для поставки
    # только когда файлы зависимостей в рабочем каталоге совпадают с поставляемым коммитом.
    $staleDependencies = @()
    foreach ($path in @("pyproject.toml", "uv.lock", ".python-version",
            "plugins/contour/pyproject.toml", "plugins/neuralimage/pyproject.toml")) {
        if ((Get-CommitBlobHash -Rev $commit -Path $path) -ne (Get-WorkingCopyBlobHash -Path $path)) {
            $staleDependencies += $path
        }
    }
    if ($staleDependencies.Count -gt 0) {
        throw ("Файлы зависимостей в рабочем каталоге не совпадают с коммитом ${commit}: " +
            ($staleDependencies -join ', ') + ". Синхронизируйте рабочий каталог с этим коммитом и повторите сборку.")
    }

    $krakenVersion = Get-TextFromGitCommit -Rev $commit -Path "pyproject.toml" `
        -Pattern '^\s*version\s*=\s*"([^"]+)"' -Purpose "версию kraken"
    $contourVersion = Get-TextFromGitCommit -Rev $commit -Path "plugins/contour/src/contour/__version__.py" `
        -Pattern '__version__\s*=\s*"([^"]+)"' -Purpose "версию Contour"
    $neuralImageVersion = Get-TextFromGitCommit -Rev $commit -Path "plugins/neuralimage/src/neuralimage/lib/version.py" `
        -Pattern 'APP_VERSION\s*=\s*"([^"]+)"' -Purpose "версию NeuralImage"

    Write-Host "  ветка  : $branch"
    Write-Host "  коммит : $commit"
    Write-Host "  версии : kraken $krakenVersion, Contour $contourVersion, NeuralImage $neuralImageVersion"
    Write-Host "  зависимости : файлы uv.lock и pyproject.toml в рабочем каталоге совпадают с коммитом"

    # --- 2. каталоги комплекта --------------------------------------------------------------------------

    Write-Step "2/8 Каталоги комплекта"
    foreach ($directory in @($sourceDirectory)) {
        if (Test-Path -LiteralPath $directory) {
            Remove-Item -LiteralPath $directory -Recurse -Force
        }
        New-Item -ItemType Directory -Force -Path $directory | Out-Null
    }
    # Документация поставки не входит в архив: каталог «Документация» в дереве комплекта удаляют,
    # чтобы он не был упакован, документы складывают в каталог рядом с архивом.
    if (Test-Path -LiteralPath $kitDocumentationDirectory) {
        Remove-Item -LiteralPath $kitDocumentationDirectory -Recurse -Force
    }
    if (Test-Path -LiteralPath $documentationDirectory) {
        Remove-Item -LiteralPath $documentationDirectory -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $documentationDirectory | Out-Null
    # Каталог «Сборка» целиком не удаляется: в нём хранится wheelhouse, который переносится без пересборки.
    foreach ($stale in @($toolchainDirectory,
            (Join-Path $dependencyDirectory "requirements-contour.txt"),
            (Join-Path $dependencyDirectory "requirements-neuralimage.txt"),
            (Join-Path $buildDirectory "Install-BuildEnvironment.ps1"))) {
        if (Test-Path -LiteralPath $stale) {
            Remove-Item -LiteralPath $stale -Recurse -Force
        }
    }
    New-Item -ItemType Directory -Force -Path $buildDirectory, $dependencyDirectory,
        $toolchainDirectory, $wheelhouseDirectory | Out-Null
    Write-Host "  готово: $kitDirectory"

    # --- 3. исходники --------------------------------------------------------------------------------

    Write-Step "3/8 Исходники из коммита $commit"

    # Состав исходников = содержимое коммита для перечисленных путей,
    # без артефактов прогонов тестов и компиляции (они не являются исходниками).
    $keepRootFiles = @("pyproject.toml", "uv.lock", ".python-version", "README.md")
    $keepDirectories = @("src/", "plugins/contour/", "plugins/neuralimage/", "packaging/plugins/")
    $excludePattern = '(/|^)\.test_runtime(/|$)|(/|^)\.tmp-tests(/|$)|\.pyc$|\.pyd$'
    $excludedDirectories = @(".test_runtime", ".tmp-tests", "*.pyc", "*.pyd")

    # Срез коммита получают командой git archive: она отдаёт содержимое объектов git, поэтому
    # в комплект не попадают незакоммиченные правки рабочего каталога. Имена записей читают
    # в UTF-8: в репозитории есть файлы с кириллическими именами.
    $slicePaths = @($keepRootFiles) + @($keepDirectories | ForEach-Object { $_.TrimEnd("/") })
    $sliceArchive = Join-Path ([System.IO.Path]::GetTempPath()) ("kraken-kit-sources-" + $PID + ".zip")
    $copied = 0
    $excluded = 0
    $sourceBytes = [int64]0
    try {
        Invoke-Checked "git" (@("archive", "--format=zip", "-o", $sliceArchive, $commit, "--") + $slicePaths) `
            "git archive $commit" | Out-Null
        $slice = [System.IO.Compression.ZipFile]::Open($sliceArchive,
            [System.IO.Compression.ZipArchiveMode]::Read, [System.Text.Encoding]::UTF8)
        try {
            foreach ($entry in $slice.Entries) {
                $path = $entry.FullName.Replace("\", "/")
                if ($path.EndsWith("/")) {
                    continue                      # каталоги в ведомость и архив не входят
                }
                $isKept = $keepRootFiles -contains $path
                foreach ($directory in $keepDirectories) {
                    if ($path.StartsWith($directory, [StringComparison]::Ordinal)) {
                        $isKept = $true
                    }
                }
                if (-not $isKept) {
                    continue
                }
                if ($path -match $excludePattern) {
                    $excluded++
                    continue
                }

                $destinationFile = Join-Path $sourceDirectory $path.Replace("/", "\")
                $parent = Split-Path -Parent $destinationFile
                if ($parent) {
                    New-Item -ItemType Directory -Force -Path $parent | Out-Null
                }
                $entryStream = $entry.Open()
                try {
                    $targetStream = [System.IO.File]::Create($destinationFile)
                    try {
                        $entryStream.CopyTo($targetStream)
                    } finally {
                        $targetStream.Dispose()
                    }
                } finally {
                    $entryStream.Dispose()
                }
                $sourceBytes += $entry.Length
                $copied++
            }
        } finally {
            $slice.Dispose()
        }
    } finally {
        Remove-Item -LiteralPath $sliceArchive -Force -ErrorAction SilentlyContinue
    }
    if ($copied -eq 0) {
        throw "git archive не вернул ни одного исходного файла коммита $commit."
    }
    Write-Host ("  извлечено из коммита {0} файлов ({1:N1} МБ), исключено артефактов: {2}" -f `
            $copied, ($sourceBytes / 1MB), $excluded)

    # --- 3. списки зависимостей -------------------------------------------------------------------------

    Write-Step "4/8 Списки зависимостей по uv.lock"
    $requirementNames = @()
    foreach ($project in @(
            @{ Name = "contour"; Path = "plugins\contour" },
            @{ Name = "neuralimage"; Path = "plugins\neuralimage" }
        )) {
        $requirementsPath = Join-Path $dependencyDirectory "requirements-$($project.Name).txt"
        Invoke-Checked "uv" @(
            "export", "--project", $project.Path, "--locked", "--all-extras", "--all-groups",
            "--no-emit-workspace", "--no-emit-package", "kraken",
            "--output-file", $requirementsPath
        ) "uv export ($($project.Name))" | Out-Null
        $packageCount = @(Select-String -Path $requirementsPath -Pattern '^[A-Za-z0-9][A-Za-z0-9._-]*==').Count
        Write-Host "  requirements-$($project.Name).txt : $packageCount пакетов"
        $requirementNames += "Сборка/dependencies/requirements-$($project.Name).txt"
    }

    # --- 5. колёса пакетов и инструментов сборки ---------------------------------------------------------

    Write-Step "5/8 Wheelhouse"
    $existingWheels = @(Get-ChildItem -LiteralPath $wheelhouseDirectory -File -EA SilentlyContinue)
    if ($SkipWheelhouse -and $existingWheels.Count -gt 0) {
        Write-Host "  копирование пропущено (-SkipWheelhouse)."
    } else {
        if (Test-Path -LiteralPath $wheelhouseDirectory) {
            Remove-Item -LiteralPath $wheelhouseDirectory -Recurse -Force
        }
        New-Item -ItemType Directory -Force -Path $wheelhouseDirectory | Out-Null

        $wheelCount = 0
        $wheelBytes = [int64]0
        $freeThreaded = 0
        foreach ($wheel in Get-ChildItem -LiteralPath $WheelhouseSource -File -Filter *.whl) {
            # Колёса free-threaded сборки CPython (cp314t) не требуются: проект собирается на 3.14 с GIL.
            if ($wheel.Name -match 'cp314t[-_]') {
                $freeThreaded++
                continue
            }
            Copy-Item -LiteralPath $wheel.FullName -Destination $wheelhouseDirectory -Force
            $wheelCount++
            $wheelBytes += $wheel.Length
        }
        foreach ($extra in $ExtraWheelPath) {
            $extraFull = (Resolve-Path -LiteralPath $extra).Path
            Copy-Item -LiteralPath $extraFull -Destination $wheelhouseDirectory -Force
            $wheelCount++
            $wheelBytes += (Get-Item -LiteralPath $extraFull).Length
            Write-Host "  инструмент сборки: $(Split-Path -Leaf $extraFull)"
        }
        Write-Host ("  скопировано {0} колёс ({1:N2} ГБ), исключено cp314t: {2}" -f `
                $wheelCount, ($wheelBytes / 1GB), $freeThreaded)
    }

    $wheelhouseFiles = @(Get-ChildItem -LiteralPath $wheelhouseDirectory -File)
    if ($wheelhouseFiles.Count -eq 0) {
        throw "Wheelhouse пуст — сборка на компьютере приёмки невозможна."
    }
    $wheelhouseBytes = ($wheelhouseFiles | Measure-Object -Property Length -Sum).Sum

    # --- 6. тулчейн -------------------------------------------------------------------------------------

    Write-Step "6/8 Тулчейн"
    $toolchainManifestEntries = @()
    foreach ($definition in @(
            @{ Role = "python"; Pattern = "python-*-amd64.exe" },
            @{ Role = "git"; Pattern = "Git-*-64-bit.exe" },
            @{ Role = "uv"; Pattern = "uv.exe" }
        )) {
        $file = Get-ChildItem -LiteralPath $ToolchainSource -File -Filter $definition.Pattern |
            Sort-Object Name -Descending | Select-Object -First 1
        if ($null -eq $file) {
            throw ("В '{0}' не найден установщик роли '{1}' по шаблону '{2}'." -f `
                    $ToolchainSource, $definition.Role, $definition.Pattern)
        }
        $destination = Join-Path $toolchainDirectory $file.Name
        Copy-FileTo -SourceFile $file.FullName -DestinationFile $destination

        $version = ""
        if ($definition.Role -eq "uv") {
            $previous = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                $version = ((& $destination --version) 2>&1 | Select-Object -First 1).ToString()
            } finally {
                $ErrorActionPreference = $previous
            }
        } elseif ($file.Name -match '(\d+\.\d+(\.\d+)?)') {
            $version = $Matches[1]
        }
        if ([string]::IsNullOrWhiteSpace($version)) {
            throw "Не удалось определить версию для роли '$($definition.Role)' ($($file.Name))."
        }

        $toolchainManifestEntries += [ordered]@{
            role = $definition.Role
            path = $file.Name
            version = $version
            size = $file.Length
            sha256 = (Get-FileSha256 -Path $destination)
        }
        Write-Host ("  {0,-7} {1,-28} {2}" -f $definition.Role, $file.Name, $version)
    }

    . (Join-Path $PSScriptRoot "ContourRust.ps1")
    $rustRoot = Get-KrakenRustRoot $ToolchainSource
    if (-not $rustRoot) {
        $rustRoot = (& rustc --print sysroot).Trim()
        if ($LASTEXITCODE -ne 0) { throw "Cannot locate the Rust compiler sysroot." }
    }
    Copy-KrakenRustCompiler $rustRoot (Join-Path $toolchainDirectory "rust")
    $rustVersion = (& (Join-Path $rustRoot "bin/rustc.exe") --version).Trim()
    $toolchainManifestEntries += [ordered]@{ role = "rust"; path = "rust"; version = $rustVersion }
    $cargoVendor = Join-Path $dependencyDirectory "cargo/vendor"
    New-Item -ItemType Directory -Force -Path $cargoVendor | Out-Null
    $manifest = Join-Path $sourceDirectory "plugins/contour/rust/Cargo.toml"
    Invoke-Checked "cargo" @("vendor", "--locked", "--manifest-path", $manifest, $cargoVendor) "Contour Cargo vendor" | Out-Null

    Write-Utf8Text -Path $toolchainManifestPath -Content ([ordered]@{
        formatVersion = 1
        productCode = $ProductCode
        platform = "windows-x64"
        files = $toolchainManifestEntries
        prerequisites = @(
            [ordered]@{
                name = "Microsoft C++ Build Tools (MSVC)"
                requirement = "компоненты VC.Tools.x86.x64 и Windows SDK"
                purpose = "сборка нативного расширения contour._native.multi_separator"
                included = $false
            },
            [ordered]@{
                name = "Inno Setup"
                requirement = "6 или 7, компилятор ISCC"
                purpose = "упаковка установщика; сборка приложения из исходников возможна без него"
                included = $false
            }
        )
    } | ConvertTo-Json -Depth 8)

    # --- 7. скрипт установки среды и документы ------------------------------------------------------------

    Write-Step "7/8 Средства сборки и документы"
    foreach ($helper in @("Install-BuildEnvironment.ps1", "Build-Products.ps1",
            "check_build_environment.py", "ContourRust.ps1")) {
        $helperSource = Join-Path $PSScriptRoot $helper
        if (-not (Test-Path -LiteralPath $helperSource -PathType Leaf)) {
            throw "Средство сборки не найдено: $helperSource"
        }
        Copy-FileTo -SourceFile $helperSource -DestinationFile (Join-Path $buildDirectory $helper)
        Write-Host "  средство : $helper"
    }

    $documents = @()
    foreach ($document in $DocumentationPath) {
        $documentFull = (Resolve-Path -LiteralPath $document).Path
        $name = Split-Path -Leaf $documentFull
        Copy-FileTo -SourceFile $documentFull -DestinationFile (Join-Path $documentationDirectory $name)
        $documents += $name
        Write-Host "  документ : $name"
    }
    if ($documents.Count -eq 0) {
        Write-Warning "Документы не переданы (-DocumentationPath): каталог $documentationDirectory пуст."
    }

    # --- 8. ведомость, манифест, архив ---------------------------------------------------------------------

    Write-Step "8/8 Ведомость, манифест и архив"
    $kitFiles = @(Get-ChildItem -LiteralPath $kitDirectory -File -Recurse |
        Where-Object { $_.Name -notin @("ВЕДОМОСТЬ.csv", "manifest.json") } |
        Sort-Object FullName)

    $inventory = New-Object System.Collections.Generic.List[string]
    $inventory.Add("Путь;Размер, байт;SHA-256")
    $step = 0
    foreach ($file in $kitFiles) {
        $relative = $file.FullName.Substring($kitDirectory.Length).TrimStart('\').Replace('\', '/')
        $inventory.Add("$relative;$($file.Length);$(Get-FileSha256 -Path $file.FullName)")
        $step++
        if (($step % 400) -eq 0) {
            Write-Host "  посчитано $step из $($kitFiles.Count)"
        }
    }
    Write-Utf8Text -Path $inventoryPath -Content (($inventory -join "`r`n") + "`r`n") -Signature
    Write-Host "  ведомость: $($kitFiles.Count) файлов -> ВЕДОМОСТЬ.csv"

    $kitTotalBytes = ($kitFiles | Measure-Object -Property Length -Sum).Sum +
        (Get-Item -LiteralPath $inventoryPath).Length

    Write-Utf8Text -Path $kitManifestPath -Content ([ordered]@{
        formatVersion = 1
        createdUtc = (Get-Date).ToUniversalTime().ToString("o")
        productCode = $ProductCode
        platform = "windows-x64"
        repository = [ordered]@{ branch = $branch; commit = $commit }
        versions = [ordered]@{
            kraken = $krakenVersion
            contour = $contourVersion
            neuralimage = $neuralImageVersion
        }
        composition = [ordered]@{
            sourceTree = [ordered]@{
                directory = "Исходники"
                files = $copied
                bytes = $sourceBytes
                paths = $keepDirectories + $keepRootFiles
                excluded = $excludedDirectories
                excludedFiles = $excluded
            }
            build = [ordered]@{
                directory = "Сборка"
                toolchain = "toolchains"
                requirements = $requirementNames
                wheelhouse = [ordered]@{
                    files = $wheelhouseFiles.Count
                    bytes = $wheelhouseBytes
                    excluded = @("cp314t (free-threaded CPython)")
                }
            }
            documentation = [ordered]@{
                # Документы поставки лежат на НДЗ рядом с архивом, в архив они не входят. Здесь
                # приведены только их имена: контрольные суммы документов в манифесте замкнули бы
                # цикл - паспорт НДЗ цитирует состав архива, а манифест архива хранится в архиве.
                # Суммы документов фиксирует паспорт НДЗ, он создан последним.
                location = "Документация (рядом с архивом, вне архива)"
                files = $documents
            }
        }
        totals = [ordered]@{ files = $kitFiles.Count + 1; bytes = $kitTotalBytes }
        inventory = [ordered]@{
            path = "ВЕДОМОСТЬ.csv"
            sha256 = (Get-FileSha256 -Path $inventoryPath)
        }
    } | ConvertTo-Json -Depth 10)

    if ($SkipArchive) {
        Write-Host ""
        Write-Host "Архив не создан (-SkipArchive): $kitDirectory" -ForegroundColor Yellow
        return
    }

    Write-Host "  создание архива (метод хранения, без сжатия)..."
    if (Test-Path -LiteralPath $archivePath) {
        Remove-Item -LiteralPath $archivePath -Force
    }
    $archiveEntries = @($kitFiles) + @(Get-Item -LiteralPath $inventoryPath) +
        @(Get-Item -LiteralPath $kitManifestPath)
    $zip = [System.IO.Compression.ZipFile]::Open(
        $archivePath, [System.IO.Compression.ZipArchiveMode]::Create, [System.Text.Encoding]::UTF8)
    try {
        $index = 0
        foreach ($file in $archiveEntries) {
            $relative = $file.FullName.Substring($kitDirectory.Length).TrimStart('\').Replace('\', '/')
            $entry = $zip.CreateEntry("$ProductCode/$relative",
                [System.IO.Compression.CompressionLevel]::NoCompression)
            $stream = [System.IO.File]::OpenRead($file.FullName)
            $target = $entry.Open()
            try {
                $stream.CopyTo($target, 4194304)
            } finally {
                $target.Dispose()
                $stream.Dispose()
            }
            $index++
            if (($index % 400) -eq 0) {
                Write-Host "  упаковано $index из $($archiveEntries.Count)"
            }
        }
    } finally {
        $zip.Dispose()
    }

    $archiveBytes = (Get-Item -LiteralPath $archivePath).Length
    $archiveHash = Get-FileSha256 -Path $archivePath
    $report = @(
        "Файл            : $archiveName.zip",
        "Размер, байт    : $archiveBytes",
        "SHA-256         : $archiveHash",
        "Комплект        : $ProductCode",
        "Сборка          : $branch, $commit",
        "Проверка        : certutil -hashfile $archiveName.zip SHA256"
    ) -join [Environment]::NewLine
    Write-Utf8Text -Path "$archivePath.sha256.txt" -Content ($report + [Environment]::NewLine) -Signature

    Write-Host ""
    Write-Host $report
    Write-Host ""
    Write-Host "Документы поставки (на НДЗ вне архива): $documentationDirectory"
    Write-Host "Комплект готов. Значения выше переносятся в паспорт НДЗ." -ForegroundColor Green
} catch {
    Write-Host "Сборка комплекта прервана: $($_.Exception.Message)" -ForegroundColor Red
    throw
} finally {
    Pop-Location
}
