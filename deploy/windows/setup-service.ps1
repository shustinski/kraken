# Register Kraken compute agent daemon tasks for every plugin profile.
#
# Profile layout (per plugin): <KrakenHome>\compute\<plugin>\profile.json with keys
#   server_url, resources{cpu_threads,workers,memory_mb,device,vram_mb},
#   token_file, plugins_config.
# Use -Plugin + -ServerUrl (+ -Token) to bootstrap a missing profile.
#
# Exit codes: 0 success, 1 configuration error, 2 installation failure.
#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Plugin,
    [string]$ServerUrl,
    [string]$Token,
    [string]$KrakenHome,
    [string]$PythonExe,
    [string]$PluginsConfig,
    [switch]$NoStart
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

function Invoke-QuietNative {
    # PS 5.1 raises NativeCommandError for native stderr when EAP=Stop;
    # run the tool with EAP=Continue and let $LASTEXITCODE speak.
    param([scriptblock]$Block)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = & $Block 2>$null
        return $output
    } finally {
        $ErrorActionPreference = $previous
    }
}

if (-not $KrakenHome) {
    $KrakenHome = Join-Path $env:ProgramData 'Kraken\Agent'
}
$daemonScript = Join-Path $PSScriptRoot 'worker-daemon.ps1'
if (-not (Test-Path -LiteralPath $daemonScript)) {
    Write-Error "worker-daemon.ps1 not next to setup-service.ps1"
    exit 1
}
if (-not $PythonExe) {
    $pythonCommand = Get-Command 'python' -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        Write-Error 'python not found on PATH; pass -PythonExe <path>'
        exit 1
    }
    $PythonExe = $pythonCommand.Source
}

function Write-ProfileFile {
    param([string]$PluginId)
    $profileDir = Join-Path $KrakenHome ("compute\{0}" -f $PluginId)
    if (-not (Test-Path -LiteralPath $profileDir)) {
        New-Item -ItemType Directory -Path $profileDir -Force | Out-Null
    }
    $profilePath = Join-Path $profileDir 'profile.json'
    if (-not $ServerUrl) {
        Write-Error ("profile missing for plugin {0}; pass -ServerUrl to create it" -f $PluginId)
        exit 1
    }
    $profile = [ordered]@{
        server_url = $ServerUrl
        resources = [ordered]@{
            cpu_threads = [Environment]::ProcessorCount
            workers = 2
            memory_mb = 16384
            device = 'cpu'
            vram_mb = 0
        }
        token_file = (Join-Path $KrakenHome 'compute\worker.token')
        plugins_config = if ($PluginsConfig) { $PluginsConfig } else { (Join-Path $KrakenHome 'plugin-registry.json') }
    }
    $profile | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $profilePath -Encoding UTF8
    Write-Output ("profile written: {0}" -f $profilePath)

    if ($Token) {
        $tokenFile = $profile.token_file
        $encoded = ConvertTo-SecureJsonFallback -Token $Token -TokenPath $tokenFile
        Write-Output ("token stored: {0} (DPAPI={1})" -f $tokenFile, $encoded)
    }
    return $profilePath
}

function ConvertTo-SecureJsonFallback {
    param([string]$Token, [string]$TokenPath)
    $pythonSnippet = @'
import sys
from pathlib import Path
try:
    from kraken_server.configuration import protect_secret
except Exception:
    Path(sys.argv[2]).write_text(sys.argv[1], encoding="utf-8-sig")
    print("plain")
else:
    protect_secret(sys.argv[1], Path(sys.argv[2]))
    print("dpapi")
'@
    $snippetFile = Join-Path $env:TEMP ('kraken_token_protect_{0}.py' -f $PID)
    Set-Content -LiteralPath $snippetFile -Value $pythonSnippet -Encoding UTF8
    try {
        $result = Invoke-QuietNative { & $PythonExe $snippetFile $Token $TokenPath }
        if ($LASTEXITCODE -ne 0) {
            Set-Content -LiteralPath $TokenPath -Value $Token -Encoding UTF8
            return 'plain(fallback)'
        }
        return ($result | Select-Object -First 1)
    } finally {
        Remove-Item -LiteralPath $snippetFile -Force -ErrorAction SilentlyContinue
    }
}

$installed = @()
if ($Plugin) {
    $profilePath = Join-Path $KrakenHome ("compute\{0}\profile.json" -f $Plugin)
    if (-not (Test-Path -LiteralPath $profilePath)) {
        $profilePath = Write-ProfileFile -PluginId $Plugin
    }
    $installed += $Plugin
} else {
    $computeRoot = Join-Path $KrakenHome 'compute'
    if (-not (Test-Path -LiteralPath $computeRoot)) {
        Write-Error ("no compute directory under {0}; pass -Plugin and -ServerUrl to bootstrap" -f $KrakenHome)
        exit 1
    }
    Get-ChildItem -LiteralPath $computeRoot -Directory | ForEach-Object {
        if (Test-Path -LiteralPath (Join-Path $_.FullName 'profile.json')) {
            $installed += $_.Name
        }
    }
    if ($installed.Count -eq 0) {
        Write-Error 'no plugin profiles found (expected compute\<plugin>\profile.json)'
        exit 1
    }
}

foreach ($pluginId in $installed) {
    $profilePath = Join-Path $KrakenHome ("compute\{0}\profile.json" -f $pluginId)
    & $daemonScript -Command install -Plugin $pluginId -Profile $profilePath -PythonExe $PythonExe -KrakenHome $KrakenHome
    if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) {
        Write-Error ("install failed for {0}" -f $pluginId)
        exit 2
    }
    if (-not $NoStart) {
        & $daemonScript -Command start -Plugin $pluginId -Profile $profilePath -PythonExe $PythonExe -KrakenHome $KrakenHome
    }
}
Write-Output ("installed plugins: {0}" -f ($installed -join ', '))
