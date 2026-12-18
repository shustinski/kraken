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
    [ValidateSet('contour', 'neuralimage')]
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
            workers = if ($PluginId -eq 'neuralimage') { 1 } else { [Math]::Min(2, [Environment]::ProcessorCount) }
            memory_mb = 16384
            device = 'cpu'
            vram_mb = 0
        }
    }
    $registry = Join-Path $KrakenHome 'plugin-registry.json'
    if ($PluginsConfig) { $profile.plugins_config = (Resolve-Path -LiteralPath $PluginsConfig).Path }
    elseif (Test-Path -LiteralPath $registry) { $profile.plugins_config = $registry }

    $tokenFile = Join-Path $KrakenHome 'compute\worker.token'
    if ($Token) {
        Save-ProtectedToken -Token $Token -TokenPath $tokenFile
    }
    if (Test-Path -LiteralPath $tokenFile) { $profile.token_file = $tokenFile }
    elseif (-not $env:KRAKEN_AGENT_TOKEN) { throw 'Supply a token for the new agent profile.' }
    $profile | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $profilePath -Encoding UTF8
    Write-Verbose ("profile written: {0}" -f $profilePath)
}

function Save-ProtectedToken {
    param([string]$Token, [string]$TokenPath)
    $pythonSnippet = @'
import sys
from pathlib import Path
from kraken_server.configuration import protect_secret
protect_secret(sys.stdin.buffer.read().decode('utf-8').strip(), Path(sys.argv[1]))
'@
    $OutputEncoding = [Text.UTF8Encoding]::new($false)
    $Token | & $PythonExe -c $pythonSnippet $TokenPath
    if ($LASTEXITCODE -ne 0) { throw 'Could not protect the agent token.' }
}

$installed = @()
if ($Plugin) {
    $profilePath = Join-Path $KrakenHome ("compute\{0}\profile.json" -f $Plugin)
    if (-not (Test-Path -LiteralPath $profilePath)) {
        Write-ProfileFile -PluginId $Plugin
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
    if (-not $NoStart) {
        & $daemonScript -Command start -Plugin $pluginId -Profile $profilePath -PythonExe $PythonExe -KrakenHome $KrakenHome
    }
}
Write-Output ("installed plugins: {0}" -f ($installed -join ', '))
