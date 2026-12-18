# Remove Kraken compute agent scheduled tasks (per plugin profile or -Plugin).
# Data (profiles, tokens, logs, staging) is kept unless -PurgeData is passed.
# Exit codes: 0 success, 1 configuration error.
#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Plugin,
    [string]$KrakenHome,
    [switch]$PurgeData
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

if ($PurgeData -and $Plugin) {
    throw 'PurgeData removes shared agent data and cannot be combined with Plugin.'
}
if (-not $KrakenHome) {
    $KrakenHome = Join-Path $env:ProgramData 'Kraken\Agent'
}
$daemonScript = Join-Path $PSScriptRoot 'worker-daemon.ps1'
if (-not (Test-Path -LiteralPath $daemonScript)) {
    Write-Error "worker-daemon.ps1 not next to uninstall.ps1"
    exit 1
}

$plugins = @()
if ($Plugin) {
    $plugins += $Plugin
} else {
    $computeRoot = Join-Path $KrakenHome 'compute'
    if (Test-Path -LiteralPath $computeRoot) {
        Get-ChildItem -LiteralPath $computeRoot -Directory | ForEach-Object {
            if (Test-Path -LiteralPath (Join-Path $_.FullName 'profile.json')) {
                $plugins += $_.Name
            }
        }
    }
}

if ($plugins.Count -eq 0) {
    Write-Output 'no plugin profiles found; nothing to uninstall'
} else {
    foreach ($pluginId in $plugins) {
        & $daemonScript -Command uninstall -Plugin $pluginId -KrakenHome $KrakenHome
    }
    Write-Output ("tasks removed for: {0}" -f ($plugins -join ', '))
}

if ($PurgeData -and $plugins.Count -gt 0) {
    $root = (Get-Item -LiteralPath $KrakenHome).FullName
    if ($root -eq [IO.Path]::GetPathRoot($root)) { throw 'Cannot purge a drive root.' }
    Remove-Item -LiteralPath $root -Recurse -Force
    Write-Output ("data removed: {0}" -f $root)
}
