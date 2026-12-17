# Roll back the Kraken compute agent code and restart the daemons.
#
# Two rollback sources:
#   -GitRef   <sha|tag|branch>  git checkout inside -SourceRoot (repo-based installs)
#   -FromZip  <path.zip>        mirror zip contents over -SourceRoot (package installs)
#
# One of the two is required. All supervised plugin daemons are stopped first
# and restarted at the end unless -NoRestart is given.
#
# Exit codes: 0 success, 1 usage error, 2 rollback failure.
#Requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$SourceRoot,
    [string]$GitRef,
    [string]$FromZip,
    [string]$KrakenHome,
    [switch]$NoRestart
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

if (-not $GitRef -and -not $FromZip) {
    Write-Error 'pass -GitRef <ref> or -FromZip <path.zip>'
    exit 1
}
if ($GitRef -and $FromZip) {
    Write-Error 'pass only one of -GitRef / -FromZip'
    exit 1
}
if (-not (Test-Path -LiteralPath $SourceRoot)) {
    Write-Error ("source root not found: {0}" -f $SourceRoot)
    exit 1
}
if (-not $KrakenHome) {
    $KrakenHome = Join-Path $env:ProgramData 'Kraken\Agent'
}
$daemonScript = Join-Path $PSScriptRoot 'worker-daemon.ps1'

function Get-InstalledPlugins {
    $found = @()
    $computeRoot = Join-Path $KrakenHome 'compute'
    if (Test-Path -LiteralPath $computeRoot) {
        Get-ChildItem -LiteralPath $computeRoot -Directory | ForEach-Object {
            if (Test-Path -LiteralPath (Join-Path $_.FullName 'profile.json')) {
                $found += $_.Name
            }
        }
    }
    return $found
}

$plugins = Get-InstalledPlugins
foreach ($pluginId in $plugins) {
    Invoke-QuietNative { & $daemonScript -Command stop -Plugin $pluginId -KrakenHome $KrakenHome } | Out-Null
}
Write-Output ("stopped plugins: {0}" -f ($plugins -join ', '))

if ($GitRef) {
    Push-Location $SourceRoot
    try {
    Invoke-QuietNative { & git.exe checkout $GitRef }
        if ($LASTEXITCODE -ne 0) { Write-Error ("git checkout {0} failed" -f $GitRef); exit 2 }
        Write-Output ("checked out: {0}" -f $GitRef)
    } finally {
        Pop-Location
    }
} else {
    if (-not (Test-Path -LiteralPath $FromZip)) {
        Write-Error ("zip not found: {0}" -f $FromZip)
        exit 1
    }
    $stage = Join-Path $env:TEMP ('kraken-rollback-{0}' -f $PID)
    try {
        Expand-Archive -LiteralPath $FromZip -DestinationPath $stage -Force
        Invoke-QuietNative { & robocopy.exe $stage $SourceRoot /MIR /XD .venv .git __pycache__ /NFL /NDL /NJH /NJS } | Out-Null
        # robocopy exit codes 0-7 are success.
        if ($LASTEXITCODE -ge 8) { Write-Error ("robocopy mirror failed with code {0}" -f $LASTEXITCODE); exit 2 }
        Write-Output ("mirrored {0} -> {1}" -f $FromZip, $SourceRoot)
    } finally {
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

if (-not $NoRestart) {
    foreach ($pluginId in $plugins) {
        Invoke-QuietNative { & $daemonScript -Command start -Plugin $pluginId -KrakenHome $KrakenHome } | Out-Null
    }
    Write-Output ("restarted plugins: {0}" -f ($plugins -join ', '))
}
Write-Output 'rollback complete'
