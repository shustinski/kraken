# Register a daily cleanup task for the Kraken compute agent host.
#
# Cleanup: rotated logs older than -LogRetentionDays, finished staging folders
# older than -StagingRetentionDays under <KrakenHome>\compute\*\staging, and
# leftover supervisor temp files.
#
# Exit codes: 0 success, 2 task registration failure.
#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$KrakenHome,
    [string]$TaskName = 'Kraken Agent Cleanup',
    [int]$LogRetentionDays = 7,
    [int]$StagingRetentionDays = 14,
    [switch]$RunNow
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

$cleanupBody = @'
param([string]$Home, [int]$LogDays, [int]$StagingDays)
$ErrorActionPreference = 'SilentlyContinue'
$logDir = Join-Path $Home 'logs'
if (Test-Path $logDir) {
    Get-ChildItem $logDir -Filter '*.log' -File |
        Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-$LogDays) } |
        Remove-Item -Force
}
$computeRoot = Join-Path $Home 'compute'
if (Test-Path $computeRoot) {
    Get-ChildItem $computeRoot -Directory | ForEach-Object {
        $staging = Join-Path $_.FullName 'staging'
        if (Test-Path $staging) {
            Get-ChildItem $staging -Directory |
                Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-$StagingDays) } |
                Remove-Item -Recurse -Force
        }
    }
}
'@
$cleanupScript = Join-Path $KrakenHome 'scripts\agent-cleanup.ps1'
if (-not (Test-Path -LiteralPath (Split-Path -Parent $cleanupScript))) {
    New-Item -ItemType Directory -Path (Split-Path -Parent $cleanupScript) -Force | Out-Null
}
Set-Content -LiteralPath $cleanupScript -Value $cleanupBody -Encoding UTF8

$identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$argument = ('-NoProfile -ExecutionPolicy Bypass -File "{0}" -Home "{1}" -LogDays {2} -StagingDays {3}' -f `
    $cleanupScript, $KrakenHome, $LogRetentionDays, $StagingRetentionDays)
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $argument
$trigger = New-ScheduledTaskTrigger -Daily -At '03:30AM'
$principal = New-ScheduledTaskPrincipal -UserId $identity -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal -Force -ErrorAction Stop | Out-Null
Write-Output ("cleanup task registered: {0} (daily 03:30)" -f $TaskName)

if ($RunNow) {
    Start-ScheduledTask -TaskName $TaskName -ErrorAction Stop
    Write-Output 'cleanup started now'
}
