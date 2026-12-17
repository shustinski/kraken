# Kraken compute agent host health check.
#
# Runs a fixed list of checks and prints a table (default) or JSON (-Json).
# Exit codes: 0 = healthy (all OK/warn with warn-only), 1 = degraded, 2 = critical.
#Requires -Version 5.1
[CmdletBinding()]
param(
    [switch]$Json,
    [string]$KrakenHome,
    [string]$PythonExe,
    [int]$LogStaleMinutes = 15,
    [double]$MinFreeDiskGb = 5
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

if (-not $KrakenHome) {
    $KrakenHome = Join-Path $env:ProgramData 'Kraken\Agent'
}

$results = New-Object System.Collections.ArrayList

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

function Add-Result {
    param([string]$Name, [string]$Status, [string]$Detail)
    [void]$results.Add([pscustomobject]@{ name = $Name; status = $Status; detail = $Detail })
}

function Get-Python {
    if ($PythonExe) { return $PythonExe }
    $cmd = Get-Command 'python' -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

# 1. Python interpreter present.
$python = Get-Python
if ($python) { Add-Result 'python-present' 'ok' $python } else { Add-Result 'python-present' 'critical' 'python not found; pass -PythonExe' }

# 2. Python version >= 3.11.
$pyVersion = ''
if ($python) {
    $versionLine = (Invoke-QuietNative { & $python --version } | Select-Object -First 1)
    if ($versionLine -match '(\d+)\.(\d+)') {
        $pyVersion = '{0}.{1}' -f $Matches[1], $Matches[2]
        if ([int]$Matches[1] -ge 3 -and [int]$Matches[2] -ge 11) {
            Add-Result 'python-version' 'ok' $pyVersion
        } else {
            Add-Result 'python-version' 'critical' ("need >= 3.11, got {0}" -f $pyVersion)
        }
    } else {
        Add-Result 'python-version' 'critical' ("cannot parse version from: {0}" -f $versionLine)
    }
} else {
    Add-Result 'python-version' 'critical' 'no python'
}

# 3. kraken_agent importable.
if ($python) {
    Invoke-QuietNative { & $python -c 'import kraken_agent' } | Out-Null
    if ($LASTEXITCODE -eq 0) { Add-Result 'kraken-agent-import' 'ok' '' }
    else { Add-Result 'kraken-agent-import' 'critical' 'python -c "import kraken_agent" failed' }
} else {
    Add-Result 'kraken-agent-import' 'critical' 'no python'
}

# Collect plugin profiles: 4-6 checks per profile are aggregated.
$computeRoot = Join-Path $KrakenHome 'compute'
$profiles = @()
if (Test-Path -LiteralPath $computeRoot) {
    Get-ChildItem -LiteralPath $computeRoot -Directory | ForEach-Object {
        $candidate = Join-Path $_.FullName 'profile.json'
        if (Test-Path -LiteralPath $candidate) {
            $profiles += [pscustomobject]@{ Plugin = $_.Name; Path = $candidate }
        }
    }
}
if ($profiles.Count -gt 0) { Add-Result 'profiles-present' 'ok' ($profiles.Plugin -join ', ') }
else { Add-Result 'profiles-present' 'critical' ("no profiles under {0}" -f $computeRoot) }

$serverUrls = @()
foreach ($profile in $profiles) {
    # 4. Profile JSON parses with required keys.
    $data = $null
    try {
        $data = Get-Content -LiteralPath $profile.Path -Raw | ConvertFrom-Json
        if (-not $data.server_url) { throw 'missing server_url' }
        Add-Result ("profile-json-{0}" -f $profile.Plugin) 'ok' ''
    } catch {
        Add-Result ("profile-json-{0}" -f $profile.Plugin) 'critical' $_.Exception.Message
        continue
    }
    $serverUrls += $data.server_url

    # 5. Token file exists.
    $tokenOk = $false
    if ($data.token_file -and (Test-Path -LiteralPath $data.token_file)) { $tokenOk = $true }
    if ($tokenOk) { Add-Result ("token-file-{0}" -f $profile.Plugin) 'ok' $data.token_file }
    else { Add-Result ("token-file-{0}" -f $profile.Plugin) 'critical' ("missing token_file {0}" -f $data.token_file) }

    # 6. Token readable (DPAPI decrypt or plaintext).
    if ($tokenOk -and $python) {
        $snippet = @'
import sys
from pathlib import Path
raw = Path(sys.argv[1]).read_bytes()
try:
    from kraken_server.configuration import unprotect_secret
    token = unprotect_secret(Path(sys.argv[1]))
except Exception:
    try:
        token = raw.decode("utf-8-sig").strip()
    except Exception:
        token = ""
sys.exit(0 if token else 1)
'@
        $snippetFile = Join-Path $env:TEMP ('kraken_token_check_{0}.py' -f $PID)
        Set-Content -LiteralPath $snippetFile -Value $snippet -Encoding UTF8
        try {
            Invoke-QuietNative { & $python $snippetFile $data.token_file } | Out-Null
            if ($LASTEXITCODE -eq 0) { Add-Result ("token-readable-{0}" -f $profile.Plugin) 'ok' '' }
            else { Add-Result ("token-readable-{0}" -f $profile.Plugin) 'critical' 'token file empty or undecryptable' }
        } finally {
            Remove-Item -LiteralPath $snippetFile -Force -ErrorAction SilentlyContinue
        }
    }

    # 7. Supervisor process running (pid file).
    $pidFile = Join-Path $KrakenHome ("run\worker-{0}.pid" -f $profile.Plugin)
    if (Test-Path -LiteralPath $pidFile) {
        $raw = (Get-Content -LiteralPath $pidFile | Select-Object -First 1)
        $value = 0
        if ([int]::TryParse($raw.Trim(), [ref]$value) -and (Get-Process -Id $value -ErrorAction SilentlyContinue)) {
            Add-Result ("daemon-running-{0}" -f $profile.Plugin) 'ok' ("pid {0}" -f $value)
        } else {
            Add-Result ("daemon-running-{0}" -f $profile.Plugin) 'degraded' 'pid file stale'
        }
    } else {
        Add-Result ("daemon-running-{0}" -f $profile.Plugin) 'degraded' 'not running'
    }

    # 8. Scheduled task registered.
    $taskName = 'Kraken Agent {0}' -f $profile.Plugin
    $task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($task) { Add-Result ("task-registered-{0}" -f $profile.Plugin) 'ok' $taskName }
    else { Add-Result ("task-registered-{0}" -f $profile.Plugin) 'degraded' 'logon task missing' }

    # 9. Log freshness.
    $logFile = Join-Path $KrakenHome ("logs\worker-{0}.log" -f $profile.Plugin)
    if (Test-Path -LiteralPath $logFile) {
        $age = [int]((Get-Date) - (Get-Item -LiteralPath $logFile).LastWriteTime).TotalMinutes
        if ($age -le $LogStaleMinutes) { Add-Result ("log-fresh-{0}" -f $profile.Plugin) 'ok' ("{0}m old" -f $age) }
        else { Add-Result ("log-fresh-{0}" -f $profile.Plugin) 'degraded' ("{0}m old" -f $age) }
        # 10. Fatal markers in the tail of the log.
        $tail = Get-Content -LiteralPath $logFile -Tail 50 -ErrorAction SilentlyContinue
        $fatal = $tail | Where-Object { $_ -match 'FATAL|Traceback|CRITICAL' } | Select-Object -First 1
        if ($fatal) { Add-Result ("log-clean-{0}" -f $profile.Plugin) 'degraded' $fatal }
        else { Add-Result ("log-clean-{0}" -f $profile.Plugin) 'ok' '' }
    } else {
        Add-Result ("log-fresh-{0}" -f $profile.Plugin) 'degraded' 'no log yet'
    }
}

# 11. Server reachable (/api/v1/health on each configured server_url).
$uniqueUrls = $serverUrls | Sort-Object -Unique
foreach ($url in $uniqueUrls) {
    try {
        $response = Invoke-WebRequest -Uri ($url.TrimEnd('/') + '/api/v1/health') -UseBasicParsing -TimeoutSec 5
        if ($response.StatusCode -eq 200) { Add-Result ("server-health-{0}" -f $url) 'ok' '200' }
        else { Add-Result ("server-health-{0}" -f $url) 'degraded' ("HTTP {0}" -f $response.StatusCode) }
    } catch {
        Add-Result ("server-health-{0}" -f $url) 'critical' $_.Exception.Message
    }
}

# 12. Free disk on the Kraken home volume.
$drive = (Split-Path -Qualifier $KrakenHome) + '\'
$driveInfo = New-Object System.IO.DriveInfo($drive)
$freeGb = [Math]::Round($driveInfo.AvailableFreeSpace / 1GB, 1)
if ($freeGb -ge $MinFreeDiskGb) { Add-Result 'disk-free' 'ok' ("{0} GB free on {1}" -f $freeGb, $drive) }
elseif ($freeGb -ge 1) { Add-Result 'disk-free' 'degraded' ("{0} GB free on {1}" -f $freeGb, $drive) }
else { Add-Result 'disk-free' 'critical' ("{0} GB free on {1}" -f $freeGb, $drive) }

# 13. Staging writable.
$stagingProbe = Join-Path $computeRoot '.write-probe'
try {
    if (-not (Test-Path -LiteralPath $computeRoot)) { New-Item -ItemType Directory -Path $computeRoot -Force | Out-Null }
    Set-Content -LiteralPath $stagingProbe -Value 'probe' -Encoding ASCII
    Remove-Item -LiteralPath $stagingProbe -Force
    Add-Result 'home-writable' 'ok' $KrakenHome
} catch {
    Add-Result 'home-writable' 'critical' $_.Exception.Message
}

# 14. plugins_config (plugin-registry.json) valid when present.
$registry = Join-Path $KrakenHome 'plugin-registry.json'
if (Test-Path -LiteralPath $registry) {
    try {
        [void](Get-Content -LiteralPath $registry -Raw | ConvertFrom-Json)
        Add-Result 'registry-json' 'ok' $registry
    } catch {
        Add-Result 'registry-json' 'critical' $_.Exception.Message
    }
} else {
    Add-Result 'registry-json' 'warn' ("no registry at {0}" -f $registry)
}

# 15. No stale stop flags.
$staleFlags = @()
Get-ChildItem -LiteralPath (Join-Path $KrakenHome 'run') -Filter 'worker-*.stopped' -File -ErrorAction SilentlyContinue |
    Where-Object { $_.LastWriteTime -lt (Get-Date).AddHours(-1) } | ForEach-Object { $staleFlags += $_.Name }
if ($staleFlags.Count -eq 0) { Add-Result 'stop-flags-clean' 'ok' '' }
else { Add-Result 'stop-flags-clean' 'warn' ($staleFlags -join ', ') }

# Roll up.
$statuses = $results | ForEach-Object { $_.status }
$exit = 0
if ($statuses -contains 'critical') { $exit = 2 }
elseif ($statuses -contains 'degraded') { $exit = 1 }
elseif ($statuses -contains 'warn') { $exit = 1 }

if ($Json) {
    [pscustomobject]@{
        time = (Get-Date -Format 'o')
        krakenHome = $KrakenHome
        exitCode = $exit
        checks = $results
    } | ConvertTo-Json -Depth 4
} else {
    $results | Format-Table -AutoSize
    Write-Output ("healthcheck exit code: {0}" -f $exit)
}
exit $exit
