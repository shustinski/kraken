# Kraken compute agent worker daemon supervisor.
#
# Runs `python -m kraken_agent --daemon <plugin> --profile <profile.json>` under a
# restart loop with exponential backoff, tracks the child via a PID file, rotates
# daily logs and keeps N days of history. Scheduled-task integration is done by
# `install` (logon task) / `uninstall`.
#
# Commands:
#   run        Supervise one plugin daemon in the foreground (used by the task).
#   install    Register a logon scheduled task that calls `run`.
#   uninstall  Stop and remove the scheduled task.
#   start      Start the task immediately (requires install).
#   stop       Stop the supervised process tree and remember the stop request.
#   status     Report task/process/log state.
#
# Exit codes: 0 success, 1 usage/state error, 2 command failure.
#Requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('run', 'install', 'uninstall', 'start', 'stop', 'status')]
    [string]$Command = 'status',

    # Plugin id passed to `kraken_agent --daemon` (contour, neuralimage, ...).
    [ValidateSet('contour', 'neuralimage')]
    [string]$Plugin = 'contour',

    # Profile JSON: {"server_url", "resources", "token_file", "plugins_config"}.
    [string]$Profile,

    # Python interpreter that can import kraken_agent. Default: `python` on PATH.
    [string]$PythonExe,

    # Kraken home: holds compute/<plugin>/profile.json, logs, run files.
    # Default: %ProgramData%\Kraken\Agent.
    [string]$KrakenHome,

    [string]$TaskName,

    # Seconds before the backoff window stops doubling.
    [int]$MaxBackoffSeconds = 300,

    [int]$LogRetentionDays = 7
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

if (-not $KrakenHome) {
    $KrakenHome = Join-Path $env:ProgramData 'Kraken\Agent'
}
if (-not $Profile) {
    $Profile = Join-Path $KrakenHome ("compute\{0}\profile.json" -f $Plugin)
}
if (-not $TaskName) {
    $TaskName = 'Kraken Agent {0}' -f $Plugin
}
if (-not $PythonExe) {
    $pythonCommand = Get-Command 'python' -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        Write-Error 'python not found on PATH; pass -PythonExe <path>'
        exit 1
    }
    $PythonExe = $pythonCommand.Source
}

$RunDir = Join-Path $KrakenHome 'run'
$LogDir = Join-Path $KrakenHome 'logs'
$PidFile = Join-Path $RunDir ("worker-{0}.pid" -f $Plugin)
$StopFlag = Join-Path $RunDir ("worker-{0}.stopped" -f $Plugin)
$LogFile = Join-Path $LogDir ("worker-{0}.log" -f $Plugin)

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

function Ensure-Dirs {
    foreach ($dir in @($KrakenHome, $RunDir, $LogDir)) {
        if (-not (Test-Path -LiteralPath $dir)) {
            New-Item -ItemType Directory -Path $dir -Force | Out-Null
        }
    }
}

function Write-LogLine {
    param([string]$Message)
    $line = '{0} {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Write-Output $line
    try {
        Add-Content -LiteralPath $LogFile -Value $line -Encoding UTF8
    } catch {
        # Logging must never kill the supervisor.
    }
}

function Rotate-Logs {
    if (-not (Test-Path -LiteralPath $LogDir)) { return }
    $stamp = Get-Date -Format 'yyyy-MM-dd'
    Get-ChildItem -LiteralPath $LogDir -Filter ("worker-{0}.log" -f $Plugin) -File -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -lt (Get-Date).Date } |
        ForEach-Object {
            Rename-Item -LiteralPath $_.FullName -NewName ("worker-{0}.{1}.log" -f $Plugin, $stamp) -ErrorAction SilentlyContinue
        }
    Get-ChildItem -LiteralPath $LogDir -Filter ("worker-{0}.*.log" -f $Plugin) -File -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-$LogRetentionDays) } |
        Remove-Item -ErrorAction SilentlyContinue
}

function Get-SupervisedPid {
    if (-not (Test-Path -LiteralPath $PidFile)) { return $null }
    $raw = (Get-Content -LiteralPath $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    $value = 0
    if (-not [int]::TryParse(($raw | ForEach-Object { $_.Trim() }), [ref]$value)) { return $null }
    $proc = Get-Process -Id $value -ErrorAction SilentlyContinue
    if ($null -eq $proc) { return $null }
    # A PID may have been reassigned since the supervisor wrote the file.
    if ($proc.StartTime -gt (Get-Item -LiteralPath $PidFile).LastWriteTime) { return $null }
    return $value
}

function Stop-SupervisedProcess {
    $supervisorPid = Get-SupervisedPid
    if ($null -eq $supervisorPid) { return $false }
    # Kill the whole tree: the supervisor relays SIGTERM-like shutdown to kraken_agent.
    Invoke-QuietNative { & taskkill.exe /PID $supervisorPid /T /F } | Out-Null
    return $true
}

function Invoke-RunCommand {
    if (-not (Test-Path -LiteralPath $Profile)) {
        Write-LogLine ("profile not found: {0}" -f $Profile)
        exit 2
    }
    Ensure-Dirs
    Remove-Item -LiteralPath $StopFlag -Force -ErrorAction SilentlyContinue
    $backoff = 5
    Set-Content -LiteralPath $PidFile -Value $PID -Encoding ASCII
    Write-LogLine ("supervisor started pid={0} plugin={1} profile={2}" -f $PID, $Plugin, $Profile)
    try {
        while ($true) {
            if (Test-Path -LiteralPath $StopFlag) {
                Write-LogLine 'stop flag present, exiting'
                return
            }
            Rotate-Logs
            $startInfo = New-Object System.Diagnostics.ProcessStartInfo
            $startInfo.FileName = $PythonExe
            $startInfo.Arguments = ('-m kraken_agent --daemon {0} --profile "{1}" --data-dir "{2}"' -f $Plugin, $Profile, $KrakenHome)
            $startInfo.WorkingDirectory = $KrakenHome
            $startInfo.UseShellExecute = $false
            $startInfo.CreateNoWindow = $true
            $startInfo.RedirectStandardOutput = $true
            $startInfo.RedirectStandardError = $true
            $proc = New-Object System.Diagnostics.Process
            $proc.StartInfo = $startInfo
            # Drain both pipes concurrently. Waiting before reading can deadlock a verbose daemon.
            $prefix = Join-Path $LogDir ("worker-{0}.{1}" -f $Plugin, (Get-Date -Format 'yyyy-MM-dd'))
            $stdout = $stderr = $null
            try {
                $stdout = [IO.File]::Open("$prefix.out.log", 'Append', 'Write', 'Read')
                $stderr = [IO.File]::Open("$prefix.err.log", 'Append', 'Write', 'Read')
                [void]$proc.Start()
                $outTask = $proc.StandardOutput.BaseStream.CopyToAsync($stdout)
                $errTask = $proc.StandardError.BaseStream.CopyToAsync($stderr)
                Write-LogLine ("daemon started pid={0}" -f $proc.Id)
                while (-not $proc.WaitForExit(1000)) {
                    if ((Test-Path -LiteralPath $StopFlag) -or $outTask.IsFaulted -or $errTask.IsFaulted) {
                        if (-not $proc.HasExited) { $proc.Kill() }
                        $proc.WaitForExit()
                        break
                    }
                }
                [Threading.Tasks.Task]::WaitAll(@($outTask, $errTask))
                $code = $proc.ExitCode
            } finally {
                if ($stdout) { $stdout.Dispose() }
                if ($stderr) { $stderr.Dispose() }
                $proc.Dispose()
            }
            Write-LogLine ("daemon exited code={0}" -f $code)
            if (Test-Path -LiteralPath $StopFlag) { return }
            Write-LogLine ("restarting in {0}s" -f $backoff)
            $slept = 0
            while ($slept -lt $backoff) {
                if (Test-Path -LiteralPath $StopFlag) { return }
                Start-Sleep -Seconds 1
                $slept += 1
            }
            if ($backoff -lt $MaxBackoffSeconds) { $backoff = [Math]::Min($backoff * 2, $MaxBackoffSeconds) }
        }
    } finally {
        Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
        Write-LogLine 'supervisor stopped'
    }
}

function Invoke-InstallCommand {
    Ensure-Dirs
    $thisFile = $PSCommandPath
    $argument = ('-NoProfile -ExecutionPolicy Bypass -File "{0}" -Command run -Plugin "{1}" -Profile "{2}" -PythonExe "{3}" -KrakenHome "{4}"' -f `
        $thisFile, $Plugin, $Profile, $PythonExe, $KrakenHome)
    $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    $action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $argument
    $principal = New-ScheduledTaskPrincipal -UserId $identity -LogonType Interactive -RunLevel Limited
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $identity
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero)
    Register-ScheduledTask -TaskName $TaskName -Action $action -Principal $principal -Trigger $trigger -Settings $settings -Force -ErrorAction Stop | Out-Null
    Write-Output ("task registered: {0}" -f $TaskName)
}

function Invoke-UninstallCommand {
    [void](Stop-SupervisedProcess)
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Output ("task removed: {0}" -f $TaskName)
}

function Invoke-StartCommand {
    Ensure-Dirs
    Remove-Item -LiteralPath $StopFlag -Force -ErrorAction SilentlyContinue
    Start-ScheduledTask -TaskName $TaskName -ErrorAction Stop
    Write-Output ("task started: {0}" -f $TaskName)
}

function Invoke-StopCommand {
    Ensure-Dirs
    Set-Content -LiteralPath $StopFlag -Value (Get-Date -Format 'o') -Encoding ASCII
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    [void](Stop-SupervisedProcess)
    Write-Output 'stopped'
}

function Invoke-StatusCommand {
    $taskState = 'missing'
    $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($task) { $taskState = [string]$task.State }
    $supervisedPid = Get-SupervisedPid
    $logAgeMinutes = -1
    if (Test-Path -LiteralPath $LogFile) {
        $logAgeMinutes = [int]((Get-Date) - (Get-Item -LiteralPath $LogFile).LastWriteTime).TotalMinutes
    }
    [pscustomobject]@{
        Plugin          = $Plugin
        TaskName        = $TaskName
        TaskState       = $taskState
        SupervisorPid   = $supervisedPid
        Profile         = $Profile
        ProfileExists   = (Test-Path -LiteralPath $Profile)
        LogFile         = $LogFile
        LogAgeMinutes   = $logAgeMinutes
        StopFlagPresent = (Test-Path -LiteralPath $StopFlag)
    } | Format-List
}

switch ($Command) {
    'run' { Invoke-RunCommand }
    'install' { Invoke-InstallCommand }
    'uninstall' { Invoke-UninstallCommand }
    'start' { Invoke-StartCommand }
    'stop' { Invoke-StopCommand }
    'status' { Invoke-StatusCommand }
}
