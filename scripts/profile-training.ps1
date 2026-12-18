<#
.SYNOPSIS
    Launch Kraken with full NeuralImage training-step profiling enabled.

.DESCRIPTION
    Sets the profiling environment variables, starts a GPU monitor and runs the
    Hub in the same console so the training process inherits them (the trainer
    runs in mp.Process, which inherits the environment).

    Three independent data sources are collected:

    1. torch.profiler (CPU + CUDA activities, GPU memory). Enabled by
       NEURALIMAGE_TRAIN_PROFILE=1. It gives the per-kernel breakdown and, most
       importantly, shows the gaps between steps: whether the GPU waits for
       data. Artifacts: a profiles\ directory next to the model file
       (train_profile_<timestamp>.json, a Chrome trace) plus the top-N kernel
       table in the training log ("Summary of the profiler" line).
    2. Per-step phase split (data_wait / augmentation / forward / backward /
       optimizer / total) and the per-epoch total. Always published, no switch:
       the training performance metrics (CSV export in the UI) plus the
       per-epoch timing breakdown line in the training log.
    3. Per-step cProfile (-WithCProfile): every Python function inside a step,
       written to profiling*.log next to the model. It noticeably slows the
       step, so it is opt-in and must not be combined with timing comparisons.

    The GPU monitor CSV (utilization, memory, clocks) is what separates "the
    GPU is saturated" from "the GPU is waiting for input".

.PARAMETER Steps
    How many steps torch.profiler captures. Default 40.

.PARAMETER Stride
    Profile every Nth batch with cProfile (only with -WithCProfile).

.PARAMETER TopLines
    Rows in the profiler top tables.

.PARAMETER CudnnBenchmark
    auto (default), 1 or 0; passed as NEURALIMAGE_CUDNN_BENCHMARK. In auto mode
    cuDNN algorithm search is turned off for short runs (54 batches or fewer),
    so use 1 when measuring a short run.

.PARAMETER WithCProfile
    Also enable per-step cProfile. Distorts wall-clock timings.

.PARAMETER NoGpuMonitor
    Do not start nvidia-smi dmon.

.PARAMETER HubArguments
    Extra arguments for kraken-hub, for example --legacy-launcher.

.EXAMPLE
    .\scripts\profile-training.ps1

.EXAMPLE
    .\scripts\profile-training.ps1 -Steps 80 -CudnnBenchmark 1

.NOTES
    PowerShell 5.1 conventions (scripts/quality-gates.ps1). ASCII-only output:
    Windows PowerShell 5.1 reads BOM-less files as the ANSI codepage.
    How to read the results: docs/quality/neuralimage-training-profiling.md
#>
[CmdletBinding()]
param(
    [ValidateRange(1, 2147483647)][int]$Steps = 40,

    [ValidateRange(1, 2147483647)][int]$Stride = 1,

    [ValidateRange(5, 2147483647)][int]$TopLines = 40,

    [ValidateSet('auto', '0', '1')]
    [string]$CudnnBenchmark = 'auto',

    [switch]$WithCProfile,

    [switch]$NoGpuMonitor,

    [string[]]$HubArguments = @()
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

$outDir = Join-Path $repo ('.test_runtime\train-profile\' + (Get-Date).ToString('yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $outDir -Force | Out-Null
$dmonCsv = Join-Path $outDir 'gpu-dmon.csv'
$dmonLog = Join-Path $outDir 'gpu-dmon.err.log'

# Only the Hub and its children should inherit the profiling settings.
$profileEnvironment = @{
    NEURALIMAGE_TRAIN_PROFILE = '1'
    NEURALIMAGE_TRAIN_PROFILE_STEPS = [string]$Steps
    NEURALIMAGE_TRAIN_PROFILE_ROW_LIMIT = [string]$TopLines
    NEURALIMAGE_CUDNN_BENCHMARK = $CudnnBenchmark
    NEURALIMAGE_PROFILE_TRAINING = '0'
}
if ($WithCProfile) {
    $profileEnvironment.NEURALIMAGE_PROFILE_TRAINING = '1'
    $profileEnvironment.NEURALIMAGE_PROFILE_TRAINING_STEP_STRIDE = [string]$Stride
    $profileEnvironment.NEURALIMAGE_PROFILE_TOP = [string]$TopLines
}

Write-Host "[profile-training] torch.profiler enabled: steps=$Steps, cudnn_benchmark=$CudnnBenchmark"
if ($WithCProfile) {
    Write-Host "[profile-training] cProfile enabled for every $Stride batch; wall-clock times will be inflated"
}
else {
    Write-Host '[profile-training] cProfile disabled (pass -WithCProfile to enable it)'
}

# --- GPU monitor ----------------------------------------------------------------
$dmon = $null
if ($NoGpuMonitor) {
    Write-Host '[profile-training] GPU monitor skipped (-NoGpuMonitor)'
}
elseif (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Write-Host '[profile-training] nvidia-smi not found; the GPU monitor was not started'
}
else {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $dmon = Start-Process -FilePath 'nvidia-smi' `
            -ArgumentList @('dmon', '-s', 'um', '-d', '1', '-o', 'DT', '-f', ('"{0}"' -f $dmonCsv)) `
            -WindowStyle Hidden -PassThru -ErrorAction Stop
    }
    catch {
        $dmon = $null
        Set-Content -LiteralPath $dmonLog -Value $_.Exception.Message
    }
    finally {
        $ErrorActionPreference = $prev
    }
    if ($dmon) { Write-Host "[profile-training] GPU monitor: $dmonCsv (pid $($dmon.Id))" }
    else { Write-Host "[profile-training] GPU monitor failed to start; see $dmonLog" }
}

# --- launch the Hub --------------------------------------------------------------
$hub = Join-Path $repo '.venv\Scripts\kraken-hub.exe'
$hubExe = $hub
$hubArgs = @($HubArguments)
if (-not (Test-Path -LiteralPath $hub -PathType Leaf)) {
    $hubExe = 'uv'
    $hubArgs = @('run', 'kraken-hub') + $HubArguments
}
if (-not (Get-Command $hubExe -ErrorAction SilentlyContinue)) {
    if ($dmon -and -not $dmon.HasExited) { $dmon.Kill() }
    throw "kraken-hub not found: neither $hub nor uv is available"
}

Write-Host ''
Write-Host '[profile-training] Starting Kraken. Run one training and wait for it to finish;'
Write-Host '[profile-training] closing the Hub window ends the collection.'
Write-Host ''
$prev = $ErrorActionPreference
$savedEnvironment = @{}
Push-Location -LiteralPath $repo
try {
    foreach ($name in $profileEnvironment.Keys) {
        $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name)
        [Environment]::SetEnvironmentVariable($name, $profileEnvironment[$name])
    }
    $ErrorActionPreference = 'Continue'
    & $hubExe @hubArgs
    $hubExit = $LASTEXITCODE
}
finally {
    $ErrorActionPreference = $prev
    foreach ($name in $savedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $savedEnvironment[$name])
    }
    Pop-Location
    if ($dmon -and -not $dmon.HasExited) { $dmon.Kill() }
}

Write-Host ''
Write-Host '==================== training profile ===================='
Write-Host "  GPU monitor:            $dmonCsv"
Write-Host '  torch.profiler trace:   profiles\ next to the model file (train_profile_*.json)'
Write-Host '  GPU kernel table:       the profiler summary line in the training log'
Write-Host '  step and epoch phases:  training performance metrics + the per-epoch timing breakdown line'
if ($WithCProfile) {
    Write-Host '  per-step cProfile:      profiling*.log next to the model file'
}
Write-Host ("  Hub exited with code {0}" -f $hubExit)
Write-Host 'How to read the results: docs/quality/neuralimage-training-profiling.md'
exit $hubExit
