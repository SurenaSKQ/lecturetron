<##
Run a real transcribe.cpp job, terminate the owning process after its run has
been persisted, and resume the same run. This is a manual native recovery
smoke; its project and complete JSON output stay under ignored `tmp`.
##>
param(
    [string]$LectureTronExe = (Join-Path $PSScriptRoot '..\target\release\lecturetron.exe'),
    [string]$TestDataDirectory = (Join-Path $PSScriptRoot '..\tmp\real-test-data'),
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '..\tmp\native-restart-smoke'),
    [ValidateSet('cpu', 'vulkan', 'cuda')]
    [string]$ComputeApi = 'vulkan',
    [ValidateRange(1, 3600)]
    [int]$MinimumAudioSeconds = 30,
    [ValidateRange(1, 3600)]
    [int]$MaximumAudioSeconds = 3600,
    [ValidateRange(1, 120)]
    [int]$KillDelaySeconds = 2,
    [ValidateRange(5, 180)]
    [int]$RunStartTimeoutSeconds = 45
)

$ErrorActionPreference = 'Stop'

function Get-FullPath([string]$Path) {
    [System.IO.Path]::GetFullPath($Path)
}

function Invoke-LectureTronJson {
    param(
        [Parameter(Mandatory)] [string[]]$Arguments,
        [Parameter(Mandatory)] [string]$Operation,
        [Parameter(Mandatory)] [string]$OutputPath,
        [Parameter(Mandatory)] [string]$LogPath
    )
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $LectureTronExe @Arguments 1> $OutputPath 2> $LogPath
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($exitCode -ne 0) {
        throw "$Operation failed (exit $exitCode); inspect $LogPath."
    }
    Get-Content -LiteralPath $OutputPath -Raw | ConvertFrom-Json
}

function Get-DeviceArguments {
    switch ($ComputeApi) {
        'cpu' { return @('--cpu') }
        'vulkan' { return @('--vulkan') }
        'cuda' { return @('--cuda-device', '0') }
    }
}

function Get-SelectedAudio([string]$Directory) {
    $ffprobe = (Get-Command ffprobe -ErrorAction Stop).Source
    $candidates = foreach ($file in Get-ChildItem -LiteralPath $Directory -Filter '*.opus' -File -Recurse) {
        $durationText = & $ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 $file.FullName
        if ($LASTEXITCODE -ne 0) {
            throw "ffprobe failed for $($file.FullName)."
        }
        $duration = [double]::Parse(($durationText -join '').Trim(), [Globalization.CultureInfo]::InvariantCulture)
        if ($duration -ge $MinimumAudioSeconds -and $duration -le $MaximumAudioSeconds) {
            [pscustomobject]@{
                path = $file.FullName
                duration_seconds = $duration
                bytes = $file.Length
            }
        }
    }
    $audio = $candidates | Sort-Object duration_seconds -Descending | Select-Object -First 1
    if ($null -eq $audio) {
        throw "No Opus fixture between $MinimumAudioSeconds and $MaximumAudioSeconds seconds was found."
    }
    $audio
}

function Get-RunRows([string]$ProjectPath, [string]$Directory, [string]$Label) {
    $result = Invoke-LectureTronJson -Arguments @('project', 'runs', '--json', $ProjectPath) `
        -Operation "$Label run listing" `
        -OutputPath (Join-Path $Directory "$Label-runs.json") `
        -LogPath (Join-Path $Directory "$Label-runs.log")
    @($result.result.data)
}

$LectureTronExe = Get-FullPath $LectureTronExe
$TestDataDirectory = Get-FullPath $TestDataDirectory
$OutputDirectory = Get-FullPath $OutputDirectory
if (-not (Test-Path -LiteralPath $LectureTronExe -PathType Leaf)) {
    throw "LectureTron CLI executable not found: $LectureTronExe"
}
if (-not (Test-Path -LiteralPath $TestDataDirectory -PathType Container)) {
    throw "Test data directory not found: $TestDataDirectory"
}
if ($MinimumAudioSeconds -ge $MaximumAudioSeconds) {
    throw 'MinimumAudioSeconds must be less than MaximumAudioSeconds.'
}

if ($ComputeApi -eq 'vulkan') {
    $vulkanSdk = ((& (Join-Path $PSScriptRoot 'resolve_vulkan_sdk.ps1')) -join '').Trim()
    $env:VULKAN_SDK = $vulkanSdk
    $env:Path = "$(Join-Path $vulkanSdk 'Bin');$env:Path"
}

$TestDataDirectory = Get-FullPath $TestDataDirectory
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$runDirectory = Join-Path $OutputDirectory $stamp
$projectsDirectory = Join-Path $runDirectory 'projects'
New-Item -ItemType Directory -Force -Path $runDirectory, $projectsDirectory | Out-Null
$audio = Get-SelectedAudio $TestDataDirectory
$modelPath = Join-Path $TestDataDirectory 'pinned-qwen-models\qwen3-asr-0.6b\Qwen3-ASR-0.6B-Q8_0.gguf'
$expectedModelHash = 'f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8'
if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
    throw "Pinned Qwen3-ASR 0.6B artifact not found: $modelPath"
}
$modelHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $modelPath).Hash.ToLowerInvariant()
if ($modelHash -ne $expectedModelHash) {
    throw "Pinned Qwen3-ASR artifact digest mismatch: $modelHash"
}

$created = Invoke-LectureTronJson -Arguments @(
    'project', 'new', '--json', '--projects-dir', $projectsDirectory, "native-restart-$ComputeApi"
) -Operation 'project creation' -OutputPath (Join-Path $runDirectory 'created.json') -LogPath (Join-Path $runDirectory 'created.log')
$projectPath = $created.result.data.path
$source = Invoke-LectureTronJson -Arguments @(
    'project', 'add-audio', '--json', $projectPath, $audio.path
) -Operation 'audio import' -OutputPath (Join-Path $runDirectory 'source.json') -LogPath (Join-Path $runDirectory 'source.log')
$sourceId = $source.result.data.id

$deviceArguments = @(Get-DeviceArguments)
$nativeArguments = @('project', 'transcribe', '--json', '--backend', 'transcribe-cpp', '--source-id', $sourceId) + $deviceArguments + @($projectPath, $modelPath)
$quotedArguments = @($nativeArguments | ForEach-Object {
        $value = [string]$_
        if ($value -match '[\s"]') {
            '"' + $value.Replace('"', '\"') + '"'
        } else {
            $value
        }
    })
$stdoutPath = Join-Path $runDirectory 'interrupted.stdout'
$stderrPath = Join-Path $runDirectory 'interrupted.stderr'
$process = Start-Process -FilePath $LectureTronExe -ArgumentList $quotedArguments `
    -WorkingDirectory (Split-Path -Parent $LectureTronExe) `
    -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru

$startedAt = Get-Date
$persistedRun = $null
while (((Get-Date) - $startedAt).TotalSeconds -lt $RunStartTimeoutSeconds) {
    if ($process.HasExited) {
        break
    }
    try {
        $rows = Get-RunRows $projectPath $runDirectory 'poll'
        $persistedRun = $rows | Where-Object { $_.state -eq 'running' } | Select-Object -First 1
        if ($null -ne $persistedRun) {
            break
        }
    } catch {
        # The project may still be in its initial publication window.
    }
    Start-Sleep -Milliseconds 500
}
if ($null -eq $persistedRun) {
    if (-not $process.HasExited) {
        Stop-Process -Id $process.Id -Force
        $process.WaitForExit()
    }
    throw 'The native process did not persist a running job before the timeout.'
}

Start-Sleep -Seconds $KillDelaySeconds
if ($process.HasExited) {
    throw 'The native process completed before the forced interruption.'
}
$runId = $persistedRun.id
Stop-Process -Id $process.Id -Force
$process.WaitForExit()

$afterKill = Get-RunRows $projectPath $runDirectory 'after-kill'
$sameRunAfterKill = @($afterKill | Where-Object { $_.id -eq $runId })
if ($sameRunAfterKill.Count -ne 1) {
    throw "The interrupted run $runId was not found exactly once after process termination."
}
if ($sameRunAfterKill[0].state -notin @('running', 'failed', 'paused', 'cancelled')) {
    throw "The interrupted run has an unexpected state: $($sameRunAfterKill[0].state)."
}

$resumeArguments = @(
    'project', 'resume', '--json', $projectPath, $runId, $modelPath, '--backend', 'transcribe-cpp'
) + $deviceArguments
$resumed = Invoke-LectureTronJson -Arguments $resumeArguments `
    -Operation 'native run resume' -OutputPath (Join-Path $runDirectory 'resumed.json') -LogPath (Join-Path $runDirectory 'resumed.log')
$summary = $resumed.result.data
$finalRows = Get-RunRows $projectPath $runDirectory 'final'
$finalRun = @($finalRows | Where-Object { $_.id -eq $runId })
if ($finalRun.Count -ne 1) {
    throw "The resumed run $runId was not found exactly once in final history."
}
$device = $summary.run.actual_device_json | ConvertFrom-Json
if (
    $summary.run.id -ne $runId -or
    $summary.run.state -ne 'complete' -or
    $summary.run.chunks_done -ne $summary.run.chunks_total -or
    $summary.run.chunks_failed -ne 0 -or
    $device.api -ne $ComputeApi -or
    @($finalRows).Count -ne 1
) {
    throw "The resumed run did not complete with the same identity, device, and history shape."
}

[pscustomobject]@{
    schema_version = 1
    compute_api = $ComputeApi
    model_sha256 = $modelHash
    audio_duration_seconds = [math]::Round($audio.duration_seconds, 3)
    run_id = $runId
    state_after_kill = $sameRunAfterKill[0].state
    chunks_reused = $summary.run.cache_reused
    chunks_done = $summary.run.chunks_done
    chunks_total = $summary.run.chunks_total
    chunks_failed = $summary.run.chunks_failed
    adapter = $device.adapter_id
    output_revision_id = $summary.run.output_revision_id
    output_directory = $runDirectory
} | ConvertTo-Json -Depth 4 -Compress
