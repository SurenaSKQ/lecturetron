<#
Fetch and run the pinned Persian Whisper large-v3-turbo Q4_K_M artifact on
CPU and/or Vulkan. Full CLI JSON and logs (including any transcript text) stay
under ignored tmp; stdout contains only verification metadata.
#>
param(
    [string]$LectureTronExe = (Join-Path $PSScriptRoot '..\target\release\lecturetron.exe'),
    [string]$TestDataDirectory = (Join-Path $PSScriptRoot '..\tmp\real-test-data'),
    [string]$ModelsDirectory = (Join-Path $PSScriptRoot '..\tmp\real-test-data\pinned-models'),
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '..\tmp\persian-whisper-turbo-smoke'),
    [ValidateSet('cpu', 'vulkan')]
    [string[]]$Devices = @('cpu', 'vulkan'),
    [ValidateRange(1, 3600)]
    [int]$MinimumAudioSeconds = 30,
    [ValidateRange(1, 3600)]
    [int]$MaximumAudioSeconds = 120
)

$ErrorActionPreference = 'Stop'
$variantId = 'transcribe-whisper-large-v3-turbo-persian-q4_k_m'
$expectedModelHash = '43f7fe2f3b3eb9b1f24274f6c9d720ec54f708143650c1871d547f1b09ddbbb6'

if (-not (Test-Path -LiteralPath $LectureTronExe -PathType Leaf)) {
    throw "LectureTron CLI executable not found: $LectureTronExe"
}
if ($MinimumAudioSeconds -ge $MaximumAudioSeconds) {
    throw 'MinimumAudioSeconds must be less than MaximumAudioSeconds.'
}

$TestDataDirectory = [System.IO.Path]::GetFullPath($TestDataDirectory)
$ModelsDirectory = [System.IO.Path]::GetFullPath($ModelsDirectory)
$OutputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)

$ffprobe = (Get-Command ffprobe -ErrorAction Stop).Source
$audioCandidates = foreach ($file in Get-ChildItem -LiteralPath $TestDataDirectory -Filter '*.opus' -File -Recurse) {
    $durationText = & $ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 $file.FullName
    if ($LASTEXITCODE -ne 0) {
        throw 'ffprobe failed while inspecting a local Opus fixture.'
    }
    $duration = [double]::Parse(($durationText -join '').Trim(), [Globalization.CultureInfo]::InvariantCulture)
    if ($duration -ge $MinimumAudioSeconds -and $duration -le $MaximumAudioSeconds) {
        [pscustomobject]@{ Path = $file.FullName; DurationSeconds = $duration; Bytes = $file.Length }
    }
}
$audio = $audioCandidates | Sort-Object DurationSeconds | Select-Object -First 1
if ($null -eq $audio) {
    throw "No Opus fixture between $MinimumAudioSeconds and $MaximumAudioSeconds seconds was found."
}

function Invoke-LectureTronJson {
    param(
        [Parameter(Mandatory)] [string[]]$Arguments,
        [Parameter(Mandatory)] [string]$OutputPath,
        [Parameter(Mandatory)] [string]$LogPath,
        [Parameter(Mandatory)] [string]$Operation
    )
    & $LectureTronExe @Arguments 1> $OutputPath 2> $LogPath
    if ($LASTEXITCODE -ne 0) {
        throw "LectureTron $Operation failed (exit $LASTEXITCODE); inspect the ignored log at $LogPath."
    }
    Get-Content -LiteralPath $OutputPath -Raw | ConvertFrom-Json
}

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$runDirectory = Join-Path $OutputDirectory $stamp
New-Item -ItemType Directory -Force -Path $runDirectory | Out-Null
$fetch = Invoke-LectureTronJson -Arguments @(
    'models', 'fetch', '--json', '--models-dir', $ModelsDirectory, $variantId
) -OutputPath (Join-Path $runDirectory 'fetch.json') `
    -LogPath (Join-Path $runDirectory 'fetch.log') -Operation 'pinned model fetch'
$modelPath = $fetch.result.data.path
if (-not [System.IO.Path]::IsPathRooted($modelPath)) {
    $modelPath = Join-Path (Get-Location).Path $modelPath
}
$modelPath = [System.IO.Path]::GetFullPath($modelPath)
if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
    throw "Fetched model artifact not found at $modelPath."
}
$modelHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $modelPath).Hash.ToLowerInvariant()
if ($modelHash -ne $expectedModelHash) {
    throw "Pinned model artifact digest mismatch: $modelHash"
}

$results = foreach ($device in $Devices) {
    $deviceDirectory = Join-Path $runDirectory $device
    $projectsDirectory = Join-Path $deviceDirectory 'projects'
    New-Item -ItemType Directory -Force -Path $projectsDirectory | Out-Null

    $created = Invoke-LectureTronJson -Arguments @(
        'project', 'new', '--json', '--projects-dir', $projectsDirectory, "persian-whisper-$device"
    ) -OutputPath (Join-Path $deviceDirectory 'created.json') `
        -LogPath (Join-Path $deviceDirectory 'create.log') -Operation "$device project creation"
    $projectPath = $created.result.data.path

    $source = Invoke-LectureTronJson -Arguments @(
        'project', 'add-audio', '--json', $projectPath, $audio.Path
    ) -OutputPath (Join-Path $deviceDirectory 'source.json') `
        -LogPath (Join-Path $deviceDirectory 'source.log') -Operation "$device audio import"
    $sourceId = $source.result.data.id

    $arguments = @(
        'project', 'transcribe', '--json', '--backend', 'transcribe-cpp', '--source-id', $sourceId
    )
    if ($device -eq 'cpu') {
        $arguments += '--cpu'
    } else {
        $arguments += '--vulkan'
    }
    $arguments += @($projectPath, $modelPath)
    $run = Invoke-LectureTronJson -Arguments $arguments `
        -OutputPath (Join-Path $deviceDirectory 'transcribe.json') `
        -LogPath (Join-Path $deviceDirectory 'transcribe.log') -Operation "$device transcription"
    $summary = $run.result.data
    $actualDevice = $summary.run.actual_device_json | ConvertFrom-Json
    if (
        $summary.run.state -ne 'complete' -or
        $summary.run.chunks_done -ne $summary.run.chunks_total -or
        $summary.run.chunks_failed -ne 0 -or
        $actualDevice.api -ne $device
    ) {
        throw "$device run did not complete on the requested API; inspect ignored output under $deviceDirectory."
    }

    [pscustomobject]@{
        requested_device = $device
        actual_device = $actualDevice.api
        adapter_id = $actualDevice.adapter_id
        chunks_done = $summary.run.chunks_done
        chunks_total = $summary.run.chunks_total
        chunks_failed = $summary.run.chunks_failed
        segment_count = $summary.segment_count
        elapsed_ms = $summary.run.elapsed_ms
    }
}

[pscustomobject]@{
    schema_version = 1
    model_id = $variantId
    model_sha256 = $modelHash
    audio_duration_seconds = [math]::Round($audio.DurationSeconds, 3)
    results = @($results)
    transcript_text_printed = $false
    output_directory = $runDirectory
} | ConvertTo-Json -Depth 4 -Compress
