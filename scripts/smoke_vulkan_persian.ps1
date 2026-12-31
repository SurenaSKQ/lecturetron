<#
Run the pinned Qwen3-ASR artifact through Wavo Vulkan and transcribe.cpp
VkCompute on a local Persian Opus fixture. Inputs and complete CLI JSON
(including transcript text) remain under ignored tmp; stdout contains metadata
only. This is a manual integration smoke, not an accuracy or VRAM benchmark.
#>
param(
    [string]$LectureTronExe = (Join-Path $PSScriptRoot '..\target\release\lecturetron.exe'),
    [string]$TestDataDirectory = (Join-Path $PSScriptRoot '..\tmp\real-test-data'),
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '..\tmp\vulkan-persian-smoke'),
    [ValidateRange(1, 3600)]
    [int]$MinimumAudioSeconds = 60,
    [ValidateRange(1, 3600)]
    [int]$MaximumAudioSeconds = 120
)

$ErrorActionPreference = 'Stop'

$vulkanSdk = ((& (Join-Path $PSScriptRoot 'resolve_vulkan_sdk.ps1')) -join '').Trim()
$env:VULKAN_SDK = $vulkanSdk
$env:Path = "$(Join-Path $vulkanSdk 'Bin');$env:Path"

if (-not (Test-Path -LiteralPath $LectureTronExe -PathType Leaf)) {
    throw "LectureTron CLI executable not found: $LectureTronExe"
}
if ($MinimumAudioSeconds -ge $MaximumAudioSeconds) {
    throw 'MinimumAudioSeconds must be less than MaximumAudioSeconds.'
}

$TestDataDirectory = [System.IO.Path]::GetFullPath($TestDataDirectory)
$OutputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)
$modelPath = Join-Path $TestDataDirectory 'pinned-qwen-models\qwen3-asr-0.6b\Qwen3-ASR-0.6B-Q8_0.gguf'
$expectedModelHash = 'f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8'
if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
    throw "Pinned Qwen3-ASR artifact not found: $modelPath"
}
$modelHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $modelPath).Hash.ToLowerInvariant()
if ($modelHash -ne $expectedModelHash) {
    throw "Pinned Qwen3-ASR artifact digest mismatch: $modelHash"
}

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
    $previousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $LectureTronExe @Arguments 1> $OutputPath 2> $LogPath
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
    if ($exitCode -ne 0) {
        throw "LectureTron $Operation failed (exit $exitCode); inspect the ignored log at $LogPath."
    }
    Get-Content -LiteralPath $OutputPath -Raw | ConvertFrom-Json
}

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$results = foreach ($backend in @('wavo', 'transcribe-cpp')) {
    $backendDirectory = Join-Path $OutputDirectory $backend
    $projectsDirectory = Join-Path $backendDirectory 'projects'
    New-Item -ItemType Directory -Force -Path $backendDirectory, $projectsDirectory | Out-Null

    $created = Invoke-LectureTronJson -Arguments @(
        'project', 'new', '--json', '--projects-dir', $projectsDirectory, "vulkan-smoke-$backend"
    ) -OutputPath (Join-Path $backendDirectory 'created.json') `
        -LogPath (Join-Path $backendDirectory 'created.log') -Operation 'project creation'
    $projectPath = $created.result.data.path

    $source = Invoke-LectureTronJson -Arguments @(
        'project', 'add-audio', '--json', '--reference', $projectPath, $audio.Path
    ) -OutputPath (Join-Path $backendDirectory 'source.json') `
        -LogPath (Join-Path $backendDirectory 'source.log') -Operation 'audio import'
    $sourceId = $source.result.data.id

    $run = Invoke-LectureTronJson -Arguments @(
        'project', 'transcribe', '--json', '--backend', $backend, '--source-id', $sourceId,
        '--vulkan', $projectPath, $modelPath
    ) -OutputPath (Join-Path $backendDirectory 'run.json') `
        -LogPath (Join-Path $backendDirectory 'run.log') -Operation "$backend Vulkan transcription"
    $summary = $run.result.data
    $device = $summary.run.actual_device_json | ConvertFrom-Json
    if (
        $summary.run.state -ne 'complete' -or
        $summary.run.chunks_done -ne $summary.run.chunks_total -or
        $summary.run.chunks_failed -ne 0
    ) {
        throw "$backend did not complete every chunk; inspect its ignored run output under $backendDirectory."
    }
    if ($device.api -ne 'vulkan') {
        throw "$backend did not report Vulkan as its actual compute API."
    }

    [pscustomobject]@{
        backend = $backend
        model_id = $summary.run.model_id
        actual_device = $device.adapter_id
        audio_duration_seconds = [math]::Round($audio.DurationSeconds, 3)
        chunks_done = $summary.run.chunks_done
        chunks_total = $summary.run.chunks_total
        chunks_failed = $summary.run.chunks_failed
        segment_count = $summary.segment_count
        elapsed_ms = $summary.run.elapsed_ms
        output_revision_id = $summary.run.output_revision_id
    }
}

[pscustomobject]@{
    schema_version = 1
    fixture_bytes = $audio.Bytes
    model_sha256 = $modelHash
    results = @($results)
    transcript_text_printed = $false
} | ConvertTo-Json -Depth 4 -Compress
