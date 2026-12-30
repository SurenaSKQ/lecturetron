<#
Evaluate the pinned Persian Whisper Q4_K_M candidate on the pinned eight-item
FLEURS-R Persian subset. Runs clean and synthetic 10 dB audio on CPU and
Vulkan. Transcript-bearing output stays under ignored tmp; stdout is aggregate
metrics and device metadata only.
#>
param(
    [string]$LectureTronExe = (Join-Path $PSScriptRoot '..\target\release\lecturetron.exe'),
    [string]$CorpusDirectory = (Join-Path $PSScriptRoot '..\tmp\persian-whisper-fleurs'),
    [string]$ModelsDirectory = (Join-Path $PSScriptRoot '..\tmp\pinned-models'),
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '..\tmp\persian-whisper-fleurs-eval'),
    [ValidateSet('cpu', 'vulkan')]
    [string[]]$Devices = @('cpu', 'vulkan')
)

$ErrorActionPreference = 'Stop'
$variantId = 'transcribe-whisper-large-v3-turbo-persian-q4_k_m'
$expectedModelHash = '43f7fe2f3b3eb9b1f24274f6c9d720ec54f708143650c1871d547f1b09ddbbb6'
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$CorpusDirectory = [System.IO.Path]::GetFullPath($CorpusDirectory)
$ModelsDirectory = [System.IO.Path]::GetFullPath($ModelsDirectory)
$OutputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)

if (-not (Test-Path -LiteralPath $LectureTronExe -PathType Leaf)) {
    throw "LectureTron CLI executable not found: $LectureTronExe"
}
& python (Join-Path $repoRoot 'scripts\prepare_fleurs_smoke.py') --output-dir $CorpusDirectory --limit 8
if ($LASTEXITCODE -ne 0) {
    throw 'Could not prepare the pinned FLEURS-R Persian smoke corpus.'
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
        throw "LectureTron $Operation failed (exit $LASTEXITCODE); inspect ignored log $LogPath."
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

$results = foreach ($dataset in @(
    @{ name = 'clean'; manifest = (Join-Path $CorpusDirectory 'manifest.toml') },
    @{ name = 'synthetic-10db'; manifest = (Join-Path $CorpusDirectory 'manifest-noisy-10db.toml') }
)) {
    foreach ($device in $Devices) {
        $label = "$($dataset.name)-$device"
        $hypothesisDirectory = Join-Path $runDirectory "$label-hypotheses"
        $stateDirectory = Join-Path $runDirectory "$label-state"
        $deviceFlag = if ($device -eq 'cpu') { '--cpu' } else { '--vulkan' }

        $evaluation = Invoke-LectureTronJson -Arguments @(
            'eval', 'transcribe', '--json', '--manifest', $dataset.manifest,
            '--model-id', $variantId, '--model-path', $modelPath,
            '--backend', 'transcribe-cpp', $deviceFlag,
            '--output-dir', $hypothesisDirectory, '--state-dir', $stateDirectory
        ) -OutputPath (Join-Path $runDirectory "$label-transcribe.json") `
            -LogPath (Join-Path $runDirectory "$label-transcribe.log") -Operation "$label inference"
        $items = @($evaluation.result.data.items)
        if ($items.Count -ne 8) {
            throw "$label returned $($items.Count) items; expected 8. Inspect ignored run output."
        }
        $devicesFound = @($items | ForEach-Object { $_.actual_device_json | ConvertFrom-Json })
        if (@($devicesFound | Where-Object { $_.api -ne $device }).Count -gt 0) {
            throw "$label did not use $device for every item."
        }

        $score = Invoke-LectureTronJson -Arguments @(
            'eval', 'corpus', '--json', '--manifest', $dataset.manifest,
            '--hypothesis-dir', $hypothesisDirectory
        ) -OutputPath (Join-Path $runDirectory "$label-score.json") `
            -LogPath (Join-Path $runDirectory "$label-score.log") -Operation "$label scoring"
        $metrics = $score.result.data
        if ($metrics.skipped_items.Count -ne 0 -or $metrics.items.Count -ne 8) {
            throw "$label scoring returned an incomplete corpus."
        }

        [pscustomobject]@{
            dataset = $dataset.name
            requested_device = $device
            actual_device = (($devicesFound | Select-Object -ExpandProperty api | Sort-Object -Unique) -join ',')
            adapter_ids = (($devicesFound | ForEach-Object {
                if ($_.PSObject.Properties['adapter_id']) { $_.adapter_id }
            } | Where-Object { $_ } | Sort-Object -Unique) -join ', ')
            items = $metrics.items.Count
            mean_cer = $metrics.mean_cer
            mean_wer = $metrics.mean_wer
            elapsed_ms = ($items | Measure-Object -Property elapsed_ms -Sum).Sum
        }
    }
}

[pscustomobject]@{
    schema_version = 1
    model_id = $variantId
    model_sha256 = $modelHash
    corpus = 'FLEURS-R fa_ir pinned test subset (8 items)'
    results = @($results)
    transcript_text_printed = $false
    output_directory = $runDirectory
} | ConvertTo-Json -Depth 4 -Compress
