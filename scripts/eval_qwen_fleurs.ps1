<#
Score the pinned Qwen3-ASR 0.6B Q8_0 artifact on the local FLEURS-R Persian
clean and synthetic-noise smoke subsets through Wavo Vulkan and transcribe.cpp
VkCompute. The corpus references are tracked; model weights, project state,
full hypotheses and complete CLI JSON stay under ignored tmp. Stdout contains
scores and run metadata only.
#>
param(
    [string]$LectureTronExe = (Join-Path $PSScriptRoot '..\target\release\lecturetron.exe'),
    [string]$ModelPath = (Join-Path $PSScriptRoot '..\tmp\real-test-data\pinned-qwen-models\qwen3-asr-0.6b\Qwen3-ASR-0.6B-Q8_0.gguf')
)

$ErrorActionPreference = 'Stop'
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$corpusRoot = Join-Path $repoRoot 'eval\corpora\fleurs-fa-smoke'
$outputRoot = Join-Path $repoRoot 'tmp\qwen-fleurs-eval'

if (-not (Test-Path -LiteralPath $LectureTronExe -PathType Leaf)) {
    throw "LectureTron CLI executable not found: $LectureTronExe"
}
if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
    throw "Pinned Qwen3-ASR artifact not found: $ModelPath"
}
$expectedModelHash = 'f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8'
$modelHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $ModelPath).Hash.ToLowerInvariant()
if ($modelHash -ne $expectedModelHash) {
    throw "Pinned Qwen3-ASR artifact digest mismatch: $modelHash"
}

$runRoot = Join-Path $outputRoot (Get-Date -Format 'yyyyMMdd-HHmmss')
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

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

$results = foreach ($dataset in @(
    @{ name = 'clean'; manifest = (Join-Path $corpusRoot 'manifest.toml') },
    @{ name = 'synthetic-10db'; manifest = (Join-Path $corpusRoot 'manifest-noisy-10db.toml') }
)) {
    foreach ($backend in @('wavo', 'transcribe-cpp')) {
        $label = "$($dataset.name)-$backend"
        $hypothesisDirectory = Join-Path $runRoot "$label-hypotheses"
        $stateDirectory = Join-Path $runRoot "$label-state"
        $modelId = if ($backend -eq 'wavo') { 'qwen3-asr-0.6b' } else { 'transcribe-qwen3-asr-0.6b-q8_0' }

        $evaluation = Invoke-LectureTronJson -Arguments @(
            'eval', 'transcribe', '--json', '--manifest', $dataset.manifest,
            '--model-id', $modelId, '--model-path', $ModelPath,
            '--backend', $backend, '--vulkan',
            '--output-dir', $hypothesisDirectory, '--state-dir', $stateDirectory
        ) -OutputPath (Join-Path $runRoot "$label-transcribe.json") `
            -LogPath (Join-Path $runRoot "$label-transcribe.log") -Operation "$label inference"
        $items = @($evaluation.result.data.items)
        if ($items.Count -ne 8) {
            throw "$label returned $($items.Count) items; expected 8. Inspect the ignored run output."
        }
        $devices = @($items | ForEach-Object { $_.actual_device_json | ConvertFrom-Json })
        if (@($devices | Where-Object { $_.api -ne 'vulkan' }).Count -gt 0) {
            throw "$label did not use Vulkan for every item."
        }
        $segments = ($items | Measure-Object -Property segment_count -Sum).Sum
        $elapsed = ($items | Measure-Object -Property elapsed_ms -Sum).Sum

        $score = Invoke-LectureTronJson -Arguments @(
            'eval', 'corpus', '--json', '--manifest', $dataset.manifest,
            '--hypothesis-dir', $hypothesisDirectory
        ) -OutputPath (Join-Path $runRoot "$label-score.json") `
            -LogPath (Join-Path $runRoot "$label-score.log") -Operation "$label scoring"
        $metrics = $score.result.data
        if ($metrics.skipped_items.Count -ne 0 -or $metrics.items.Count -ne 8) {
            throw "$label scoring skipped items or returned an incomplete corpus."
        }

        [pscustomobject]@{
            dataset = $dataset.name
            backend = $backend
            model_id = $modelId
            actual_device = (($devices | Select-Object -ExpandProperty adapter_id | Sort-Object -Unique) -join ', ')
            items = $metrics.items.Count
            segments = $segments
            reference_chars = $metrics.language_scores[0].reference_chars
            reference_words = $metrics.language_scores[0].reference_words
            weighted_cer = $metrics.mean_cer
            weighted_wer = $metrics.mean_wer
            elapsed_ms = $elapsed
        }
    }
}

[pscustomobject]@{
    schema_version = 1
    model_sha256 = $modelHash
    output_directory = $runRoot
    results = @($results)
    transcript_text_printed = $false
} | ConvertTo-Json -Depth 4 -Compress
