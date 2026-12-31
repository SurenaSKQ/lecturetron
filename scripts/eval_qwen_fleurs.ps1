<#
Score the pinned Qwen3-ASR 0.6B or 1.7B Q8_0 artifact on the local FLEURS-R
Persian clean and synthetic-noise smoke subsets through Wavo/Vulkan and
transcribe.cpp/Vulkan or transcribe.cpp/CUDA. The corpus references are tracked; model weights,
project state, full hypotheses and complete CLI JSON stay under ignored tmp.
Stdout contains scores and run metadata only.
#>
param(
    [string]$LectureTronExe = (Join-Path $PSScriptRoot '..\target\release\lecturetron.exe'),
    [ValidateSet('0.6b', '1.7b')]
    [string]$ModelSize = '0.6b',
    [string]$ModelPath,
    [ValidateSet('vulkan', 'cuda')]
    [string]$ComputeApi = 'vulkan',
    [ValidateRange(0, 16)]
    [int]$CudaDevice = 0
)

$ErrorActionPreference = 'Stop'

if ($ComputeApi -eq 'vulkan') {
    $vulkanSdk = ((& (Join-Path $PSScriptRoot 'resolve_vulkan_sdk.ps1')) -join '').Trim()
    $env:VULKAN_SDK = $vulkanSdk
    $env:Path = "$(Join-Path $vulkanSdk 'Bin');$env:Path"
}
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$corpusRoot = Join-Path $repoRoot 'eval\corpora\fleurs-fa-smoke'
$outputRoot = Join-Path $repoRoot 'tmp\qwen-fleurs-eval'
$sizeTag = if ($ModelSize -eq '0.6b') { '0.6B' } else { '1.7B' }
if ([string]::IsNullOrWhiteSpace($ModelPath)) {
    $ModelPath = Join-Path $repoRoot "tmp\real-test-data\pinned-qwen-models\qwen3-asr-$ModelSize\Qwen3-ASR-$sizeTag-Q8_0.gguf"
}

if (-not (Test-Path -LiteralPath $LectureTronExe -PathType Leaf)) {
    throw "LectureTron CLI executable not found: $LectureTronExe"
}
if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
    throw "Pinned Qwen3-ASR artifact not found: $ModelPath"
}
$expectedModelHash = if ($ModelSize -eq '0.6b') {
    'f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8'
} else {
    '9a0d81792dfea2d5f278b8a63deb3ea6e02139ce42c2301f32ea19c4f77526b7'
}
$modelHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $ModelPath).Hash.ToLowerInvariant()
if ($modelHash -ne $expectedModelHash) {
    throw "Pinned Qwen3-ASR artifact digest mismatch: $modelHash"
}

$runRoot = Join-Path $outputRoot (Get-Date -Format 'yyyyMMdd-HHmmss')
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null
$backends = if ($ComputeApi -eq 'cuda') { @('transcribe-cpp') } else { @('wavo', 'transcribe-cpp') }
$deviceArguments = if ($ComputeApi -eq 'cuda') {
    @('--cuda-device', [string]$CudaDevice)
} else {
    @('--vulkan')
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
        throw "LectureTron $Operation failed (exit $exitCode); inspect ignored log $LogPath."
    }
    Get-Content -LiteralPath $OutputPath -Raw | ConvertFrom-Json
}

$results = foreach ($dataset in @(
    @{ name = 'clean'; manifest = (Join-Path $corpusRoot 'manifest.toml') },
    @{ name = 'synthetic-10db'; manifest = (Join-Path $corpusRoot 'manifest-noisy-10db.toml') }
)) {
    foreach ($backend in $backends) {
        $label = "$($dataset.name)-$backend-$ComputeApi"
        $hypothesisDirectory = Join-Path $runRoot "$label-hypotheses"
        $stateDirectory = Join-Path $runRoot "$label-state"
        $modelId = if ($backend -eq 'wavo') {
            "qwen3-asr-$ModelSize"
        } else {
            "transcribe-qwen3-asr-$ModelSize-q8_0"
        }

        $evaluation = Invoke-LectureTronJson -Arguments (@(
            'eval', 'transcribe', '--json', '--manifest', $dataset.manifest,
            '--model-id', $modelId, '--model-path', $ModelPath,
            '--backend', $backend
        ) + $deviceArguments + @(
            '--output-dir', $hypothesisDirectory, '--state-dir', $stateDirectory
        )) -OutputPath (Join-Path $runRoot "$label-transcribe.json") `
            -LogPath (Join-Path $runRoot "$label-transcribe.log") -Operation "$label inference"
        $items = @($evaluation.result.data.items)
        if ($items.Count -ne 8) {
            throw "$label returned $($items.Count) items; expected 8. Inspect the ignored run output."
        }
        $devices = @($items | ForEach-Object { $_.actual_device_json | ConvertFrom-Json })
        if (@($devices | Where-Object { $_.api -ne $ComputeApi }).Count -gt 0) {
            throw "$label did not use $ComputeApi for every item."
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
            compute_api = $ComputeApi
            cuda_device = if ($ComputeApi -eq 'cuda') { $CudaDevice } else { $null }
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
    model_size = $ModelSize
    compute_api = $ComputeApi
    model_sha256 = $modelHash
    output_directory = $runRoot
    results = @($results)
    transcript_text_printed = $false
} | ConvertTo-Json -Depth 4 -Compress
