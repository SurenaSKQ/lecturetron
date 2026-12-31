<##
Create a reproducible Rust release-qualification report from the existing
CPU/Vulkan smoke checks, pinned model evaluations, planner checks, and the
durable cancellation/resume regression.

Complete command output, transcripts, project state, and logs stay under the
ignored output directory. Stdout contains one compact JSON report so this
script can be called from CI or a release checklist without exposing transcript
text in the console.
#>
param(
    [string]$LectureTronExe = (Join-Path $PSScriptRoot '..\target\release\lecturetron.exe'),
    [string]$TestDataDirectory = (Join-Path $PSScriptRoot '..\tmp\real-test-data'),
    [string]$CorpusRoot = (Join-Path $PSScriptRoot '..\eval\corpora\fleurs-fa-smoke'),
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '..\tmp\rust-qualification'),
    [ValidateSet('0.6b', '1.7b')]
    [string[]]$ModelSizes = @('0.6b', '1.7b'),
    [ValidateRange(0, 16)]
    [int]$CudaDevice = 0,
    [ValidateSet('vulkan', 'cuda')]
    [string]$EvaluationApi = 'vulkan',
    [ValidateSet('cpu', 'vulkan', 'cuda')]
    [string]$NativeRestartComputeApi = 'vulkan',
    [string]$BuildMetadataPath,
    [switch]$SkipCpu,
    [switch]$SkipVulkan,
    [switch]$SkipCuda,
    [switch]$SkipEvaluation,
    [switch]$SkipContractTests,
    [switch]$IncludeNativeRestart
)

$ErrorActionPreference = 'Stop'
$scriptVersion = '1.3.0'
$LectureTronExe = [System.IO.Path]::GetFullPath($LectureTronExe)
$buildMetadata = $null
if (-not [string]::IsNullOrWhiteSpace($BuildMetadataPath)) {
    $BuildMetadataPath = [System.IO.Path]::GetFullPath($BuildMetadataPath)
    if (-not (Test-Path -LiteralPath $BuildMetadataPath -PathType Leaf)) {
        throw "Build metadata file does not exist: $BuildMetadataPath"
    }
    $buildMetadata = Get-Content -LiteralPath $BuildMetadataPath -Raw | ConvertFrom-Json
    if ($buildMetadata.schema_version -ne 1 -or -not $buildMetadata.executables) {
        throw "Build metadata has an unexpected schema: $BuildMetadataPath"
    }
    $metadataExecutable = @($buildMetadata.executables) | Where-Object {
        [System.IO.Path]::GetFullPath([string]$_.path) -eq $LectureTronExe
    } | Select-Object -First 1
    if ($null -eq $metadataExecutable) {
        throw "Build metadata does not describe the qualification executable: $LectureTronExe"
    }
    $actualExecutableHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $LectureTronExe).Hash.ToLowerInvariant()
    if ($actualExecutableHash -ne [string]$metadataExecutable.sha256) {
        throw "Qualification executable hash does not match build metadata."
    }
}

if (-not $SkipVulkan -or (-not $SkipEvaluation -and $EvaluationApi -eq 'vulkan')) {
    $vulkanSdk = ((& (Join-Path $PSScriptRoot 'resolve_vulkan_sdk.ps1')) -join '').Trim()
    $env:VULKAN_SDK = $vulkanSdk
    $env:Path = "$(Join-Path $vulkanSdk 'Bin');$env:Path"
}

function Get-FullPath {
    param([Parameter(Mandatory)] [string]$Path)
    return [System.IO.Path]::GetFullPath($Path)
}

function Get-GitRevision {
    try {
        $revision = (& git -C (Get-FullPath (Join-Path $PSScriptRoot '..')) rev-parse HEAD 2>$null)
        if ($LASTEXITCODE -eq 0) {
            return ($revision -join '').Trim()
        }
    } catch {
        # The report should still be useful when run from a source archive.
    }
    return $null
}

function Invoke-JsonCommand {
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
        throw "LectureTron $Operation failed (exit $exitCode); inspect $LogPath."
    }
    $json = Get-Content -LiteralPath $OutputPath -Raw
    if ([string]::IsNullOrWhiteSpace($json)) {
        throw "LectureTron $Operation produced no JSON output."
    }
    return $json | ConvertFrom-Json
}

function Invoke-QualificationScript {
    param(
        [Parameter(Mandatory)] [string]$Name,
        [Parameter(Mandatory)] [string]$ScriptPath,
        [Parameter(Mandatory)] [string[]]$Arguments,
        [Parameter(Mandatory)] [string]$OutputPath,
        [Parameter(Mandatory)] [string]$LogPath
    )
    $started = Get-Date
    $ErrorActionPreference = 'Continue'
    try {
        $stdout = @(& powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File $ScriptPath @Arguments 2> $LogPath)
        $exitCode = $LASTEXITCODE
        $stdout | Set-Content -LiteralPath $OutputPath -Encoding UTF8
        if ($exitCode -ne 0) {
            throw "qualification script exited with $exitCode"
        }
        $json = ($stdout | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }) -join [Environment]::NewLine
        if ([string]::IsNullOrWhiteSpace($json)) {
            throw 'qualification script produced no JSON report'
        }
        $payload = $json | ConvertFrom-Json
        return [pscustomobject]@{
            name = $Name
            status = 'passed'
            started_at = $started.ToUniversalTime().ToString('o')
            finished_at = (Get-Date).ToUniversalTime().ToString('o')
            output_path = $OutputPath
            log_path = $LogPath
            data = $payload
        }
    } catch {
        return [pscustomobject]@{
            name = $Name
            status = 'failed'
            started_at = $started.ToUniversalTime().ToString('o')
            finished_at = (Get-Date).ToUniversalTime().ToString('o')
            output_path = $OutputPath
            log_path = $LogPath
            error = $_.Exception.Message
        }
    }
}

function Invoke-ContractTest {
    param(
        [Parameter(Mandatory)] [string]$Name,
        [Parameter(Mandatory)] [string[]]$Arguments,
        [Parameter(Mandatory)] [string]$LogPath
    )
    $started = Get-Date
    $ErrorActionPreference = 'Continue'
    try {
        $stdoutPath = $LogPath + '.stdout'
        & cargo @Arguments 1> $stdoutPath 2> $LogPath
        $exitCode = $LASTEXITCODE
        if ($exitCode -ne 0) {
            throw "cargo exited with $exitCode"
        }
        return [pscustomobject]@{
            name = $Name
            status = 'passed'
            started_at = $started.ToUniversalTime().ToString('o')
            finished_at = (Get-Date).ToUniversalTime().ToString('o')
            log_path = $LogPath
        }
    } catch {
        return [pscustomobject]@{
            name = $Name
            status = 'failed'
            started_at = $started.ToUniversalTime().ToString('o')
            finished_at = (Get-Date).ToUniversalTime().ToString('o')
            log_path = $LogPath
            error = $_.Exception.Message
        }
    }
}

function Get-AudioDurationSeconds {
    param([Parameter(Mandatory)] [string]$Path)
    $ffprobe = (Get-Command ffprobe -ErrorAction Stop).Source
    $durationText = & $ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 $Path
    if ($LASTEXITCODE -ne 0) {
        throw "ffprobe failed for $Path"
    }
    return [double]::Parse(($durationText -join '').Trim(), [Globalization.CultureInfo]::InvariantCulture)
}

function Invoke-PlanningChecks {
    param(
        [Parameter(Mandatory)] [string]$PlanDirectory,
        [Parameter(Mandatory)] [string]$LogDirectory
    )
    $started = Get-Date
    try {
        $shortFile = Get-ChildItem -LiteralPath (Join-Path $CorpusRoot 'audio') -Filter '*.wav' -File |
            Sort-Object Length | Select-Object -First 1
        $continuousPath = Join-Path $PSScriptRoot '..\tmp\longform-smoke\continuous\two-hour-continuous.opus'
        if (Test-Path -LiteralPath $continuousPath -PathType Leaf) {
            $continuousPath = Get-FullPath $continuousPath
            $longFile = [pscustomobject]@{
                File = Get-Item -LiteralPath $continuousPath
                Duration = (Get-AudioDurationSeconds $continuousPath)
            }
        } else {
            $longFile = Get-ChildItem -LiteralPath $TestDataDirectory -Filter '*.opus' -File -Recurse |
                ForEach-Object {
                    [pscustomobject]@{ File = $_; Duration = (Get-AudioDurationSeconds $_.FullName) }
                } | Sort-Object Duration -Descending | Select-Object -First 1
        }
        if ($null -eq $shortFile -or $null -eq $longFile) {
            throw 'could not find both short corpus audio and long local audio fixtures'
        }

        New-Item -ItemType Directory -Force -Path $PlanDirectory | Out-Null
        $created = Invoke-JsonCommand -Arguments @(
            '--json', 'project', 'new', '--projects-dir', $PlanDirectory, 'qualification-planner'
        ) -OutputPath (Join-Path $LogDirectory 'planning-created.json') `
            -LogPath (Join-Path $LogDirectory 'planning-created.log') -Operation 'planning project creation'
        $projectPath = $created.result.data.path

        $sourceRows = @()
        foreach ($fixture in @(
            [pscustomobject]@{ Label = 'short'; Path = $shortFile.FullName },
            [pscustomobject]@{ Label = 'long'; Path = $longFile.File.FullName }
        )) {
            $source = Invoke-JsonCommand -Arguments @(
                '--json', 'project', 'add-audio', '--reference', $projectPath, $fixture.Path
            ) -OutputPath (Join-Path $LogDirectory "planning-$($fixture.Label)-source.json") `
                -LogPath (Join-Path $LogDirectory "planning-$($fixture.Label)-source.log") `
                -Operation "$($fixture.Label) planning source import"
            $sourceId = $source.result.data.id
            $plan = Invoke-JsonCommand -Arguments @(
                '--json', 'project', 'plan', $projectPath, '--source-id', $sourceId
            ) -OutputPath (Join-Path $LogDirectory "planning-$($fixture.Label).json") `
                -LogPath (Join-Path $LogDirectory "planning-$($fixture.Label).log") `
                -Operation "$($fixture.Label) source planning"
            $data = $plan.result.data
            $chunks = @($data.chunks)
            $maxSeconds = [double]$data.effective_config.chunking.max_seconds
            $durations = @($chunks | ForEach-Object { [double]$_.audio_end_seconds - [double]$_.audio_start_seconds })
            $ordered = $true
            $previousEnd = -1.0
            foreach ($chunk in $chunks) {
                if ([double]$chunk.core_start_seconds -lt $previousEnd - 0.001) {
                    $ordered = $false
                }
                $previousEnd = [double]$chunk.core_end_seconds
            }
            $withinWindow = @($durations | Where-Object { $_ -gt ($maxSeconds + 0.05) }).Count -eq 0
            if ($chunks.Count -lt 1 -or -not $ordered -or -not $withinWindow) {
                throw "$($fixture.Label) plan violated ordered, non-empty, model-window-bounded chunk invariants"
            }
            if ($fixture.Label -eq 'short' -and [double]$data.duration_seconds -le $maxSeconds -and $chunks.Count -ne 1) {
                throw "short source produced $($chunks.Count) chunks despite fitting the model window"
            }
            if ($fixture.Label -eq 'long' -and [double]$data.duration_seconds -gt $maxSeconds -and $chunks.Count -le 1) {
                throw 'long source did not split beyond the model window'
            }
            $sourceRows += [pscustomobject]@{
                label = $fixture.Label
                duration_seconds = [math]::Round([double]$data.duration_seconds, 3)
                chunks = $chunks.Count
                max_chunk_seconds = [math]::Round(($durations | Measure-Object -Maximum).Maximum, 3)
                configured_max_seconds = $maxSeconds
                ordered_non_overlapping_cores = $ordered
                model_window_bounded = $withinWindow
            }
        }
        return [pscustomobject]@{
            name = 'dynamic chunk planning'
            status = 'passed'
            started_at = $started.ToUniversalTime().ToString('o')
            finished_at = (Get-Date).ToUniversalTime().ToString('o')
            data = [pscustomobject]@{
                short_source = $sourceRows[0]
                long_source = $sourceRows[1]
                additive_behavior = @('model-window-aware chunking', 'silence-aware boundaries', 'bounded planning')
            }
        }
    } catch {
        return [pscustomobject]@{
            name = 'dynamic chunk planning'
            status = 'failed'
            started_at = $started.ToUniversalTime().ToString('o')
            finished_at = (Get-Date).ToUniversalTime().ToString('o')
            error = $_.Exception.Message
        }
    }
}

$LectureTronExe = Get-FullPath $LectureTronExe
$TestDataDirectory = Get-FullPath $TestDataDirectory
$CorpusRoot = Get-FullPath $CorpusRoot
$OutputDirectory = Get-FullPath $OutputDirectory
if (-not (Test-Path -LiteralPath $LectureTronExe -PathType Leaf)) {
    throw "LectureTron CLI executable not found: $LectureTronExe"
}
if (-not (Test-Path -LiteralPath $TestDataDirectory -PathType Container)) {
    throw "Test data directory not found: $TestDataDirectory"
}
if (-not (Test-Path -LiteralPath $CorpusRoot -PathType Container)) {
    throw "Corpus directory not found: $CorpusRoot"
}

$runDirectory = Join-Path $OutputDirectory (Get-Date -Format 'yyyyMMdd-HHmmss')
$logDirectory = Join-Path $runDirectory 'logs'
$scriptOutputDirectory = Join-Path $runDirectory 'steps'
$planDirectory = Join-Path $runDirectory 'planning-projects'
New-Item -ItemType Directory -Force -Path $logDirectory, $scriptOutputDirectory | Out-Null
$steps = [System.Collections.Generic.List[object]]::new()

if (-not $SkipContractTests) {
    $steps.Add((Invoke-ContractTest -Name 'audio crate tests' -Arguments @('test', '-p', 'lecturetron-audio', '--lib') -LogPath (Join-Path $logDirectory 'cargo-audio.log')))
    $steps.Add((Invoke-ContractTest -Name 'cancellation and resume regression' -Arguments @('test', '-p', 'lecturetron-ops', 'tests::cancellation_commits_the_active_chunk_and_resume_reuses_it', '--', '--exact') -LogPath (Join-Path $logDirectory 'cargo-cancel-resume.log')))
}

$steps.Add((Invoke-PlanningChecks -PlanDirectory $planDirectory -LogDirectory $logDirectory))

if (-not $SkipCpu) {
    $steps.Add((Invoke-QualificationScript -Name 'transcribe.cpp CPU smoke' -ScriptPath (Join-Path $PSScriptRoot 'smoke_cpu_persian.ps1') -Arguments @(
        '-LectureTronExe', $LectureTronExe, '-TestDataDirectory', $TestDataDirectory,
        '-OutputDirectory', (Join-Path $scriptOutputDirectory 'cpu')
    ) -OutputPath (Join-Path $scriptOutputDirectory 'cpu.json') -LogPath (Join-Path $logDirectory 'cpu.log')))
}

if (-not $SkipVulkan) {
    $steps.Add((Invoke-QualificationScript -Name 'Wavo and transcribe.cpp Vulkan smoke' -ScriptPath (Join-Path $PSScriptRoot 'smoke_vulkan_persian.ps1') -Arguments @(
        '-LectureTronExe', $LectureTronExe, '-TestDataDirectory', $TestDataDirectory,
        '-OutputDirectory', (Join-Path $scriptOutputDirectory 'vulkan')
    ) -OutputPath (Join-Path $scriptOutputDirectory 'vulkan.json') -LogPath (Join-Path $logDirectory 'vulkan.log')))
}

if (-not $SkipCuda) {
    $steps.Add((Invoke-QualificationScript -Name 'transcribe.cpp CUDA smoke' -ScriptPath (Join-Path $PSScriptRoot 'smoke_cuda_persian.ps1') -Arguments @(
        '-LectureTronExe', $LectureTronExe, '-TestDataDirectory', $TestDataDirectory,
        '-OutputDirectory', (Join-Path $scriptOutputDirectory 'cuda'), '-CudaDevice', $CudaDevice
    ) -OutputPath (Join-Path $scriptOutputDirectory 'cuda.json') -LogPath (Join-Path $logDirectory 'cuda.log')))
}

if ($IncludeNativeRestart) {
    $steps.Add((Invoke-QualificationScript -Name "native restart $NativeRestartComputeApi smoke" -ScriptPath (Join-Path $PSScriptRoot 'smoke_native_restart.ps1') -Arguments @(
        '-LectureTronExe', $LectureTronExe, '-TestDataDirectory', $TestDataDirectory,
        '-OutputDirectory', (Join-Path $scriptOutputDirectory "native-restart-$NativeRestartComputeApi"),
        '-ComputeApi', $NativeRestartComputeApi
    ) -OutputPath (Join-Path $scriptOutputDirectory "native-restart-$NativeRestartComputeApi.json") -LogPath (Join-Path $logDirectory "native-restart-$NativeRestartComputeApi.log")))
}

if (-not $SkipEvaluation) {
    foreach ($size in $ModelSizes) {
        $steps.Add((Invoke-QualificationScript -Name "Qwen $size $EvaluationApi evaluation" -ScriptPath (Join-Path $PSScriptRoot 'eval_qwen_fleurs.ps1') -Arguments @(
            '-LectureTronExe', $LectureTronExe, '-ModelSize', $size,
            '-ComputeApi', $EvaluationApi, '-CudaDevice', $CudaDevice
        ) -OutputPath (Join-Path $scriptOutputDirectory "eval-$size.json") -LogPath (Join-Path $logDirectory "eval-$size.log")))
    }
}

$failedSteps = @($steps | Where-Object { $_.status -ne 'passed' })
$report = [pscustomobject]@{
    schema_version = 1
    harness_version = $scriptVersion
    generated_at = (Get-Date).ToUniversalTime().ToString('o')
    git_revision = Get-GitRevision
    executable = [pscustomobject]@{
        path = $LectureTronExe
        sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $LectureTronExe).Hash.ToLowerInvariant()
        features = if ($null -ne $buildMetadata) { @($buildMetadata.features) } else { $null }
        vulkan_sdk = if ($null -ne $buildMetadata) { $buildMetadata.vulkan_sdk } else { $env:VULKAN_SDK }
        cuda_toolkit = if ($null -ne $buildMetadata) { $buildMetadata.cuda_toolkit } else { $env:CUDA_PATH }
        build_log = if ($null -ne $buildMetadata) { $buildMetadata.build_log } else { $null }
        staged_transcribe_runtime = if ($null -ne $buildMetadata) {
            @($buildMetadata.staged_transcribe_runtime)
        } else { @() }
    }
    scope = [pscustomobject]@{
        cpu = -not $SkipCpu
        vulkan = -not $SkipVulkan
        cuda = -not $SkipCuda
        native_restart = [bool]$IncludeNativeRestart
        native_restart_compute_api = if ($IncludeNativeRestart) { $NativeRestartComputeApi } else { $null }
        evaluation_api = $EvaluationApi
        evaluation = -not $SkipEvaluation
        contract_tests = -not $SkipContractTests
        model_sizes = @($ModelSizes)
    }
    output_directory = $runDirectory
    status = if ($failedSteps.Count -eq 0) { 'passed' } else { 'failed' }
    failed_steps = @($failedSteps | ForEach-Object { $_.name })
    steps = @($steps)
    additive_guarantees = @(
        'model-window-aware chunking is checked against effective max_seconds',
        'short sources fitting the model window remain one chunk',
        'long sources split into ordered bounded chunks',
        'cancellation and resume behavior remains covered by a focused regression',
        'native process-loss restart is opt-in and records the same run identity'
    )
}
$reportPath = Join-Path $runDirectory 'qualification-report.json'
$report | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $reportPath -Encoding UTF8

$report | ConvertTo-Json -Depth 12 -Compress
if ($failedSteps.Count -gt 0) {
    exit 2
}
