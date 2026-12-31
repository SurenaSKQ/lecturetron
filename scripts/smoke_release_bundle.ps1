<##
Run one real inference through a staged LectureTron release bundle.

This smoke is intentionally small and artifact-backed: it creates a temporary
project, imports one supplied audio file, runs the supplied model through the
bundled CLI and native runtime, and verifies the persisted run identity,
resolved API, chunk completion, and output revision. Generated projects and
logs stay under the ignored output directory.
##>
param(
    [Parameter(Mandatory = $true)]
    [string]$BundlePath,

    [Parameter(Mandatory = $true)]
    [string]$AudioPath,

    [Parameter(Mandatory = $true)]
    [string]$ModelArtifact,

    [ValidateSet('cpu', 'vulkan', 'cuda')]
    [string]$ComputeApi = 'cpu',

    [string]$OutputDirectory,

    [switch]$CleanEnvironment,

    [ValidateRange(1, 16)]
    [int]$CudaDevice = 0
)

$ErrorActionPreference = 'Stop'

function Get-FullPath([string]$Path) {
    [System.IO.Path]::GetFullPath($Path)
}

function Invoke-LectureTronJson {
    param(
        [Parameter(Mandatory)] [string[]]$Arguments,
        [Parameter(Mandatory)] [string]$Operation,
        [Parameter(Mandatory)] [string]$Directory
    )
    $stdoutPath = Join-Path $Directory "$Operation.stdout.json"
    $stderrPath = Join-Path $Directory "$Operation.stderr.log"
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $script:LectureTronExe @Arguments 1> $stdoutPath 2> $stderrPath
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($exitCode -ne 0) {
        throw "$Operation failed (exit $exitCode); inspect $stderrPath."
    }
    $raw = Get-Content -LiteralPath $stdoutPath -Raw
    if ([string]::IsNullOrWhiteSpace($raw)) {
        throw "$Operation produced no JSON output; inspect $stderrPath."
    }
    try {
        return $raw | ConvertFrom-Json
    } catch {
        throw "$Operation produced invalid JSON; inspect $stdoutPath and $stderrPath."
    }
}

function Get-DeviceArguments {
    switch ($ComputeApi) {
        'cpu' { return @('--cpu') }
        'vulkan' { return @('--vulkan') }
        'cuda' { return @('--cuda-device', [string]$CudaDevice) }
    }
}

$bundle = Get-FullPath $BundlePath
$audio = Get-FullPath $AudioPath
$model = Get-FullPath $ModelArtifact
$defaultOutputDirectory = Join-Path $PSScriptRoot '..\tmp\release-runtime-smoke'
$OutputDirectory = if ([string]::IsNullOrWhiteSpace($OutputDirectory)) { $defaultOutputDirectory } else { $OutputDirectory }
$outputRoot = Get-FullPath $OutputDirectory
if (-not (Test-Path -LiteralPath $bundle -PathType Container)) {
    throw "Release bundle directory does not exist: $bundle"
}
if (-not (Test-Path -LiteralPath $audio -PathType Leaf)) {
    throw "Audio fixture does not exist: $audio"
}
if (-not (Test-Path -LiteralPath $model -PathType Leaf)) {
    throw "Model artifact does not exist: $model"
}

$script:LectureTronExe = Join-Path $bundle 'lecturetron.exe'
if (-not (Test-Path -LiteralPath $script:LectureTronExe -PathType Leaf)) {
    throw "Release bundle is missing lecturetron.exe: $bundle"
}

if ($CleanEnvironment) {
    # A staged executable must load its adjacent runtime DLLs without relying
    # on a developer SDK or a cached build-tree path. Keep ordinary system
    # search paths while removing Vulkan/CUDA toolkit entries.
    $systemPath = @(
        [Environment]::GetEnvironmentVariable('Path', 'Machine'),
        [Environment]::GetEnvironmentVariable('Path', 'User')
    ) -join ';'
    $env:Path = (($systemPath -split ';') | Where-Object {
            -not [string]::IsNullOrWhiteSpace($_) -and
            $_ -notmatch '(?i)(VulkanSDK|NVIDIA GPU Computing Toolkit|CUDA)'
        }) -join ';'
    $env:VULKAN_SDK = $null
    $env:CUDA_PATH = $null
}

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$runDirectory = Join-Path $outputRoot $stamp
$projectsDirectory = Join-Path $runDirectory 'projects'
New-Item -ItemType Directory -Force -Path $runDirectory, $projectsDirectory | Out-Null

$created = Invoke-LectureTronJson -Arguments @(
    '--json', 'project', 'new', '--projects-dir', $projectsDirectory, "release-smoke-$ComputeApi"
) -Operation 'created' -Directory $runDirectory
$projectPath = [string]$created.result.data.path
if ([string]::IsNullOrWhiteSpace($projectPath)) {
    throw 'The release smoke did not receive a project path.'
}

$source = Invoke-LectureTronJson -Arguments @(
    '--json', 'project', 'add-audio', '--reference', $projectPath, $audio
) -Operation 'source' -Directory $runDirectory
$sourceId = [string]$source.result.data.id
if ([string]::IsNullOrWhiteSpace($sourceId)) {
    throw 'The release smoke did not receive a source identifier.'
}

$transcribeArguments = @(
    '--json', 'project', 'transcribe', '--backend', 'transcribe-cpp', '--source-id', $sourceId
) + (Get-DeviceArguments) + @($projectPath, $model)
$summary = Invoke-LectureTronJson -Arguments $transcribeArguments -Operation 'transcribe' -Directory $runDirectory
$run = $summary.result.data.run
if ($summary.result.kind -ne 'run' -or $run.state -ne 'complete') {
    throw "The release smoke did not complete: state=$($run.state)."
}
$device = $run.actual_device_json | ConvertFrom-Json
if ($device.api -ne $ComputeApi) {
    throw "The release smoke resolved API '$($device.api)' instead of '$ComputeApi'."
}
if ([int64]$run.chunks_total -lt 1 -or $run.chunks_done -ne $run.chunks_total -or $run.chunks_failed -ne 0) {
    throw 'The release smoke did not complete every planned chunk.'
}
if ([string]::IsNullOrWhiteSpace([string]$run.output_revision_id)) {
    throw 'The release smoke did not publish an output revision.'
}

[pscustomobject]@{
    schema_version = 1
    bundle = $bundle
    executable_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $script:LectureTronExe).Hash.ToLowerInvariant()
    audio = $audio
    model = $model
    model_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $model).Hash.ToLowerInvariant()
    compute_api = $ComputeApi
    clean_environment = [bool]$CleanEnvironment
    vulkan_sdk_present = -not [string]::IsNullOrWhiteSpace($env:VULKAN_SDK)
    cuda_path_present = -not [string]::IsNullOrWhiteSpace($env:CUDA_PATH)
    toolkit_path_present = @($env:Path -split ';' | Where-Object {
            $_ -match '(?i)(VulkanSDK|NVIDIA GPU Computing Toolkit|CUDA)'
        }).Count -gt 0
    adapter = $device.adapter_id
    run_id = $run.id
    state = $run.state
    chunks_done = $run.chunks_done
    chunks_total = $run.chunks_total
    chunks_failed = $run.chunks_failed
    output_revision_id = $run.output_revision_id
    output_directory = $runDirectory
} | ConvertTo-Json -Depth 4 -Compress
