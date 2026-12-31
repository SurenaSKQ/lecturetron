<##
Copy a staged LectureTron bundle to a fresh install directory and run the
artifact-backed smoke from that relocated directory. This approximates a
clean-machine install without requiring an installer or touching the source
staging tree.
##>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string]$BundlePath,
    [Parameter(Mandatory = $true)] [string]$AudioPath,
    [Parameter(Mandatory = $true)] [string]$ModelArtifact,
    [ValidateSet('cpu', 'vulkan', 'cuda')] [string]$ComputeApi = 'cpu',
    [string]$OutputDirectory,
    [ValidateRange(0, 16)] [int]$CudaDevice = 0
)

$ErrorActionPreference = 'Stop'

function Get-FullPath([string]$Path) { [System.IO.Path]::GetFullPath($Path) }

function Invoke-Smoke {
    param([Parameter(Mandatory)] [string]$InstallBundle, [Parameter(Mandatory)] [string]$RunDirectory)
    $smokeScript = Join-Path $PSScriptRoot 'smoke_release_bundle.ps1'
    $stdoutPath = Join-Path $RunDirectory 'runtime.stdout.json'
    $stderrPath = Join-Path $RunDirectory 'runtime.stderr.log'
    $arguments = @(
        '-NoLogo', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $smokeScript,
        '-BundlePath', $InstallBundle, '-AudioPath', $audio, '-ModelArtifact', $model,
        '-ComputeApi', $ComputeApi, '-CleanEnvironment',
        '-OutputDirectory', (Join-Path $RunDirectory 'runtime')
    )
    if ($ComputeApi -eq 'cuda') { $arguments += @('-CudaDevice', [string]$CudaDevice) }
    & powershell @arguments 1> $stdoutPath 2> $stderrPath
    if ($LASTEXITCODE -ne 0) { throw "Relocated runtime smoke failed; inspect $stderrPath." }
    try { $report = Get-Content -LiteralPath $stdoutPath -Raw | ConvertFrom-Json }
    catch { throw "Relocated runtime smoke produced invalid JSON; inspect $stdoutPath." }
    if ($report.state -ne 'complete' -or $report.clean_environment -ne $true -or
        $report.vulkan_sdk_present -ne $false -or $report.cuda_path_present -ne $false -or
        $report.toolkit_path_present -ne $false) {
        throw 'Relocated runtime smoke did not satisfy the clean-environment completion gate.'
    }
    $report
}

$bundle = Get-FullPath $BundlePath
$audio = Get-FullPath $AudioPath
$model = Get-FullPath $ModelArtifact
$defaultOutputDirectory = Join-Path $PSScriptRoot '..\tmp\release-install-smoke'
$outputRoot = Get-FullPath $(if ([string]::IsNullOrWhiteSpace($OutputDirectory)) { $defaultOutputDirectory } else { $OutputDirectory })
if (-not (Test-Path -LiteralPath $bundle -PathType Container)) { throw "Release bundle directory does not exist: $bundle" }
if (-not (Test-Path -LiteralPath (Join-Path $bundle 'lecturetron.exe') -PathType Leaf)) { throw "Release bundle is missing lecturetron.exe: $bundle" }
if (-not (Test-Path -LiteralPath $audio -PathType Leaf)) { throw "Audio fixture does not exist: $audio" }
if (-not (Test-Path -LiteralPath $model -PathType Leaf)) { throw "Model artifact does not exist: $model" }

$runDirectory = Join-Path $outputRoot (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
$installBundle = Join-Path $runDirectory 'installed'
New-Item -ItemType Directory -Force -Path $runDirectory | Out-Null
Copy-Item -LiteralPath $bundle -Destination $installBundle -Recurse
$runtimeReport = Invoke-Smoke -InstallBundle $installBundle -RunDirectory $runDirectory

[pscustomobject]@{
    schema_version = 1
    source_bundle = $bundle
    installed_bundle = $installBundle
    copied_file_count = @(Get-ChildItem -LiteralPath $installBundle -File -Recurse).Count
    release_manifest_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $installBundle 'release-manifest.json')).Hash.ToLowerInvariant()
    compute_api = $ComputeApi
    runtime_smoke = $runtimeReport
    output_directory = $runDirectory
} | ConvertTo-Json -Depth 8 -Compress
