<##
Build a feature-enabled LectureTron release executable for native
qualification. The script resolves the installed Windows SDK in the current
process, so a qualification run cannot accidentally use a cached CPU artifact
when Vulkan or CUDA was requested.

The command emits one compact JSON object containing the requested features,
resolved SDK paths, executable paths, and SHA-256 digests. Use -DryRun to
validate discovery and the exact cargo command without compiling.
#>
[CmdletBinding()]
param(
    [ValidateSet('cpu', 'vulkan', 'cuda')]
    [string]$ComputeApi = 'cpu',

    [switch]$Gui,

    [string[]]$Features = @(),

    [string]$BuildLogPath,

    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$root = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$targetDirectory = Join-Path $root 'target\release'

function Resolve-VulkanSdk {
    return ((& (Join-Path $PSScriptRoot 'resolve_vulkan_sdk.ps1')) -join '').Trim()
}

function Test-CudaToolkit([string]$Path) {
    return (
        (Test-Path -LiteralPath (Join-Path $Path 'bin\nvcc.exe') -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $Path 'include\cuda.h') -PathType Leaf)
    )
}

function Resolve-CudaToolkit {
    if (-not [string]::IsNullOrWhiteSpace($env:CUDA_PATH)) {
        $configured = [System.IO.Path]::GetFullPath($env:CUDA_PATH)
        if (Test-CudaToolkit $configured) {
            return $configured
        }
        throw "CUDA_PATH is set but is not a complete CUDA toolkit: $configured"
    }

    $rootPath = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'
    $candidates = @()
    if (Test-Path -LiteralPath $rootPath -PathType Container) {
        $candidates = @(Get-ChildItem -LiteralPath $rootPath -Directory | Where-Object {
            Test-CudaToolkit $_.FullName
        })
    }
    if ($candidates.Count -eq 0) {
        throw 'CUDA toolkit was not found. Set CUDA_PATH to an installed toolkit root.'
    }
    $selected = $candidates | Sort-Object -Property Name -Descending | Select-Object -First 1
    return $selected.FullName
}

function Stage-TranscribeRuntime {
    param([Parameter(Mandatory)] [string[]]$RequestedFeatures)

    $requiresVulkan = @($RequestedFeatures | Where-Object { $_ -eq 'transcribe-vulkan' }).Count -gt 0
    $requiresCuda = @($RequestedFeatures | Where-Object { $_ -eq 'transcribe-cuda' }).Count -gt 0
    $buildDirectories = @(Get-ChildItem -LiteralPath (Join-Path $root 'target\release\build\transcribe-cpp-sys') -Directory -ErrorAction SilentlyContinue)
    $candidates = foreach ($directory in $buildDirectories) {
        $out = Join-Path $directory.FullName 'out'
        $cache = Join-Path $out 'build\CMakeCache.txt'
        $bin = Join-Path $out 'bin'
        if (-not (Test-Path -LiteralPath $cache -PathType Leaf) -or
            -not (Test-Path -LiteralPath (Join-Path $bin 'transcribe.dll') -PathType Leaf)) {
            continue
        }
        $cacheText = Get-Content -LiteralPath $cache -Raw
        $vulkanEnabled = $cacheText -match '(?m)^TRANSCRIBE_VULKAN:BOOL=ON\s*$'
        $cudaEnabled = $cacheText -match '(?m)^TRANSCRIBE_CUDA:BOOL=ON\s*$'
        if (($requiresVulkan -ne $vulkanEnabled) -or ($requiresCuda -ne $cudaEnabled)) {
            continue
        }
        [pscustomobject]@{ Bin = $bin; LastWriteTime = $directory.LastWriteTime }
    }
    $selected = $candidates | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($null -eq $selected) {
        throw "No transcribe.cpp runtime matching features [$($RequestedFeatures -join ',')] was produced."
    }

    New-Item -ItemType Directory -Force -Path $targetDirectory | Out-Null
    $staged = @()
    foreach ($runtime in Get-ChildItem -LiteralPath $selected.Bin -Filter '*.dll' -File) {
        $target = Join-Path $targetDirectory $runtime.Name
        Copy-Item -LiteralPath $runtime.FullName -Destination $target -Force
        $staged += [ordered]@{
            path = $target
            sha256 = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    }
    return $staged
}

if ($Features.Count -eq 0) {
    switch ($ComputeApi) {
        # The qualification harness exercises transcribe.cpp. Keep the
        # whisper.cpp adapter opt-in so an unrelated native build cannot make
        # this release artifact ambiguous or fail on its own shader toolchain.
        'cpu' { $Features = @('transcribe-cpp') }
        'vulkan' { $Features = @('transcribe-vulkan') }
        'cuda' { $Features = @('transcribe-cuda') }
    }
}

$resolvedVulkanSdk = $null
$resolvedCudaToolkit = $null
if ($Features | Where-Object { $_ -like '*vulkan*' }) {
    $resolvedVulkanSdk = Resolve-VulkanSdk
    $env:VULKAN_SDK = $resolvedVulkanSdk
    $env:Path = "$(Join-Path $resolvedVulkanSdk 'Bin');$env:Path"
}
if ($Features | Where-Object { $_ -like '*cuda*' }) {
    $resolvedCudaToolkit = Resolve-CudaToolkit
    $env:CUDA_PATH = $resolvedCudaToolkit
    $env:Path = "$(Join-Path $resolvedCudaToolkit 'bin');$env:Path"
}

$cargoArguments = @('build', '--release', '-p', 'lecturetron-cli')
if ($Gui) {
    $cargoArguments += @('-p', 'lecturetron-gui')
}
if ($Features.Count -gt 0) {
    $cargoArguments += @('--features', ($Features -join ','))
}

$metadata = [ordered]@{
    schema_version = 1
    root = $root
    compute_api = $ComputeApi
    features = @($Features)
    vulkan_sdk = $resolvedVulkanSdk
    cuda_toolkit = $resolvedCudaToolkit
    cargo_command = 'cargo ' + ($cargoArguments -join ' ')
    dry_run = [bool]$DryRun
}

if (-not $DryRun) {
    if ([string]::IsNullOrWhiteSpace($BuildLogPath)) {
        $buildLogDirectory = Join-Path $root 'tmp\rust-native-build'
        New-Item -ItemType Directory -Force -Path $buildLogDirectory | Out-Null
        $BuildLogPath = Join-Path $buildLogDirectory ((Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
    }
    else {
        $BuildLogPath = [System.IO.Path]::GetFullPath($BuildLogPath)
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $BuildLogPath) | Out-Null
    }
    Push-Location $root
    try {
        $previousErrorActionPreference = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            & cargo @cargoArguments *> $BuildLogPath
            $cargoExitCode = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $previousErrorActionPreference
        }
        if ($cargoExitCode -ne 0) {
            Get-Content -LiteralPath $BuildLogPath
            throw "cargo build failed with exit code $cargoExitCode; inspect $BuildLogPath"
        }
    }
    finally {
        Pop-Location
    }

    $executables = @()
    foreach ($name in @('lecturetron.exe', 'lecturetron-gui.exe')) {
        $path = Join-Path $targetDirectory $name
        if (Test-Path -LiteralPath $path -PathType Leaf) {
            $executables += [ordered]@{
                path = $path
                sha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
            }
        }
    }
    if ($executables.Count -eq 0) {
        throw "The build completed without a release executable under $targetDirectory"
    }
    $metadata.executables = $executables
    $metadata.build_log = $BuildLogPath
    if ($Features -contains 'transcribe-vulkan' -or $Features -contains 'transcribe-cuda' -or $Features -contains 'transcribe-cpp') {
        $metadata.staged_transcribe_runtime = @(Stage-TranscribeRuntime -RequestedFeatures $Features)
    }
}

$metadata | ConvertTo-Json -Depth 5 -Compress
