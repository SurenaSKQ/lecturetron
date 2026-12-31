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

    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$root = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$targetDirectory = Join-Path $root 'target\release'

function Test-VulkanSdk([string]$Path) {
    return (
        (Test-Path -LiteralPath (Join-Path $Path 'Include\vulkan\vulkan.h') -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $Path 'Lib\vulkan-1.lib') -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $Path 'Bin\glslc.exe') -PathType Leaf)
    )
}

function Resolve-VulkanSdk {
    if (-not [string]::IsNullOrWhiteSpace($env:VULKAN_SDK)) {
        $configured = [System.IO.Path]::GetFullPath($env:VULKAN_SDK)
        if (Test-VulkanSdk $configured) {
            return $configured
        }
        throw "VULKAN_SDK is set but is not a complete Vulkan SDK: $configured"
    }

    $candidates = @()
    $rootPath = 'C:\VulkanSDK'
    if (Test-Path -LiteralPath $rootPath -PathType Container) {
        $candidates = @(Get-ChildItem -LiteralPath $rootPath -Directory | Where-Object {
            Test-VulkanSdk $_.FullName
        })
    }
    if ($candidates.Count -eq 0) {
        throw 'Vulkan SDK was not found. Set VULKAN_SDK to an installed SDK root.'
    }
    $selected = $candidates | Sort-Object -Property Name -Descending | Select-Object -First 1
    return $selected.FullName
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
    Push-Location $root
    try {
        & cargo @cargoArguments
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build failed with exit code $LASTEXITCODE"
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
}

$metadata | ConvertTo-Json -Depth 5 -Compress
