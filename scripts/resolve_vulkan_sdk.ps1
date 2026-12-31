<##
Resolve a complete Windows Vulkan SDK and print its root path.

The caller owns the process environment. This helper deliberately prints only
the path so a parent script can set VULKAN_SDK and prepend Bin to PATH before
starting a native executable.
#>
[CmdletBinding()]
param(
    [string]$SdkPath = $env:VULKAN_SDK
)

$ErrorActionPreference = 'Stop'

function Test-VulkanSdk([string]$Path) {
    return (
        (Test-Path -LiteralPath (Join-Path $Path 'Include\vulkan\vulkan.h') -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $Path 'Lib\vulkan-1.lib') -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $Path 'Bin\glslc.exe') -PathType Leaf)
    )
}

if (-not [string]::IsNullOrWhiteSpace($SdkPath)) {
    $configured = [System.IO.Path]::GetFullPath($SdkPath)
    if (Test-VulkanSdk $configured) {
        $configured
        exit 0
    }
    throw "VULKAN_SDK is set but is not a complete Vulkan SDK: $configured"
}

$rootPath = 'C:\VulkanSDK'
$candidates = @()
if (Test-Path -LiteralPath $rootPath -PathType Container) {
    $candidates = @(Get-ChildItem -LiteralPath $rootPath -Directory | Where-Object {
        Test-VulkanSdk $_.FullName
    })
}
if ($candidates.Count -eq 0) {
    throw 'Vulkan SDK was not found. Set VULKAN_SDK to an installed SDK root.'
}
$selected = $candidates | Sort-Object -Property Name -Descending | Select-Object -First 1
$selected.FullName
