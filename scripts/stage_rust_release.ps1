[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string]$OutputDirectory,

    [string]$LectureTronExe,

    [string]$GuiExe,

    [switch]$IncludeGui,

    [ValidateSet('cpu', 'vulkan', 'cuda')]
    [string]$ComputeApi = 'cpu',

    [string]$BuildMetadataPath,

    [string[]]$NativeDll = @()
)

$ErrorActionPreference = 'Stop'
$root = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$output = [System.IO.Path]::GetFullPath($OutputDirectory)
if ([string]::IsNullOrWhiteSpace($LectureTronExe)) {
    $LectureTronExe = Join-Path $root 'target\release\lecturetron.exe'
}
if ([string]::IsNullOrWhiteSpace($GuiExe)) {
    $GuiExe = Join-Path $root 'target\release\lecturetron-gui.exe'
}

function Copy-BundleFile([string]$Source, [string]$RelativePath) {
    $sourcePath = [System.IO.Path]::GetFullPath($Source)
    if (-not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) {
        throw "Release input does not exist: $sourcePath"
    }
    $destination = Join-Path $output ($RelativePath -replace '/', '\')
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destination) | Out-Null
    Copy-Item -LiteralPath $sourcePath -Destination $destination -Force
    [ordered]@{
        path = $RelativePath.Replace('\', '/')
        bytes = (Get-Item -LiteralPath $destination).Length
        sha256 = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
    }
}

New-Item -ItemType Directory -Force -Path $output | Out-Null
$files = [System.Collections.Generic.List[object]]::new()
$files.Add((Copy-BundleFile $LectureTronExe 'lecturetron.exe'))
if ($IncludeGui) {
    $files.Add((Copy-BundleFile $GuiExe 'lecturetron-gui.exe'))
}
foreach ($relative in @('LICENSE', 'NOTICE', 'README.txt', 'docs/release-artifact-checklist.txt')) {
    $files.Add((Copy-BundleFile (Join-Path $root $relative) $relative))
}

$nativeDllNames = @(
    $NativeDll |
        ForEach-Object { $_ -split ',' } |
        ForEach-Object { $_.Trim() } |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
)
$metadata = $null
if (-not [string]::IsNullOrWhiteSpace($BuildMetadataPath)) {
    $metadataPath = [System.IO.Path]::GetFullPath($BuildMetadataPath)
    if (-not (Test-Path -LiteralPath $metadataPath -PathType Leaf)) {
        throw "Build metadata does not exist: $metadataPath"
    }
    $metadata = Get-Content -LiteralPath $metadataPath -Raw | ConvertFrom-Json
    if ($metadata.schema_version -ne 1) {
        throw 'Build metadata has an unsupported schema.'
    }
    if ($nativeDllNames.Count -eq 0 -and $metadata.staged_transcribe_runtime) {
        $nativeDllNames = @($metadata.staged_transcribe_runtime | ForEach-Object {
                Split-Path -Leaf ([string]$_.path)
            })
    }
}

foreach ($dll in $nativeDllNames | Select-Object -Unique) {
    $candidate = Join-Path $root (Join-Path 'target\release' $dll)
    $files.Add((Copy-BundleFile $candidate $dll))
}

$version = (& (Join-Path $output 'lecturetron.exe') '--version' 2>&1 | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($version)) {
    throw 'The staged CLI did not respond to --version.'
}

$attributionTemp = Join-Path $env:TEMP ("lecturetron-stage-attributions-{0}.json" -f ([guid]::NewGuid()))
try {
    & (Join-Path $output 'lecturetron.exe') '--json' 'models' 'licenses' *> $attributionTemp
    if ($LASTEXITCODE -ne 0) {
        throw 'The staged CLI could not emit model attributions.'
    }
    $attributions = Get-Content -LiteralPath $attributionTemp -Raw | ConvertFrom-Json
    if ($attributions.schema_version -ne 1 -or $attributions.result.kind -ne 'model_attributions') {
        throw 'The staged model attribution response has an unexpected schema.'
    }
    $files.Add((Copy-BundleFile $attributionTemp 'model-attributions.json'))
}
finally {
    Remove-Item -LiteralPath $attributionTemp -Force -ErrorAction SilentlyContinue
}

$manifest = [ordered]@{
    schema_version = 1
    generated_at = (Get-Date).ToUniversalTime().ToString('o')
    version = $version
    compute_api = $ComputeApi
    features = if ($null -ne $metadata) { @($metadata.features) } else { @() }
    native_runtime = if ($nativeDllNames.Count -gt 0) {
        [ordered]@{
            kind = 'transcribe.cpp'
            compute_api = $ComputeApi
            files = @($nativeDllNames | Select-Object -Unique)
        }
    } else {
        $null
    }
    files = @($files)
}
$manifestPath = Join-Path $output 'release-manifest.json'
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifestPath -Encoding UTF8

[pscustomobject]@{
    schema_version = 1
    bundle = $output
    version = $version
    compute_api = $ComputeApi
    files = @($files.path)
    manifest = $manifestPath
} | ConvertTo-Json -Depth 5 -Compress
