[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string]$BundlePath,

    [switch]$RequireGui,

    [string[]]$NativeDll = @()
)

$ErrorActionPreference = 'Stop'
$bundle = [System.IO.Path]::GetFullPath($BundlePath)

if (-not (Test-Path -LiteralPath $bundle -PathType Container)) {
    throw "Release bundle directory does not exist: $bundle"
}

function Require-File([string]$RelativePath) {
    $path = Join-Path $bundle $RelativePath
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Release bundle is missing: $RelativePath"
    }
}

$nativeDllNames = @(
    $NativeDll |
        ForEach-Object { $_ -split ',' } |
        ForEach-Object { $_.Trim() } |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
)

Require-File 'lecturetron.exe'
Require-File 'LICENSE'
Require-File 'NOTICE'
Require-File 'README.txt'
Require-File 'docs/release-artifact-checklist.txt'

if ($RequireGui) {
    Require-File 'lecturetron-gui.exe'
}

foreach ($dll in $nativeDllNames) {
    Require-File $dll
}

$cli = Join-Path $bundle 'lecturetron.exe'
$version = (& $cli '--version' 2>&1 | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($version)) {
    throw "The release CLI did not respond to --version."
}

$modelsJsonPath = Join-Path $env:TEMP ("lecturetron-models-{0}.json" -f ([guid]::NewGuid()))
try {
    & $cli '--json' 'models' *> $modelsJsonPath
    if ($LASTEXITCODE -ne 0) {
        throw "The release CLI could not enumerate its model catalog offline."
    }
    $catalog = Get-Content -LiteralPath $modelsJsonPath -Raw | ConvertFrom-Json
    if ($catalog.schema_version -ne 1 -or $catalog.result.kind -ne 'models') {
        throw "The release model catalog response has an unexpected schema."
    }
    if (-not $catalog.result.data.variants -or $catalog.result.data.variants.Count -eq 0) {
        throw "The release model catalog is empty."
    }
}
finally {
    Remove-Item -LiteralPath $modelsJsonPath -Force -ErrorAction SilentlyContinue
}

$installHelp = (& $cli 'models' 'install' '--help' 2>&1 | Out-String)
if ($LASTEXITCODE -ne 0 -or $installHelp -notmatch 'ARTIFACT') {
    throw "The release CLI does not expose offline model installation."
}

$attributionsJsonPath = Join-Path $env:TEMP ("lecturetron-model-attributions-{0}.json" -f ([guid]::NewGuid()))
try {
    & $cli '--json' 'models' 'licenses' *> $attributionsJsonPath
    if ($LASTEXITCODE -ne 0) {
        throw "The release CLI could not emit model attribution records offline."
    }
    $attributions = Get-Content -LiteralPath $attributionsJsonPath -Raw | ConvertFrom-Json
    if ($attributions.schema_version -ne 1 -or $attributions.result.kind -ne 'model_attributions') {
        throw "The release model attribution response has an unexpected schema."
    }
    if (-not $attributions.result.data -or $attributions.result.data.Count -eq 0) {
        throw "The release model attribution inventory is empty."
    }
}
finally {
    Remove-Item -LiteralPath $attributionsJsonPath -Force -ErrorAction SilentlyContinue
}

[pscustomobject]@{
    bundle = $bundle
    version = $version
    gui_required = [bool]$RequireGui
    native_dlls_checked = @($nativeDllNames)
    model_catalog = 'passed'
    offline_install_help = 'passed'
    model_attributions = 'passed'
} | ConvertTo-Json -Compress
