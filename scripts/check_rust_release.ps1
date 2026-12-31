[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string]$BundlePath,

    [switch]$RequireGui,

    [switch]$RequireNativeRuntime,

    [string[]]$NativeDll = @(),

    [string]$OfflineArtifact,

    [string]$OfflineVariant,

    [string]$RuntimeSmokeAudio,

    [string]$RuntimeSmokeModel,

    [switch]$RuntimeSmokeCleanEnvironment,

    [string]$InstallSmokeAudio,

    [string]$InstallSmokeModel,

    [ValidateSet('cpu', 'vulkan', 'cuda')]
    [string]$InstallSmokeComputeApi = 'cpu',

    [ValidateRange(0, 16)]
    [int]$InstallSmokeCudaDevice = 0,

    [ValidateSet('cpu', 'vulkan', 'cuda')]
    [string]$RuntimeSmokeComputeApi = 'cpu',

    [ValidateRange(0, 16)]
    [int]$RuntimeSmokeCudaDevice = 0,

    [string]$PythonImportSmokeAudio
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

function Expand-StringList($Value) {
    @($Value) |
        ForEach-Object { ([string]$_) -split ',' } |
        ForEach-Object { $_.Trim() } |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
}

$nativeDllNames = @(
    $NativeDll |
        ForEach-Object { $_ -split ',' } |
        ForEach-Object { $_.Trim() } |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
)

if ([string]::IsNullOrWhiteSpace($OfflineArtifact) -xor [string]::IsNullOrWhiteSpace($OfflineVariant)) {
    throw 'OfflineArtifact and OfflineVariant must be supplied together.'
}
if ([string]::IsNullOrWhiteSpace($RuntimeSmokeAudio) -xor [string]::IsNullOrWhiteSpace($RuntimeSmokeModel)) {
    throw 'RuntimeSmokeAudio and RuntimeSmokeModel must be supplied together.'
}
if ([string]::IsNullOrWhiteSpace($InstallSmokeAudio) -xor [string]::IsNullOrWhiteSpace($InstallSmokeModel)) {
    throw 'InstallSmokeAudio and InstallSmokeModel must be supplied together.'
}

Require-File 'lecturetron.exe'
Require-File 'LICENSE'
Require-File 'NOTICE'
Require-File 'README.txt'
Require-File 'docs/release-artifact-checklist.txt'
Require-File 'release-manifest.json'
Require-File 'model-attributions.json'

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

$manifest = Get-Content -LiteralPath (Join-Path $bundle 'release-manifest.json') -Raw | ConvertFrom-Json
if ($manifest.schema_version -ne 1 -or [string]::IsNullOrWhiteSpace($manifest.version)) {
    throw 'The release manifest has an unexpected schema.'
}

$manifestFeatures = @(Expand-StringList $manifest.features)
$manifestFilePaths = @($manifest.files | ForEach-Object { [string]$_.path })
$nativeRuntimeFiles = @()
if ($null -ne $manifest.native_runtime) {
    if ([string]::IsNullOrWhiteSpace([string]$manifest.native_runtime.kind) -or
        -not $manifest.native_runtime.files) {
        throw 'The release manifest contains an incomplete native_runtime declaration.'
    }
    $nativeRuntimeFiles = @(Expand-StringList $manifest.native_runtime.files | Select-Object -Unique)
    foreach ($runtimeFile in $nativeRuntimeFiles) {
        Require-File $runtimeFile
        if (-not @($manifestFilePaths | Where-Object { $_ -ieq $runtimeFile }).Count) {
            throw "The native runtime file is not covered by the release manifest: $runtimeFile"
        }
    }
}

$declaresTranscribeRuntime = @($manifestFeatures | Where-Object {
        $_ -match '^transcribe(?:-|$)'
    }).Count -gt 0
if ($declaresTranscribeRuntime -and $nativeRuntimeFiles.Count -eq 0) {
    throw 'The release manifest declares a transcribe feature but no native_runtime files.'
}
if ($RequireNativeRuntime -and $nativeRuntimeFiles.Count -eq 0) {
    throw 'This release check requires native runtime files, but the manifest declares none.'
}

$bundledAttributions = Get-Content -LiteralPath (Join-Path $bundle 'model-attributions.json') -Raw | ConvertFrom-Json
if ($bundledAttributions.schema_version -ne 1 -or $bundledAttributions.result.kind -ne 'model_attributions') {
    throw 'The bundled model attribution inventory has an unexpected schema.'
}
if ($manifest.version -ne $version) {
    throw "The release manifest version '$($manifest.version)' does not match '$version'."
}
$bundleRootWithSeparator = $bundle.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
foreach ($entry in @($manifest.files)) {
    if ([string]::IsNullOrWhiteSpace($entry.path) -or [string]::IsNullOrWhiteSpace($entry.sha256)) {
        throw 'The release manifest contains an incomplete file entry.'
    }
    $manifestPath = [System.IO.Path]::GetFullPath((Join-Path $bundle $entry.path))
    if (-not $manifestPath.StartsWith($bundleRootWithSeparator, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "The release manifest contains a path outside the bundle: $($entry.path)"
    }
    if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        throw "The release manifest references a missing file: $($entry.path)"
    }
    $actualHash = (Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $entry.sha256.ToLowerInvariant()) {
        throw "The release manifest hash does not match: $($entry.path)"
    }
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

$offlineInstall = 'not_requested'
if (-not [string]::IsNullOrWhiteSpace($OfflineArtifact)) {
    $artifact = [System.IO.Path]::GetFullPath($OfflineArtifact)
    if (-not (Test-Path -LiteralPath $artifact -PathType Leaf)) {
        throw "Offline model artifact does not exist: $artifact"
    }
    $modelsDirectory = Join-Path $env:TEMP ("lecturetron-release-models-{0}" -f ([guid]::NewGuid()))
    $firstJsonPath = Join-Path $env:TEMP ("lecturetron-model-install-first-{0}.json" -f ([guid]::NewGuid()))
    $secondJsonPath = Join-Path $env:TEMP ("lecturetron-model-install-second-{0}.json" -f ([guid]::NewGuid()))
    try {
        New-Item -ItemType Directory -Force -Path $modelsDirectory | Out-Null
        & $cli '--json' 'models' 'install' $OfflineVariant $artifact '--models-dir' $modelsDirectory *> $firstJsonPath
        if ($LASTEXITCODE -ne 0) {
            throw "The release CLI could not install the offline artifact for $OfflineVariant."
        }
        $firstInstall = Get-Content -LiteralPath $firstJsonPath -Raw | ConvertFrom-Json
        if ($firstInstall.schema_version -ne 1 -or $firstInstall.result.kind -ne 'model_artifact') {
            throw 'The first offline model installation response has an unexpected schema.'
        }
        if ($firstInstall.result.data.reused_existing -ne $false -or
            [string]::IsNullOrWhiteSpace([string]$firstInstall.result.data.sha256) -or
            -not (Test-Path -LiteralPath ([string]$firstInstall.result.data.path) -PathType Leaf)) {
            throw 'The first offline model installation did not publish a fresh verified artifact.'
        }
        & $cli '--json' 'models' 'install' $OfflineVariant $artifact '--models-dir' $modelsDirectory *> $secondJsonPath
        if ($LASTEXITCODE -ne 0) {
            throw "The release CLI could not reuse the offline artifact for $OfflineVariant."
        }
        $secondInstall = Get-Content -LiteralPath $secondJsonPath -Raw | ConvertFrom-Json
        if ($secondInstall.result.data.reused_existing -ne $true) {
            throw 'The second offline model installation did not report verified reuse.'
        }
        $offlineInstall = 'passed'
    }
    finally {
        Remove-Item -LiteralPath $modelsDirectory, $firstJsonPath, $secondJsonPath -Recurse -Force -ErrorAction SilentlyContinue
    }
}

$runtimeSmoke = 'not_requested'
$runtimeSmokeData = $null
if (-not [string]::IsNullOrWhiteSpace($RuntimeSmokeAudio)) {
    $smokeScript = Join-Path $PSScriptRoot 'smoke_release_bundle.ps1'
    $smokeOutputPath = Join-Path $env:TEMP ("lecturetron-runtime-smoke-{0}.json" -f ([guid]::NewGuid()))
    $smokeErrorPath = Join-Path $env:TEMP ("lecturetron-runtime-smoke-{0}.log" -f ([guid]::NewGuid()))
    try {
        $smokeArguments = @(
            '-NoLogo', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $smokeScript,
            '-BundlePath', $bundle, '-AudioPath', ([System.IO.Path]::GetFullPath($RuntimeSmokeAudio)),
            '-ModelArtifact', ([System.IO.Path]::GetFullPath($RuntimeSmokeModel)),
            '-ComputeApi', $RuntimeSmokeComputeApi
        )
        if ($RuntimeSmokeComputeApi -eq 'cuda') {
            $smokeArguments += @('-CudaDevice', [string]$RuntimeSmokeCudaDevice)
        }
        if ($RuntimeSmokeCleanEnvironment) {
            $smokeArguments += '-CleanEnvironment'
        }
        & powershell @smokeArguments 1> $smokeOutputPath 2> $smokeErrorPath
        if ($LASTEXITCODE -ne 0) {
            throw "The staged runtime smoke failed; inspect $smokeErrorPath."
        }
        $runtimeSmokeData = Get-Content -LiteralPath $smokeOutputPath -Raw | ConvertFrom-Json
        if ($runtimeSmokeData.schema_version -ne 1 -or $runtimeSmokeData.state -ne 'complete') {
            throw 'The staged runtime smoke returned an unexpected report.'
        }
        if ($RuntimeSmokeCleanEnvironment -and (
                $runtimeSmokeData.clean_environment -ne $true -or
                $runtimeSmokeData.vulkan_sdk_present -ne $false -or
                $runtimeSmokeData.cuda_path_present -ne $false -or
                $runtimeSmokeData.toolkit_path_present -ne $false
            )) {
            throw 'The staged runtime smoke did not prove a clean SDK environment.'
        }
        $runtimeSmoke = 'passed'
    }
    finally {
        Remove-Item -LiteralPath $smokeOutputPath, $smokeErrorPath -Force -ErrorAction SilentlyContinue
    }
}

$pythonImportSmoke = 'not_requested'
$pythonImportSmokeData = $null
if (-not [string]::IsNullOrWhiteSpace($PythonImportSmokeAudio)) {
    $smokeScript = Join-Path $PSScriptRoot 'smoke_python_import.ps1'
    $smokeOutputPath = Join-Path $env:TEMP ("lecturetron-python-import-smoke-{0}.json" -f ([guid]::NewGuid()))
    $smokeErrorPath = Join-Path $env:TEMP ("lecturetron-python-import-smoke-{0}.log" -f ([guid]::NewGuid()))
    try {
        & powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File $smokeScript `
            -BundlePath $bundle -AudioPath ([System.IO.Path]::GetFullPath($PythonImportSmokeAudio)) `
            1> $smokeOutputPath 2> $smokeErrorPath
        if ($LASTEXITCODE -ne 0) {
            throw "The packaged Python import smoke failed; inspect $smokeErrorPath."
        }
        $pythonImportSmokeData = Get-Content -LiteralPath $smokeOutputPath -Raw | ConvertFrom-Json
        if ($pythonImportSmokeData.schema_version -ne 1 -or
            $pythonImportSmokeData.imported_sources -ne 1 -or
            $pythonImportSmokeData.imported_engine_segments -ne 1) {
            throw 'The packaged Python import smoke returned an unexpected report.'
        }
        $pythonImportSmoke = 'passed'
    }
    finally {
        Remove-Item -LiteralPath $smokeOutputPath, $smokeErrorPath -Force -ErrorAction SilentlyContinue
    }
}

$installSmoke = 'not_requested'
$installSmokeData = $null
if (-not [string]::IsNullOrWhiteSpace($InstallSmokeAudio)) {
    $smokeScript = Join-Path $PSScriptRoot 'smoke_release_install.ps1'
    $smokeOutputPath = Join-Path $env:TEMP ("lecturetron-install-smoke-{0}.json" -f ([guid]::NewGuid()))
    $smokeErrorPath = Join-Path $env:TEMP ("lecturetron-install-smoke-{0}.log" -f ([guid]::NewGuid()))
    try {
        $smokeArguments = @(
            '-NoLogo', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $smokeScript,
            '-BundlePath', $bundle,
            '-AudioPath', ([System.IO.Path]::GetFullPath($InstallSmokeAudio)),
            '-ModelArtifact', ([System.IO.Path]::GetFullPath($InstallSmokeModel)),
            '-ComputeApi', $InstallSmokeComputeApi
        )
        if ($InstallSmokeComputeApi -eq 'cuda') {
            $smokeArguments += @('-CudaDevice', [string]$InstallSmokeCudaDevice)
        }
        & powershell @smokeArguments 1> $smokeOutputPath 2> $smokeErrorPath
        if ($LASTEXITCODE -ne 0) {
            throw "The relocated install smoke failed; inspect $smokeErrorPath."
        }
        $installSmokeData = Get-Content -LiteralPath $smokeOutputPath -Raw | ConvertFrom-Json
        if ($installSmokeData.schema_version -ne 1 -or
            $installSmokeData.runtime_smoke.state -ne 'complete' -or
            $installSmokeData.runtime_smoke.clean_environment -ne $true) {
            throw 'The relocated install smoke returned an unexpected report.'
        }
        $installSmoke = 'passed'
    }
    finally {
        Remove-Item -LiteralPath $smokeOutputPath, $smokeErrorPath -Force -ErrorAction SilentlyContinue
    }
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
    native_runtime_required = [bool]$RequireNativeRuntime
    native_dlls_checked = @($nativeDllNames)
    native_runtime = @($nativeRuntimeFiles)
    manifest = 'passed'
    model_catalog = 'passed'
    offline_install_help = 'passed'
    offline_install = $offlineInstall
    model_attributions = 'passed'
    runtime_smoke = $runtimeSmoke
    runtime_smoke_clean_environment = [bool]$RuntimeSmokeCleanEnvironment
    runtime_smoke_data = $runtimeSmokeData
    install_smoke = $installSmoke
    install_smoke_data = $installSmokeData
    python_import_smoke = $pythonImportSmoke
    python_import_smoke_data = $pythonImportSmokeData
} | ConvertTo-Json -Compress
