<##
Exercise Python-project import through a staged LectureTron CLI bundle.

The script creates a minimal legacy project in an ignored temporary directory,
imports it with the packaged CLI, and verifies that the original manifest and
audio bytes remain unchanged while the Rust project contains the compatibility
archive and immutable engine transcript.
##>
param(
    [Parameter(Mandatory = $true)]
    [string]$BundlePath,

    [Parameter(Mandatory = $true)]
    [string]$AudioPath,

    [string]$OutputDirectory
)

$ErrorActionPreference = 'Stop'

function Get-FullPath([string]$Path) {
    [System.IO.Path]::GetFullPath($Path)
}

function Write-Utf8Json([string]$Path, [object]$Value) {
    $json = $Value | ConvertTo-Json -Depth 8
    [System.IO.File]::WriteAllText($Path, $json, [System.Text.UTF8Encoding]::new($false))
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

$bundle = Get-FullPath $BundlePath
$audio = Get-FullPath $AudioPath
$defaultOutputDirectory = Join-Path $PSScriptRoot '..\tmp\python-import-smoke'
$OutputDirectory = if ([string]::IsNullOrWhiteSpace($OutputDirectory)) { $defaultOutputDirectory } else { $OutputDirectory }
$outputRoot = Get-FullPath $OutputDirectory
if (-not (Test-Path -LiteralPath $bundle -PathType Container)) {
    throw "Release bundle directory does not exist: $bundle"
}
if (-not (Test-Path -LiteralPath $audio -PathType Leaf)) {
    throw "Audio fixture does not exist: $audio"
}

$script:LectureTronExe = Join-Path $bundle 'lecturetron.exe'
if (-not (Test-Path -LiteralPath $script:LectureTronExe -PathType Leaf)) {
    throw "Release bundle is missing lecturetron.exe: $bundle"
}

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$runDirectory = Join-Path $outputRoot $stamp
$legacy = Join-Path $runDirectory 'legacy-python'
$projects = Join-Path $runDirectory 'rust-projects'
$legacyAudio = Join-Path $legacy 'audio\lecture.wav'
$legacyTranscripts = Join-Path $legacy 'transcripts'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $legacyAudio), $legacyTranscripts, $projects | Out-Null
Copy-Item -LiteralPath $audio -Destination $legacyAudio

$manifest = [pscustomobject]@{
    name = 'legacy-smoke'
    title = 'Imported legacy smoke'
    language = 'fa'
    sources = @([pscustomobject]@{ path = 'audio/lecture.wav' })
    runs = @([pscustomobject]@{
        id = 'legacy-run-1'
        started_at = '2026-12-31T00:00:00Z'
        finished_at = '2026-12-31T00:00:02Z'
        state = 'complete'
        model_id = 'legacy-whisper'
        device = 'cpu'
        chunks_total = 1
        chunks_done = 1
        plan_fingerprint = 'legacy-plan'
        audio_digest = 'legacy-audio'
    })
    revisions = @()
    exports = @()
}
$manifestPath = Join-Path $legacy 'project.json'
Write-Utf8Json $manifestPath $manifest
$transcript = [pscustomobject]@{
    segments = @([pscustomobject]@{
        id = 'legacy-segment-1'
        start = 0.0
        end = 1.0
        text = 'سلام دنیا'
        language = 'fa'
        confidence = 0.95
        words = @()
    })
}
Write-Utf8Json (Join-Path $legacyTranscripts 'raw.json') $transcript

$manifestHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $manifestPath).Hash.ToLowerInvariant()
$audioHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $legacyAudio).Hash.ToLowerInvariant()
$imported = Invoke-LectureTronJson -Arguments @(
    '--json', 'project', 'import-python', $legacy, '--projects-dir', $projects
) -Operation 'import' -Directory $runDirectory
$data = $imported.result.data
$projectPath = [string]$data.project.path
if ($imported.result.kind -ne 'legacy_import' -or $data.imported_sources -ne 1 -or $data.imported_engine_segments -ne 1) {
    throw 'The packaged Python import returned an incomplete compatibility report.'
}
if (-not (Test-Path -LiteralPath $projectPath -PathType Container)) {
    throw "The imported Rust project does not exist: $projectPath"
}
$archivedManifest = Join-Path $projectPath 'legacy-python\project.json'
$archivedTranscript = Join-Path $projectPath 'legacy-python\transcripts\raw.json'
if (-not (Test-Path -LiteralPath $archivedManifest -PathType Leaf) -or
    -not (Test-Path -LiteralPath $archivedTranscript -PathType Leaf)) {
    throw 'The imported project is missing the archived Python compatibility files.'
}
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $manifestPath).Hash.ToLowerInvariant() -ne $manifestHash -or
    (Get-FileHash -Algorithm SHA256 -LiteralPath $legacyAudio).Hash.ToLowerInvariant() -ne $audioHash) {
    throw 'The source legacy project changed during import.'
}

[pscustomobject]@{
    schema_version = 1
    bundle = $bundle
    executable_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $script:LectureTronExe).Hash.ToLowerInvariant()
    source_project = $legacy
    imported_project = $projectPath
    imported_sources = $data.imported_sources
    imported_engine_segments = $data.imported_engine_segments
    archived_legacy_files = $data.archived_legacy_files
    original_manifest_sha256 = $manifestHash
    original_audio_sha256 = $audioHash
    compatibility_archive = $archivedManifest
} | ConvertTo-Json -Depth 4 -Compress
