<#
Manual performance check for sparse or continuous, multi-hour source planning.
It creates synthetic Opus audio and CLI reports under ignored tmp; it does not
run ASR or store transcript text. Build an optimized CLI before invoking it.
#>
param(
    [string]$LectureTronExe = (Join-Path $PSScriptRoot '..\target\release\lecturetron.exe'),
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '..\tmp\longform-smoke'),
    [ValidateRange(60, 172800)]
    [int]$DurationSeconds = 7200,
    [ValidateSet('sparse', 'continuous')]
    [string]$SpeechMode = 'sparse',
    [ValidateRange(1, 300)]
    [int]$SpeechBurstSeconds = 8,
    [ValidateRange(30, 3600)]
    [int]$SpeechIntervalSeconds = 600,
    [ValidateRange(6, 128)]
    [int]$BitrateKbps = 24,
    [ValidateRange(30, 7200)]
    [int]$TimeoutSeconds = 600
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $LectureTronExe -PathType Leaf)) {
    throw "LectureTron CLI executable not found: $LectureTronExe"
}
$ffmpeg = (Get-Command ffmpeg -ErrorAction Stop).Source
$ffprobe = (Get-Command ffprobe -ErrorAction Stop).Source

$OutputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)
$runDirectory = Join-Path $OutputDirectory $SpeechMode
$projectsDirectory = Join-Path $runDirectory 'projects'
New-Item -ItemType Directory -Force -Path $runDirectory, $projectsDirectory | Out-Null

$audioPath = Join-Path $runDirectory "two-hour-$SpeechMode.opus"
if ($SpeechMode -eq 'continuous') {
    $filter = "aevalsrc=0.08*sin(2*PI*440*t):s=16000:d=$DurationSeconds"
} else {
    $filter = "aevalsrc=if(lt(mod(t\,$SpeechIntervalSeconds)\,$SpeechBurstSeconds)\,0.08*sin(2*PI*440*t)\,0):s=16000:d=$DurationSeconds"
}
& $ffmpeg -hide_banner -loglevel error -y -f lavfi -i $filter -c:a libopus -b:a "${BitrateKbps}k" -ac 1 $audioPath
if ($LASTEXITCODE -ne 0) {
    throw "ffmpeg failed to generate the $SpeechMode long-form fixture (exit $LASTEXITCODE)"
}

$durationText = & $ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 $audioPath
if ($LASTEXITCODE -ne 0) {
    throw "ffprobe failed to inspect the generated fixture (exit $LASTEXITCODE)"
}
$fixtureDurationSeconds = [double]::Parse($durationText, [Globalization.CultureInfo]::InvariantCulture)

$createdJson = Join-Path $runDirectory 'created.json'
$createdLog = Join-Path $runDirectory 'created.log'
& $LectureTronExe project new "longform-$SpeechMode" --json --projects-dir $projectsDirectory 1> $createdJson 2> $createdLog
if ($LASTEXITCODE -ne 0) {
    throw "LectureTron project creation failed (exit $LASTEXITCODE): $createdLog"
}
$projectPath = (Get-Content -LiteralPath $createdJson -Raw | ConvertFrom-Json).result.data.path

$sourceJson = Join-Path $runDirectory 'source.json'
$sourceLog = Join-Path $runDirectory 'source.log'
& $LectureTronExe project add-audio --json --reference $projectPath $audioPath 1> $sourceJson 2> $sourceLog
if ($LASTEXITCODE -ne 0) {
    throw "LectureTron source import failed (exit $LASTEXITCODE): $sourceLog"
}

$planJson = Join-Path $runDirectory 'plan.json'
$planLog = Join-Path $runDirectory 'plan.log'
$planArguments = 'project plan --json "{0}"' -f $projectPath
$stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
$process = Start-Process -FilePath $LectureTronExe -ArgumentList $planArguments -PassThru `
    -RedirectStandardOutput $planJson -RedirectStandardError $planLog -WindowStyle Hidden
$peakWorkingSetBytes = 0L
while (-not $process.HasExited) {
    $process.Refresh()
    if ($process.WorkingSet64 -gt $peakWorkingSetBytes) {
        $peakWorkingSetBytes = $process.WorkingSet64
    }
    if ($stopwatch.Elapsed.TotalSeconds -gt $TimeoutSeconds) {
        Stop-Process -Id $process.Id
        throw "LectureTron source planning exceeded the $TimeoutSeconds second timeout"
    }
    Start-Sleep -Milliseconds 20
}
$stopwatch.Stop()
$process.Refresh()
if ($process.ExitCode -ne 0) {
    throw "LectureTron source planning failed (exit $($process.ExitCode)): $planLog"
}

$plan = (Get-Content -LiteralPath $planJson -Raw | ConvertFrom-Json).result.data
[pscustomobject]@{
    schema_version = 1
    fixture_kind = 'synthetic_' + $SpeechMode + '_audio'
    fixture_duration_seconds = $fixtureDurationSeconds
    fixture_bytes = (Get-Item -LiteralPath $audioPath).Length
    analyzed_duration_seconds = $plan.duration_seconds
    speech_ratio = $plan.speech_ratio
    planned_chunks = $plan.chunks.Count
    elapsed_ms = $stopwatch.ElapsedMilliseconds
    sampled_peak_working_set_bytes = $peakWorkingSetBytes
    plan_json = $planJson
} | ConvertTo-Json -Compress
