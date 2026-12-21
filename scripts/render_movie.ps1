<#
.SYNOPSIS
    Runs the full Coruscant procedural 3D rendering and audio synthesis pipeline.
.EXAMPLE
    .\scripts\render_movie.ps1 -Preset quick
    .\scripts\render_movie.ps1 -Preset preview
    .\scripts\render_movie.ps1 -Preset production
#>
[CmdletBinding()]
param(
    [ValidateSet("quick", "preview", "production")]
    [string]$Preset = "quick",

    [switch]$SaveAllFrames,
    [switch]$NoAudio
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Virtual environment not found. Run .\scripts\setup.ps1 first."
}

$ArgsList = @("render_production.py", "--preset", $Preset)
if ($SaveAllFrames) { $ArgsList += "--save-all-frames" }
if ($NoAudio) { $ArgsList += "--no-audio" }

Write-Host "Launching Coruscant production renderer (Preset: $Preset)..." -ForegroundColor Cyan
& $Py @ArgsList
if ($LASTEXITCODE -ne 0) {
    throw "Render pipeline failed with exit code $LASTEXITCODE"
}
