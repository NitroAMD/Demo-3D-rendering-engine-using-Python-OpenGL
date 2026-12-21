<#
.SYNOPSIS
    Runs all 7 standalone educational examples in sequence.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Virtual environment not found. Run .\scripts\setup.ps1 first."
}

$Examples = @(
    "examples\01_opengl_context_ctypes.py",
    "examples\02_procedural_city.py",
    "examples\03_shaders_showcase.py",
    "examples\04_animation_traffic.py",
    "examples\05_procedural_audio.py",
    "examples\06_frame_inspection_pillow.py",
    "examples\07_encode_obs_dlls.py"
)

foreach ($script in $Examples) {
    Write-Host "`n------------------------------------------------------------------------" -ForegroundColor DarkCyan
    Write-Host "Running $script" -ForegroundColor Cyan
    Write-Host "------------------------------------------------------------------------" -ForegroundColor DarkCyan
    & $Py $script
    if ($LASTEXITCODE -ne 0) {
        throw "Example failed: $script (exit code $LASTEXITCODE)"
    }
}

Write-Host "`nAll 7 educational examples finished successfully!" -ForegroundColor Green
