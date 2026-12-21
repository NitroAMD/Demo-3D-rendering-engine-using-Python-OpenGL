<#
.SYNOPSIS
    Bootstraps the Python virtual environment and verifies GPU (OpenGL 4.6)
    and OBS Studio native media DLLs for the Coruscant educational repository.
#>
[CmdletBinding()]
param(
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== Coruscant Production Environment Setup ===" -ForegroundColor Cyan

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "[1/3] Creating virtual environment (.venv)..." -ForegroundColor Yellow
    & $PythonExe -m venv .venv
} else {
    Write-Host "[1/3] Virtual environment (.venv) already exists." -ForegroundColor Green
}

Write-Host "[2/3] Installing requirements (NumPy & Pillow)..." -ForegroundColor Yellow
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "[3/3] Verifying OpenGL 4.6 GPU context & OBS Studio DLLs..." -ForegroundColor Yellow
& .\.venv\Scripts\python.exe examples\01_opengl_context_ctypes.py
& .\.venv\Scripts\python.exe -c "from coruscant.media import load_obs_libraries; lib = load_obs_libraries(); print(f'OBS DLLs OK: {lib.dll_dir} (FFmpeg {lib.ffmpeg_version}, libx264-{lib.x264_api_build})')"

Write-Host "`nSetup complete! Run .\scripts\run_examples.ps1 or .\scripts\render_movie.ps1." -ForegroundColor Green
