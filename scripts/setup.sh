#!/usr/bin/env bash
# Bootstraps the Python virtual environment and verifies OpenGL + FFmpeg
# on Linux and macOS for the Coruscant educational repository.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "=== Coruscant Production Environment Setup (Bash / Linux & macOS) ==="

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "Error: '${PYTHON_BIN}' not found on PATH. Install Python 3.12+ first." >&2
    exit 1
fi

if [[ ! -x ".venv/bin/python" ]]; then
    echo "[1/3] Creating virtual environment (.venv)..."
    "${PYTHON_BIN}" -m venv .venv
else
    echo "[1/3] Virtual environment (.venv) already exists."
fi

echo "[2/3] Installing requirements (NumPy & Pillow)..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

echo "[3/3] Verifying OpenGL context & FFmpeg availability..."
if ! .venv/bin/python examples/01_opengl_context_ctypes.py; then
    echo ""
    echo "Warning: OpenGL context probe failed."
    echo "  - On Ubuntu/Debian Linux, install: sudo apt install libegl1 libgl1 libopengl0 mesa-utils"
    echo "  - On headless Linux without a GPU, software rendering works via Mesa: LIBGL_ALWAYS_SOFTWARE=1"
    echo "  - Pure-NumPy examples (02, 04, 05) still work without OpenGL."
fi

if command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1; then
    echo "FFmpeg OK: $(ffmpeg -version | head -n 1)"
else
    echo ""
    echo "Warning: 'ffmpeg' / 'ffprobe' not found on PATH."
    echo "  - Ubuntu/Debian: sudo apt install ffmpeg"
    echo "  - Fedora:        sudo dnf install ffmpeg"
    echo "  - Arch:          sudo pacman -S ffmpeg"
    echo "  - macOS:         brew install ffmpeg"
fi

echo ""
echo "Setup complete! Next steps:"
echo "  ./scripts/run_examples.sh"
echo "  ./scripts/render_movie.sh --preset quick"
