#!/usr/bin/env bash
# Runs all 7 standalone educational examples in sequence on Linux or macOS.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PY=".venv/bin/python"
if [[ ! -x "${PY}" ]]; then
    echo "Error: Virtual environment not found. Run ./scripts/setup.sh first." >&2
    exit 1
fi

EXAMPLES=(
    "examples/01_opengl_context_ctypes.py"
    "examples/02_procedural_city.py"
    "examples/03_shaders_showcase.py"
    "examples/04_animation_traffic.py"
    "examples/05_procedural_audio.py"
    "examples/06_frame_inspection_pillow.py"
    "examples/07_encode_obs_dlls.py"
)

for script in "${EXAMPLES[@]}"; do
    echo ""
    echo "------------------------------------------------------------------------"
    echo "Running ${script}"
    echo "------------------------------------------------------------------------"
    "${PY}" "${script}"
done

echo ""
echo "All 7 educational examples finished successfully!"
