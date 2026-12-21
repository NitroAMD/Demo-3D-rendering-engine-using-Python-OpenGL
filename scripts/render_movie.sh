#!/usr/bin/env bash
# Runs the full Coruscant procedural 3D rendering and audio synthesis pipeline
# on Linux or macOS.
#
# Examples:
#   ./scripts/render_movie.sh --preset quick
#   ./scripts/render_movie.sh --preset preview
#   ./scripts/render_movie.sh --preset production
#   ./scripts/render_movie.sh -p quick --save-all-frames

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PY=".venv/bin/python"
if [[ ! -x "${PY}" ]]; then
    echo "Error: Virtual environment not found. Run ./scripts/setup.sh first." >&2
    exit 1
fi

PRESET="quick"
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: ./scripts/render_movie.sh [OPTIONS]

Options:
  -p, --preset NAME      Preset to render: quick (default), preview, production
      --frames N         Override total frame count
      --samples N        Override temporal samples per frame (e.g. 1, 2, 4)
      --save-all-frames  Save every rendered frame as PNG via Pillow
      --no-audio         Skip procedural audio synthesis
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -p|--preset)
            PRESET="${2:?Missing value for --preset}"
            shift 2
            ;;
        --frames|--samples)
            EXTRA_ARGS+=("$1" "${2:?Missing value for $1}")
            shift 2
            ;;
        --save-all-frames|--no-audio)
            EXTRA_ARGS+=("$1")
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "${PRESET}" in
    quick|preview|production) ;;
    *)
        echo "Invalid preset '${PRESET}'. Choose one of: quick, preview, production" >&2
        exit 2
        ;;
esac

echo "Launching Coruscant production renderer (Preset: ${PRESET})..."
"${PY}" render_production.py --preset "${PRESET}" "${EXTRA_ARGS[@]}"
