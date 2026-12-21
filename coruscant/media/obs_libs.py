"""
Discovers and loads native video/audio encoding DLLs directly from an existing
Windows OBS Studio installation via `ctypes` — zero extra installs required!

Libraries loaded from `C:\\Program Files\\obs-studio\\bin\\64bit`:
  - `avutil-*.dll`     (FFmpeg utilities, AVFrame, AVChannelLayout, AVOpt)
  - `swscale-*.dll`    (Fast SIMD RGB24 -> YUV420P color conversion)
  - `swresample-*.dll` (Audio resampling / format conversion)
  - `avcodec-*.dll`    (H.264 / AAC encoders & decoders)
  - `avformat-*.dll`   (MP4 container muxer & demuxer/verifier)
  - `libx264-*.dll`    (Direct libx264 H.264 encoder library)
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path

DEFAULT_SEARCH_DIRS = [
    Path(r"C:\Program Files\obs-studio\bin\64bit"),
    Path(r"C:\Program Files (x86)\obs-studio\bin\64bit"),
]


@dataclass
class OBSLibraries:
    dll_dir: Path
    avutil: ctypes.CDLL
    swscale: ctypes.CDLL
    swresample: ctypes.CDLL
    avcodec: ctypes.CDLL
    avformat: ctypes.CDLL
    libx264: ctypes.CDLL
    x264_api_build: int
    ffmpeg_version: str
    avcodec_version: str
    avformat_version: str
    swscale_version: str


def _find_dll(dll_dir: Path, prefix: str) -> Path:
    matches = sorted(dll_dir.glob(f"{prefix}-*.dll"))
    if not matches:
        raise FileNotFoundError(f"Could not find {prefix}-*.dll in {dll_dir}")
    return matches[-1]


def _unpack_ver(v: int) -> str:
    return f"{(v >> 16) & 0xFF}.{(v >> 8) & 0xFF}.{v & 0xFF}"


def find_obs_bin_dir(custom_dir: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if custom_dir is not None:
        candidates.append(Path(custom_dir))
    env_dir = os.environ.get("CORUSCANT_OBS_BIN")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend(DEFAULT_SEARCH_DIRS)

    for d in candidates:
        if d.is_dir() and list(d.glob("avcodec-*.dll")) and list(d.glob("libx264-*.dll")):
            return d
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"OBS Studio 64-bit DLL directory not found (searched: {searched}). "
        "Install OBS Studio or set CORUSCANT_OBS_BIN to a directory containing FFmpeg & libx264 DLLs."
    )


def load_obs_libraries(custom_dir: str | Path | None = None) -> OBSLibraries:
    """Locate and load OBS Studio's FFmpeg & libx264 DLLs via ctypes."""
    dll_dir = find_obs_bin_dir(custom_dir)
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(dll_dir))

    avutil_p = _find_dll(dll_dir, "avutil")
    swscale_p = _find_dll(dll_dir, "swscale")
    swresample_p = _find_dll(dll_dir, "swresample")
    avcodec_p = _find_dll(dll_dir, "avcodec")
    avformat_p = _find_dll(dll_dir, "avformat")
    x264_p = _find_dll(dll_dir, "libx264")

    # Extract libx264 ABI build number from filename (e.g., libx264-164.dll -> 164)
    x264_build = int(x264_p.stem.split("-")[-1])

    avutil = ctypes.CDLL(str(avutil_p))
    swscale = ctypes.CDLL(str(swscale_p))
    swresample = ctypes.CDLL(str(swresample_p))
    avcodec = ctypes.CDLL(str(avcodec_p))
    avformat = ctypes.CDLL(str(avformat_p))
    libx264 = ctypes.CDLL(str(x264_p))

    avutil.av_version_info.restype = ctypes.c_char_p
    avcodec.avcodec_version.restype = ctypes.c_uint
    avformat.avformat_version.restype = ctypes.c_uint
    swscale.swscale_version.restype = ctypes.c_uint

    return OBSLibraries(
        dll_dir=dll_dir,
        avutil=avutil,
        swscale=swscale,
        swresample=swresample,
        avcodec=avcodec,
        avformat=avformat,
        libx264=libx264,
        x264_api_build=x264_build,
        ffmpeg_version=avutil.av_version_info().decode("utf-8", errors="replace"),
        avcodec_version=_unpack_ver(avcodec.avcodec_version()),
        avformat_version=_unpack_ver(avformat.avformat_version()),
        swscale_version=_unpack_ver(swscale.swscale_version()),
    )
