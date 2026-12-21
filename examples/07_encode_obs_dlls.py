"""
Example 07: Direct `ctypes` Video & Audio Encoding via OBS Studio's DLLs
========================================================================

Demonstrates BOTH native encoding paths using the DLLs already installed with
OBS Studio (no standalone `ffmpeg.exe` required!):
  1. Direct `libx264-*.dll` + `swscale-*.dll` -> raw H.264 Annex-B (`.h264`)
  2. Direct `avcodec` (libx264 + aac) + `avformat` + `swscale` -> muxed `.mp4`
  3. Direct `avformat_open_input` verification of the resulting `.mp4`!
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coruscant.audio.dsp import equal_power_pan
from coruscant.media import DirectX264Encoder, MP4ProductionWriter, load_obs_libraries, verify_mp4


def make_test_frame(width: int, height: int, idx: int, total: int) -> np.ndarray:
    """Generate a smooth animated RGB24 test pattern in NumPy."""
    x, y = np.meshgrid(
        np.linspace(0.0, 1.0, width, dtype=np.float32),
        np.linspace(0.0, 1.0, height, dtype=np.float32),
    )
    phase = idx / float(total) * 2.0 * np.pi
    r = (0.5 + 0.5 * np.sin(x * 6.0 + phase)) * 255.0
    g = (0.5 + 0.5 * np.cos(y * 5.0 - phase)) * 255.0
    b = (0.5 + 0.5 * np.sin((x + y) * 4.0 + phase * 1.5)) * 255.0
    return np.stack([r, g, b], axis=2).astype(np.uint8)


def main() -> None:
    print("=== Example 07: Video & Audio Encoding (OBS DLLs via ctypes / FFmpeg) ===")
    libs = None
    try:
        libs = load_obs_libraries()
        print(f"OBS DLL Directory : {libs.dll_dir}")
        print(f"FFmpeg Version    : {libs.ffmpeg_version} (avcodec {libs.avcodec_version}, avformat {libs.avformat_version}, swscale {libs.swscale_version})")
        print(f"libx264 API Build : {libs.x264_api_build}\n")
    except FileNotFoundError:
        print("OBS Studio Windows DLLs not found on this OS -> running portable FFmpeg/ffprobe path.\n")

    w, h, fps, n_frames = 640, 272, 30, 45
    out_dir = Path("output/examples")
    raw_h264 = out_dir / "07_direct_libx264.h264"
    muxed_mp4 = out_dir / "07_ffmpeg_muxed.mp4"

    # 1. Direct libx264-164.dll raw H.264 Annex-B encoding (when OBS DLLs are available)
    if libs is not None:
        with DirectX264Encoder(raw_h264, w, h, fps=fps, crf=20, preset="veryfast", libs=libs) as enc:
            for i in range(n_frames):
                enc.encode_frame(make_test_frame(w, h, i, n_frames))
        print(f"[1] Direct libx264 -> {raw_h264} ({raw_h264.stat().st_size:,} bytes, {n_frames} frames)")
    else:
        print("[1] Direct libx264-164.dll step skipped on non-Windows host (handled by FFmpeg below)")

    # 2. Direct FFmpeg avcodec + avformat + swscale MP4 (H.264 + AAC)
    sr = 48_000
    dur = n_frames / float(fps)
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    chirp = (0.3 * np.sin(2.0 * np.pi * (220.0 + 180.0 * t) * t)).astype(np.float32)
    stereo = equal_power_pan(chirp, np.sin(2.0 * np.pi * 0.5 * t))

    with MP4ProductionWriter(muxed_mp4, w, h, fps=fps, crf=20, preset="veryfast", audio_sample_rate=sr, libs=libs) as wtr:
        for i in range(n_frames):
            wtr.write_video_frame(make_test_frame(w, h, i, n_frames))
        wtr.write_audio(stereo)
    print(f"[2] FFmpeg MP4 mux -> {muxed_mp4} ({muxed_mp4.stat().st_size:,} bytes)")

    # 3. Verify MP4 by demuxing back with FFmpeg avformat
    report = verify_mp4(muxed_mp4, libs=libs)
    print(f"[3] Verified MP4   : duration={report.duration_seconds:.2f}s, streams={report.nb_streams}")
    for s in report.streams:
        print(f"      Stream #{s.index} ({s.media_type}): codec={s.codec_name}, packets={s.packet_count}")


if __name__ == "__main__":
    main()
