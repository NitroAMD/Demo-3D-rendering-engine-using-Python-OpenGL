"""
Coruscant Main Production Orchestrator
======================================

Runs the complete end-to-end pipeline using ONLY Python, NumPy, OpenGL 4.6
(ctypes), GLSL 4.60, Pillow, and OBS Studio's libx264/FFmpeg DLLs:
  1. Procedurally generates the 3D ecumenopolis (~969,000 triangles in `production`)
  2. Synthesizes the stereo procedural soundtrack (engines, Doppler, pan, wind, chords, reverb)
  3. Initializes a native OpenGL 4.6 Core Profile GPU context via Win32/WGL ctypes
  4. Renders all frames (4x temporal supersampling + all 7 GLSL cinematic shaders)
  5. Saves & inspects keyframes + contact sheet with Pillow
  6. Encodes H.264 video + AAC audio straight into an `.mp4` via OBS Studio's FFmpeg/libx264 DLLs
  7. Verifies the finished `.mp4` via FFmpeg's `avformat` demuxer!

Usage:
    python render_production.py --preset quick
    python render_production.py --preset preview
    python render_production.py --preset production
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import time

from coruscant.audio import save_wav, synthesize_soundtrack
from coruscant.config import PRESETS, get_preset
from coruscant.gl import GL46, GLContext
from coruscant.gl.renderer import CinematicRenderer
from coruscant.media import (
    MP4ProductionWriter,
    build_contact_sheet,
    inspect_frame,
    load_obs_libraries,
    save_frame_png,
    verify_mp4,
)
from coruscant.scene import TrafficSystem, generate_city


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Coruscant Procedural 3D City Renderer")
    p.add_argument("--preset", choices=sorted(PRESETS), default="quick", help="Render quality/length preset")
    p.add_argument("--output-dir", type=Path, default=Path("output"), help="Output directory")
    p.add_argument("--frames", type=int, default=None, help="Override total frame count")
    p.add_argument("--samples", type=int, default=None, help="Override samples per frame (e.g. 1, 2, 4)")
    p.add_argument("--save-all-frames", action="store_true", help="Save every rendered frame as PNG via Pillow")
    p.add_argument("--no-audio", action="store_true", help="Skip procedural audio synthesis")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_preset(args.preset)
    cfg = replace(
        cfg,
        output_dir=args.output_dir / args.preset,
        num_frames=args.frames if args.frames is not None else cfg.num_frames,
        samples_per_frame=args.samples if args.samples is not None else cfg.samples_per_frame,
        save_all_frames=args.save_all_frames or cfg.save_all_frames,
    )

    out_dir = cfg.output_dir
    frames_dir = out_dir / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / f"coruscant_{cfg.name}.mp4"
    wav_path = out_dir / f"coruscant_{cfg.name}.wav"
    sheet_path = out_dir / f"coruscant_{cfg.name}_contact_sheet.png"

    print("=" * 72)
    print(f"CORUSCANT PROCEDURAL 3D ENGINE  |  Preset: {cfg.name.upper()}")
    print(
        f"Resolution: {cfg.width}x{cfg.height}  |  {cfg.num_frames} frames @ {cfg.fps} FPS "
        f"({cfg.duration_seconds:.2f}s)  |  {cfg.samples_per_frame} samples/frame"
    )
    print("=" * 72)

    # 1. Procedural City Generation
    t0 = time.perf_counter()
    city = generate_city(tower_count=cfg.tower_count, bridge_count=cfg.bridge_count, seed=cfg.seed)
    t_city = time.perf_counter() - t0
    st = city.stats
    print(
        f"[1/5] Procedural city generated in {t_city:.2f}s: "
        f"{st.triangle_count:,} triangles ({st.vertex_count:,} vertices)"
    )
    print(
        f"      Towers: {st.tower_count:,} ({st.cylindrical_towers:,} cylindrical) | "
        f"Domes: {st.domed_rooftops:,} | Antennas: {st.communication_antennas:,} | "
        f"Platforms: {st.observation_platforms:,} | Skybridges: {st.connecting_bridges:,}"
    )

    traffic = TrafficSystem(ship_count=cfg.ship_count, seed=cfg.seed, duration_s=cfg.duration_seconds)

    # 2. Procedural Soundtrack Synthesis (Pure NumPy)
    soundtrack = None
    if not args.no_audio:
        t0 = time.perf_counter()
        soundtrack = synthesize_soundtrack(
            duration_s=cfg.duration_seconds,
            sample_rate=cfg.audio_sample_rate,
            traffic=traffic,
            camera_speed=cfg.camera_speed,
            seed=cfg.seed,
        )
        save_wav(wav_path, soundtrack.mix_final, cfg.audio_sample_rate)
        t_aud = time.perf_counter() - t0
        print(f"[2/5] Procedural stereo soundtrack synthesized in {t_aud:.2f}s -> {wav_path}")
    else:
        print("[2/5] Audio synthesis skipped (--no-audio)")

    # 3. Load OBS Studio Native DLLs (Windows) or fall back to system FFmpeg (Linux/macOS)
    obs_libs = None
    try:
        obs_libs = load_obs_libraries()
        print(
            f"[3/5] Loaded native media DLLs from {obs_libs.dll_dir} "
            f"(FFmpeg {obs_libs.ffmpeg_version}, libx264-{obs_libs.x264_api_build})"
        )
    except FileNotFoundError:
        print("[3/5] OBS Windows DLLs not present -> using portable system FFmpeg (libx264 + AAC)")

    # 4. OpenGL 4.6 GPU Rendering + Direct H.264/AAC MP4 Encoding
    contact_samples: list[tuple[str, object]] = []
    sample_indices = {
        int(round(i * (cfg.num_frames - 1) / 3.0)) for i in range(min(4, cfg.num_frames))
    }

    with GLContext(major=4, minor=6) as gl_ctx:
        info = gl_ctx.info
        print(f"[4/5] GPU Context: {info.renderer} | OpenGL {info.gl_version} | GLSL {info.glsl_version}")
        gl = GL46()
        renderer = CinematicRenderer(gl, cfg, city)

        t_render_start = time.perf_counter()
        try:
            with MP4ProductionWriter(
                output_path=mp4_path,
                width=cfg.width,
                height=cfg.height,
                fps=cfg.fps,
                crf=cfg.crf,
                preset=cfg.x264_preset,
                audio_sample_rate=cfg.audio_sample_rate,
                with_audio=soundtrack is not None,
                libs=obs_libs,
            ) as writer:
                for frame_idx in range(cfg.num_frames):
                    rgb = renderer.render_frame(frame_idx, traffic)
                    writer.write_video_frame(rgb)

                    if cfg.save_all_frames or (frame_idx % max(1, cfg.save_keyframe_interval) == 0) or (
                        frame_idx == cfg.num_frames - 1
                    ):
                        save_frame_png(rgb, frames_dir / f"frame_{frame_idx:04d}.png")

                    if frame_idx in sample_indices:
                        m = inspect_frame(rgb)
                        t_sec = frame_idx / float(cfg.fps)
                        cam_z = t_sec * cfg.camera_speed
                        contact_samples.append(
                            (f"Frame {frame_idx:04d} | t={t_sec:.2f}s | z={cam_z:.0f}m | luma={m.mean_luma:.1f}", rgb.copy())
                        )

                    if (frame_idx + 1) % max(1, cfg.num_frames // 10) == 0 or frame_idx + 1 == cfg.num_frames:
                        elapsed = time.perf_counter() - t_render_start
                        rate = (frame_idx + 1) / max(elapsed, 1e-6)
                        print(f"      Rendered {frame_idx + 1:4d}/{cfg.num_frames} frames ({rate:5.1f} fps, {elapsed:5.1f}s)")

                if soundtrack is not None:
                    writer.write_audio(soundtrack.mix_final)
        finally:
            renderer.close()

    t_render = time.perf_counter() - t_render_start
    if contact_samples:
        build_contact_sheet(contact_samples, sheet_path, cols=2)
        print(f"      Saved Pillow inspection contact sheet -> {sheet_path}")

    # 5. Verify Final MP4 via FFmpeg avformat Demuxer
    report = verify_mp4(mp4_path, libs=obs_libs)
    print(
        f"[5/5] Verified MP4: {report.path} "
        f"({report.file_size_bytes / (1024 * 1024):.2f} MB, {report.duration_seconds:.2f}s, "
        f"{report.nb_streams} streams) | Render+Encode time: {t_render:.2f}s"
    )
    for s in report.streams:
        if s.media_type == "video":
            print(f"      Stream #{s.index} [video]: {s.codec_name} {s.width}x{s.height}, {s.packet_count} packets")
        elif s.media_type == "audio":
            print(
                f"      Stream #{s.index} [audio]: {s.codec_name} {s.sample_rate} Hz {s.channels}ch, "
                f"{s.packet_count} packets"
            )
    print("Production complete!")


if __name__ == "__main__":
    main()
