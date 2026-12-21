"""
Example 06: Saving & Inspecting Rendered Frames with Pillow
===========================================================

Renders 4 keyframes across the 20-second flight, saves each PNG via Pillow,
runs luminance/exposure/clipping diagnostics, and composes a labeled 2x2
production contact sheet.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coruscant.config import get_preset
from coruscant.gl import GL46, GLContext
from coruscant.gl.renderer import CinematicRenderer
from coruscant.media import build_contact_sheet, inspect_frame, save_frame_png
from coruscant.scene import TrafficSystem, generate_city


def main() -> None:
    print("=== Example 06: Pillow Frame Saving & Exposure Inspection ===")
    cfg = replace(get_preset("quick"), samples_per_frame=4)
    city = generate_city(tower_count=cfg.tower_count, bridge_count=cfg.bridge_count, seed=cfg.seed)
    traffic = TrafficSystem(ship_count=cfg.ship_count, seed=cfg.seed, duration_s=20.0)

    out_dir = Path("output/examples/frames")
    keyframe_indices = [0, 180, 390, 599]
    labeled = []

    with GLContext(major=4, minor=6):
        gl = GL46()
        renderer = CinematicRenderer(gl, cfg, city)
        try:
            for fidx in keyframe_indices:
                rgb = renderer.render_frame(fidx, traffic)
                png_path = save_frame_png(rgb, out_dir / f"keyframe_{fidx:04d}.png")
                m = inspect_frame(rgb)
                t_sec = fidx / 30.0
                z_m = t_sec * 21.0
                print(
                    f"  {png_path} | t={t_sec:5.2f}s z={z_m:5.1f}m | "
                    f"mean_luma={m.mean_luma:5.1f} | RGB=({m.mean_rgb[0]:.0f},{m.mean_rgb[1]:.0f},{m.mean_rgb[2]:.0f}) | "
                    f"clip(dark={m.pct_dark_clipped:.2f}%, bright={m.pct_bright_clipped:.2f}%)"
                )
                labeled.append((f"Frame {fidx:04d} | t={t_sec:.1f}s | z={z_m:.0f}m | luma={m.mean_luma:.1f}", rgb))
        finally:
            renderer.close()

    sheet = build_contact_sheet(labeled, Path("output/examples/06_contact_sheet.png"), cols=2)
    print(f"Saved Pillow contact sheet -> {sheet}")


if __name__ == "__main__":
    main()
