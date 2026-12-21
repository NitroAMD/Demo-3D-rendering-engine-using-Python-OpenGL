"""
Example 03: Interactive GLSL Shader Showcase (All 7 Cinematic Effects!)
=======================================================================

Renders the exact same camera frame 8 times while progressively enabling each
GLSL 4.60 effect so you can visually inspect what every single shader adds:
  1. Raw Geometry (flat diffuse lighting only)
  2. + Shadow Mapping (sunlit buildings casting soft PCF shadows)
  3. + Specular Reflections (GGX sunlight glints & Fresnel sky bounce on metal)
  4. + Procedural Noise (weathered facade imperfections & FBM sky clouds)
  5. + Atmospheric Scattering (golden Coruscant dusk haze & distance aerial perspective)
  6. + Motion Blur (velocity-buffer streaks on fast-passing spaceships)
  7. + Bloom (HDR glowing ion thrusters, windows & aviation beacons)
  8. + ACES Filmic Tone Mapping (full cinematic final appearance!)

Saves an annotated 4x2 comparison sheet to `output/examples/03_shaders_showcase.png`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coruscant.config import get_preset
from coruscant.gl import GL46, GLContext
from coruscant.gl.renderer import CinematicRenderer, ShaderEffects
from coruscant.media import build_contact_sheet, inspect_frame
from coruscant.scene import TrafficSystem, generate_city


def main() -> None:
    print("=== Example 03: All 7 GLSL Shaders A/B Comparison ===")
    cfg = replace(get_preset("quick"), width=960, height=408, samples_per_frame=4)
    city = generate_city(tower_count=cfg.tower_count, bridge_count=cfg.bridge_count, seed=cfg.seed)
    traffic = TrafficSystem(ship_count=cfg.ship_count, seed=cfg.seed, duration_s=10.0)

    stages: list[tuple[str, ShaderEffects]] = [
        (
            "1. Raw Diffuse Geometry (All 7 FX OFF)",
            ShaderEffects(False, False, False, False, False, False, False),
        ),
        (
            "2. + Shadow Mapping (3x3 PCF Sun Shadows)",
            ShaderEffects(False, False, True, False, False, False, False),
        ),
        (
            "3. + Specular Reflections (GGX Metal + Fresnel)",
            ShaderEffects(False, False, True, True, False, False, False),
        ),
        (
            "4. + Procedural Noise (Surface Grain + FBM Clouds)",
            ShaderEffects(False, False, True, True, True, False, False),
        ),
        (
            "5. + Atmospheric Scattering (Rayleigh/Mie Haze)",
            ShaderEffects(True, False, True, True, True, False, False),
        ),
        (
            "6. + Motion Blur (Velocity MRT + 4x Temporal)",
            ShaderEffects(True, False, True, True, True, False, True),
        ),
        (
            "7. + HDR Bloom (Glowing Engines & Windows)",
            ShaderEffects(True, True, True, True, True, False, True),
        ),
        (
            "8. + ACES Filmic Tone Mapping (FINAL CINEMATIC)",
            ShaderEffects(True, True, True, True, True, True, True),
        ),
    ]

    panels = []
    with GLContext(major=4, minor=6) as ctx:
        print(f"Rendering 8 comparison panels on {ctx.info.renderer}...")
        gl = GL46()
        renderer = CinematicRenderer(gl, cfg, city)
        try:
            for label, fx in stages:
                rgb = renderer.render_frame(frame_index=45, traffic=traffic, effects=fx)
                m = inspect_frame(rgb)
                print(f"  {label:50s} | mean_luma={m.mean_luma:5.1f} | bright_clip={m.pct_bright_clipped:4.2f}%")
                panels.append((label, rgb))
        finally:
            renderer.close()

    out_path = Path("output/examples/03_shaders_showcase.png")
    build_contact_sheet(panels, out_path, cols=2, tile_width=640)
    print(f"Saved shader showcase grid -> {out_path}")


if __name__ == "__main__":
    main()
