"""
Production configuration and render presets.

Defines the exact cinematic parameters from the full production (1920x816,
600 frames at 30 FPS, 4 samples per frame, ~969k triangles) alongside faster
presets for interactive experimentation and educational exploration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RenderConfig:
    """Complete configuration for a procedural city production run."""

    name: str
    width: int
    height: int
    fps: int
    num_frames: int
    samples_per_frame: int
    shadow_map_size: int
    tower_count: int
    bridge_count: int
    ship_count: int
    audio_sample_rate: int = 48_000
    seed: int = 42
    camera_speed: float = 21.0  # Virtual meters per second (420 m in 20 s)
    fov_y_deg: float = 48.0
    near_plane: float = 1.5
    far_plane: float = 4800.0
    crf: int = 18
    x264_preset: str = "medium"
    save_all_frames: bool = False
    save_keyframe_interval: int = 30
    output_dir: Path = Path("output")

    @property
    def duration_seconds(self) -> float:
        return self.num_frames / float(self.fps)

    @property
    def aspect_ratio(self) -> float:
        return self.width / float(self.height)


PRESETS: dict[str, RenderConfig] = {
    # Ultra-fast preset (~3-5 seconds end-to-end) for verifying everything works.
    "quick": RenderConfig(
        name="quick",
        width=960,
        height=408,  # Exact 2.35:1 anamorphic half-resolution of 1920x816
        fps=30,
        num_frames=60,  # 2 seconds
        samples_per_frame=2,
        shadow_map_size=1024,
        tower_count=900,
        bridge_count=160,
        ship_count=48,
        x264_preset="veryfast",
        save_keyframe_interval=15,
    ),
    # Mid-scale preview (~10-15 seconds) with rich geometry and 4x supersampling.
    "preview": RenderConfig(
        name="preview",
        width=1280,
        height=544,
        fps=30,
        num_frames=150,  # 5 seconds
        samples_per_frame=4,
        shadow_map_size=2048,
        tower_count=1800,
        bridge_count=320,
        ship_count=72,
        x264_preset="fast",
        save_keyframe_interval=30,
    ),
    # Full cinematic production matching the exact specification:
    # 1920x816, 600 frames @ 30 FPS (20s, 420m travel), 4 samples/frame, ~969k triangles.
    "production": RenderConfig(
        name="production",
        width=1920,
        height=816,
        fps=30,
        num_frames=600,  # 20 seconds -> camera_z travels 420 virtual meters
        samples_per_frame=4,
        shadow_map_size=2048,
        tower_count=2720,
        bridge_count=490,
        ship_count=96,
        x264_preset="medium",
        save_keyframe_interval=60,
    ),
}


def get_preset(name: str) -> RenderConfig:
    """Return a named RenderConfig preset."""
    if name not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset '{name}'. Choose from: {valid}")
    return PRESETS[name]
