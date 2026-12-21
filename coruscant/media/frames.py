"""
Frame saving and visual/numeric inspection powered by Pillow (PIL).

Used during production to:
  - Save individual rendered keyframes as lossless PNGs
  - Inspect exposure, dynamic range, shadow/highlight clipping, and color balance
  - Assemble multi-frame contact sheets and A/B shader comparison grids
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class FrameMetrics:
    width: int
    height: int
    mean_luma: float
    min_luma: float
    max_luma: float
    pct_dark_clipped: float  # % pixels with luma < 4
    pct_bright_clipped: float  # % pixels with luma > 250
    mean_rgb: tuple[float, float, float]


def save_frame_png(rgb_frame: np.ndarray, path: Path) -> Path:
    """Save an `(H, W, 3)` `uint8` RGB NumPy array as a PNG via Pillow."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgb_frame, mode="RGB")
    img.save(path, format="PNG")
    return path


def inspect_frame(rgb_frame: np.ndarray) -> FrameMetrics:
    """Compute Rec.709 luminance & exposure health metrics on an RGB24 frame."""
    h, w, _ = rgb_frame.shape
    f = rgb_frame.astype(np.float32)
    luma = 0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2]
    total = float(h * w)
    return FrameMetrics(
        width=int(w),
        height=int(h),
        mean_luma=float(np.mean(luma)),
        min_luma=float(np.min(luma)),
        max_luma=float(np.max(luma)),
        pct_dark_clipped=float(np.sum(luma < 4.0) / total * 100.0),
        pct_bright_clipped=float(np.sum(luma > 250.0) / total * 100.0),
        mean_rgb=(float(np.mean(f[:, :, 0])), float(np.mean(f[:, :, 1])), float(np.mean(f[:, :, 2]))),
    )


def build_contact_sheet(
    labeled_frames: list[tuple[str, np.ndarray]],
    output_path: Path,
    cols: int = 2,
    tile_width: int = 640,
    padding: int = 12,
    label_height: int = 28,
) -> Path:
    """
    Create an annotated grid image (contact sheet or shader A/B comparison)
    using Pillow!
    """
    if not labeled_frames:
        raise ValueError("labeled_frames must not be empty")

    sample_h, sample_w, _ = labeled_frames[0][1].shape
    tile_height = int(round(tile_width * (sample_h / float(sample_w))))
    rows = (len(labeled_frames) + cols - 1) // cols

    sheet_w = cols * tile_width + (cols + 1) * padding
    sheet_h = rows * (tile_height + label_height) + (rows + 1) * padding
    canvas = Image.new("RGB", (sheet_w, sheet_h), color=(14, 16, 22))
    draw = ImageDraw.Draw(canvas)

    for idx, (label, rgb) in enumerate(labeled_frames):
        r, c = divmod(idx, cols)
        x = padding + c * (tile_width + padding)
        y = padding + r * (tile_height + label_height + padding)

        tile = Image.fromarray(rgb, mode="RGB").resize((tile_width, tile_height), Image.Resampling.LANCZOS)
        canvas.paste(tile, (x, y + label_height))

        # Label bar above each tile
        draw.rectangle([x, y, x + tile_width - 1, y + label_height - 1], fill=(26, 30, 42))
        draw.text((x + 8, y + 7), label, fill=(235, 240, 250))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path
