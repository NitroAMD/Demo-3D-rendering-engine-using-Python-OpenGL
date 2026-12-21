"""
Example 05: Pure NumPy Procedural Soundtrack Synthesis
======================================================

Generates every audio layer purely from mathematical equations (zero downloaded
samples or loops) and saves each stem to `output/examples/audio/`:
  1. `01_wind.wav`           - High-altitude atmospheric canyon wind
  2. `02_orchestral.wav`     - Synthesized sci-fi orchestral chord progression
  3. `03_engines_doppler.wav`- Oscillators + filtered noise + 3D Doppler + stereo pan
  4. `04_mix_dry.wav`        - Combined dry mix before reverberation
  5. `05_mix_final_reverb.wav` - Final mastered mix with Schroeder artificial reverb
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coruscant.audio import save_wav, synthesize_soundtrack
from coruscant.scene import TrafficSystem


def main() -> None:
    print("=== Example 05: Pure NumPy Procedural Audio Synthesis ===")
    duration_s = 10.0
    sample_rate = 48_000
    traffic = TrafficSystem(ship_count=72, seed=42, duration_s=duration_s)

    t0 = time.perf_counter()
    layers = synthesize_soundtrack(
        duration_s=duration_s,
        sample_rate=sample_rate,
        traffic=traffic,
        camera_speed=21.0,
        seed=42,
    )
    elapsed = time.perf_counter() - t0
    print(f"Synthesized {duration_s:.1f}s @ {sample_rate} Hz stereo in {elapsed:.2f}s!\n")

    out_dir = Path("output/examples/audio")
    stems = [
        ("01_wind.wav", layers.wind),
        ("02_orchestral.wav", layers.chords),
        ("03_engines_doppler.wav", layers.engines_dry),
        ("04_mix_dry.wav", layers.mix_dry),
        ("05_mix_final_reverb.wav", layers.mix_final),
    ]
    for name, buf in stems:
        p = save_wav(out_dir / name, buf, sample_rate)
        rms = float(np.sqrt(np.mean(buf ** 2)))
        peak = float(np.max(np.abs(buf)))
        print(f"  Saved {p} | RMS={rms:.3f} | Peak={peak:.3f}")


if __name__ == "__main__":
    main()
