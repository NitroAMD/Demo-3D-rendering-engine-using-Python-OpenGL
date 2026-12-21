"""
Example 02: Procedural Megacity Generation (~969,000 Triangles!)
================================================================

Shows BOTH:
  1. The simplified architectural rule loop from the tutorial:
         for i in range(3000): create_tower(x, z, height, radius)
  2. The full vectorized NumPy Coruscant generator with all 6 architectural
     features: cylindrical skyscrapers, domed rooftops, communication antennas,
     illuminated windows, observation platforms, and connecting skybridges!
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coruscant.config import get_preset
from coruscant.scene import generate_city


def simplified_demo() -> None:
    """Minimal conceptual example of procedural tower rules."""
    rng = random.Random(42)
    towers = []
    for _ in range(3000):
        x = rng.uniform(-3000, 3000)
        z = rng.uniform(0, 6000)
        height = rng.uniform(50, 500)
        radius = rng.uniform(15, 60)
        towers.append((x, z, height, radius))
    avg_h = sum(t[2] for t in towers) / len(towers)
    print(f"[Conceptual Loop] Generated {len(towers):,} tower blueprints (avg height: {avg_h:.1f} m)")


def main() -> None:
    print("=== Example 02: Procedural City Generation ===")
    simplified_demo()

    cfg = get_preset("production")
    t0 = time.perf_counter()
    city = generate_city(tower_count=cfg.tower_count, bridge_count=cfg.bridge_count, seed=cfg.seed)
    elapsed = time.perf_counter() - t0
    s = city.stats

    print(f"\n[Full Production Megacity] Built in {elapsed:.2f}s using vectorized NumPy:")
    print(f"  Total Skyscrapers       : {s.tower_count:,}")
    print(f"  Cylindrical Skyscrapers : {s.cylindrical_towers:,}")
    print(f"  Domed Rooftops          : {s.domed_rooftops:,}")
    print(f"  Communication Antennas  : {s.communication_antennas:,}")
    print(f"  Observation Platforms   : {s.observation_platforms:,}")
    print(f"  Connecting Skybridges   : {s.connecting_bridges:,}")
    print(f"  Total Vertices          : {s.vertex_count:,}")
    print(f"  Total 3D Triangles      : {s.triangle_count:,}")
    vram_mb = (city.vertices.nbytes + city.indices.nbytes) / (1024 * 1024)
    print(f"  GPU Buffer Footprint    : {vram_mb:.1f} MB (VBO + EBO)")


if __name__ == "__main__":
    main()
