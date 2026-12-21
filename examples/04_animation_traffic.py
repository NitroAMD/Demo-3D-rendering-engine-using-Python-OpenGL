"""
Example 04: Mathematical Camera Motion & Multi-Altitude Spaceship Traffic
=========================================================================

Demonstrates how every frame's motion is computed purely from math:
  - Camera forward travel: `camera_z = time * 21` (420 virtual meters in 20s)
  - Six elevated traffic lanes moving in opposite directions at distinct altitudes
  - Analytic banking angles derived from each ship's lateral acceleration
  - Closest camera flybys & radial velocities (which drive the Doppler synth!)
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coruscant.scene import TrafficSystem, evaluate_camera


def main() -> None:
    print("=== Example 04: Camera & Multi-Altitude Traffic Kinematics ===")
    fps = 30
    num_frames = 600
    duration_s = num_frames / float(fps)
    traffic = TrafficSystem(ship_count=96, seed=42, duration_s=duration_s)

    cam_start = evaluate_camera(0.0, speed=21.0)
    cam_end = evaluate_camera(duration_s, speed=21.0)
    print(f"Camera start (t=0.0s)  : pos=({cam_start.position[0]:+.1f}, {cam_start.position[1]:.1f}, {cam_start.position[2]:.1f}) m")
    print(f"Camera end   (t=20.0s) : pos=({cam_end.position[0]:+.1f}, {cam_end.position[1]:.1f}, {cam_end.position[2]:.1f}) m")
    print(f"Total Z distance       : {cam_end.position[2] - cam_start.position[2]:.1f} virtual meters\n")

    print("Traffic Lane Architecture:")
    for idx, (y, x, direction, (vmin, vmax)) in enumerate(traffic.LANES):
        dir_str = "+Z (overtaking)" if direction > 0 else "-Z (oncoming)  "
        print(f"  Lane {idx}: altitude={y:5.1f} m | x={x:+5.1f} m | {dir_str} | speed={vmin:.0f}-{vmax:.0f} m/s")

    # Find the 5 most dramatic close flybys across the 20-second flight
    ts = np.linspace(0.0, duration_s, 200)
    flybys = []
    for spec in traffic.specs:
        best_d = 1e9
        best_t = 0.0
        best_bank_deg = 0.0
        for t in ts:
            c = evaluate_camera(float(t))
            s = traffic.evaluate_ship(spec, float(t))
            d = float(np.linalg.norm(s.position - c.position))
            if d < best_d:
                best_d = d
                best_t = float(t)
                best_bank_deg = math.degrees(s.bank_rad)
        flybys.append((best_d, best_t, spec.ship_id, spec.lane_index, spec.speed_z, best_bank_deg))

    flybys.sort(key=lambda x: x[0])
    print("\nTop 5 Closest Spaceship Flybys:")
    for dist, t_hit, sid, lane, vz, bank_deg in flybys[:5]:
        print(
            f"  Ship #{sid:02d} (Lane {lane}) at t={t_hit:5.2f}s: "
            f"dist={dist:5.1f} m | speed_z={vz:+6.1f} m/s | bank={bank_deg:+5.1f} deg"
        )


if __name__ == "__main__":
    main()
