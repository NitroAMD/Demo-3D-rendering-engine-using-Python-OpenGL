"""
Mathematical animation system for the camera and multi-altitude spaceship traffic.

Key principles from the production:
  - Camera forward movement is `camera_z = time * 21.0` (420 virtual meters over 20s).
  - Spaceships follow deterministic parametric trajectories across multiple
    altitude lanes, with individually varied speeds, sinusoidal overtaking maneuvers,
    physically inspired **banking angles** (roll proportional to lateral curvature),
    and HDR engine colors.
  - Because every trajectory is a pure function of `t` (time in seconds), BOTH
    the 3D renderer (including 4 temporal sub-samples per frame!) AND the NumPy
    procedural audio synthesizer (Doppler shift + stereo panning!) query the EXACT
    same ship positions and velocities at any instant `t`!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from coruscant.math3d import mat4_from_position_forward_bank, normalize


@dataclass(frozen=True)
class CameraState:
    position: np.ndarray  # (3,) float32
    target: np.ndarray  # (3,) float32
    up: np.ndarray  # (3,) float32
    velocity: np.ndarray  # (3,) float32
    forward: np.ndarray  # (3,) float32
    right: np.ndarray  # (3,) float32


@dataclass(frozen=True)
class ShipSpec:
    """Static parameters defining one spaceship's lane and flight profile."""

    ship_id: int
    lane_index: int
    base_x: float
    base_y: float
    start_z: float
    speed_z: float  # Positive = flying with camera (+Z), Negative = oncoming (-Z)
    weave_amp_x: float
    weave_freq_x: float
    weave_phase_x: float
    bob_amp_y: float
    bob_freq_y: float
    bob_phase_y: float
    scale: float
    engine_pitch_hz: float  # Base acoustic frequency for NumPy Doppler synth!
    engine_color_idx: int  # 0 = ion cyan, 1 = plasma amber, 2 = crimson-orange


@dataclass(frozen=True)
class ShipState:
    spec: ShipSpec
    position: np.ndarray  # (3,) float32
    velocity: np.ndarray  # (3,) float32
    forward: np.ndarray  # (3,) float32
    bank_rad: float
    model_matrix: np.ndarray  # (4, 4) float32


def evaluate_camera(t: float, speed: float = 21.0) -> CameraState:
    """
    Evaluate the cinematic camera at time `t` seconds.

    Core equation: `camera_z = t * 21.0` -> after 20s, 420 virtual meters traveled!
    Added subtle lateral drift, gentle altitude breathing, and a slight cinematic
    roll so the fly-through feels like an aerial camera rig gliding down the canyon.
    """
    cam_z = t * speed
    cam_x = 16.0 * math.sin(t * 0.24) + 5.0 * math.cos(t * 0.51)
    cam_y = 228.0 + 18.0 * math.sin(t * 0.19 + 0.4)

    # Analytic velocity dP/dt (used by the audio Doppler synthesizer!)
    vx = 16.0 * 0.24 * math.cos(t * 0.24) - 5.0 * 0.51 * math.sin(t * 0.51)
    vy = 18.0 * 0.19 * math.cos(t * 0.19 + 0.4)
    vz = speed

    # Look ~260 m ahead across the domed skyline and elevated skybridges
    look_x = 26.0 * math.sin((t + 2.0) * 0.24)
    look_y = 205.0 + 12.0 * math.sin((t + 2.2) * 0.19 + 0.4)
    look_z = cam_z + 260.0

    pos = np.array([cam_x, cam_y, cam_z], dtype=np.float32)
    target = np.array([look_x, look_y, look_z], dtype=np.float32)
    vel = np.array([vx, vy, vz], dtype=np.float32)

    fwd = normalize(target - pos)
    # Subtle camera banking proportional to lateral sway
    roll = -0.045 * math.cos(t * 0.24)
    world_up = np.array([math.sin(roll), math.cos(roll), 0.0], dtype=np.float32)
    right = normalize(np.cross(fwd, world_up))
    up = normalize(np.cross(right, fwd))

    return CameraState(position=pos, target=target, up=up, velocity=vel, forward=fwd, right=right)


class TrafficSystem:
    """
    Multi-altitude sci-fi traffic lanes with banking spaceships.

    Six elevated traffic strata flank the central flight canyon:
      - Low commuter lanes     (y ≈ 85 m,  112 m)
      - Mid express lanes      (y ≈ 142 m, 170 m)
      - High cruiser skyways   (y ≈ 205 m, 245 m)
    Alternating lanes travel in +Z (overtaking) and -Z (oncoming flybys) to
    create dramatic visual parallax and sweeping stereo Doppler whooshes!
    """

    # (altitude_y, lateral_x, direction_sign, speed_range_mps)
    LANES: tuple[tuple[float, float, float, tuple[float, float]], ...] = (
        (158.0, -52.0, +1.0, (55.0, 95.0)),
        (184.0, +46.0, -1.0, (70.0, 125.0)),
        (206.0, -28.0, -1.0, (85.0, 145.0)),
        (224.0, +30.0, +1.0, (68.0, 118.0)),
        (248.0, -54.0, +1.0, (75.0, 130.0)),
        (272.0, +52.0, -1.0, (90.0, 155.0)),
    )

    def __init__(self, ship_count: int = 96, seed: int = 42, duration_s: float = 20.0) -> None:
        self.ship_count = int(ship_count)
        self.duration_s = float(duration_s)
        rng = np.random.default_rng(seed + 1337)
        self.specs: list[ShipSpec] = []

        for idx in range(ship_count):
            lane_idx = idx % len(self.LANES)
            lane_y, lane_x, direction, (vmin, vmax) = self.LANES[lane_idx]
            speed = float(rng.uniform(vmin, vmax)) * direction

            # Distribute start_z so traffic streams steadily past the camera across [0, duration_s]
            # Camera travels z in [0, 21 * duration_s].
            # Oncoming ships (speed < 0) start far ahead (+Z) and sweep past the camera!
            # Overtaking ships (speed > 0) start behind/near the camera and pull ahead!
            if direction < 0.0:
                start_z = float(rng.uniform(120.0, 2200.0 + abs(speed) * duration_s * 0.7))
            else:
                start_z = float(rng.uniform(-450.0, 1100.0))

            self.specs.append(
                ShipSpec(
                    ship_id=idx,
                    lane_index=lane_idx,
                    base_x=lane_x + float(rng.uniform(-16.0, 16.0)),
                    base_y=lane_y + float(rng.uniform(-9.0, 9.0)),
                    start_z=start_z,
                    speed_z=speed,
                    weave_amp_x=float(rng.uniform(4.0, 15.0)),
                    weave_freq_x=float(rng.uniform(0.35, 0.95)),
                    weave_phase_x=float(rng.uniform(0.0, 2.0 * math.pi)),
                    bob_amp_y=float(rng.uniform(1.5, 5.5)),
                    bob_freq_y=float(rng.uniform(0.4, 1.0)),
                    bob_phase_y=float(rng.uniform(0.0, 2.0 * math.pi)),
                    scale=float(rng.uniform(1.45, 2.55)),
                    engine_pitch_hz=float(rng.uniform(72.0, 185.0)),
                    engine_color_idx=idx % 3,
                )
            )

    def evaluate_ship(self, spec: ShipSpec, t: float) -> ShipState:
        """Compute exact position, analytic velocity, banking angle, and model matrix at time `t`."""
        wx = spec.weave_freq_x
        wy = spec.bob_freq_y
        phx = wx * t + spec.weave_phase_x
        phy = wy * t + spec.bob_phase_y

        x = spec.base_x + spec.weave_amp_x * math.sin(phx)
        y = spec.base_y + spec.bob_amp_y * math.sin(phy)
        z = spec.start_z + spec.speed_z * t

        # Analytic velocity (1st derivative)
        vx = spec.weave_amp_x * wx * math.cos(phx)
        vy = spec.bob_amp_y * wy * math.cos(phy)
        vz = spec.speed_z

        # Analytic lateral acceleration (2nd derivative) -> banking roll!
        ax = -spec.weave_amp_x * (wx * wx) * math.sin(phx)
        # Bank into the turn: sign depends on travel direction along Z
        dir_sign = 1.0 if vz >= 0.0 else -1.0
        bank_rad = float(np.clip(dir_sign * ax * 0.065, -0.62, 0.62))

        pos = np.array([x, y, z], dtype=np.float32)
        vel = np.array([vx, vy, vz], dtype=np.float32)
        fwd = normalize(vel)
        model = mat4_from_position_forward_bank(pos, fwd, bank_rad=bank_rad, scale=spec.scale)
        return ShipState(spec=spec, position=pos, velocity=vel, forward=fwd, bank_rad=bank_rad, model_matrix=model)

    def evaluate_all(self, t: float) -> list[ShipState]:
        return [self.evaluate_ship(spec, t) for spec in self.specs]
