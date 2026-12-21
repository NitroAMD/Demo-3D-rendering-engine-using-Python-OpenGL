"""
Pure NumPy 3D linear algebra utilities for OpenGL 4.6.

Convention
----------
- Right-handed coordinate system: +X right, +Y up, +Z toward viewer (camera
  flies along +Z or -Z depending on look target; here we follow the prompt's
  `camera_z = time * 21` and look ahead along +Z!).
- Matrices are constructed in standard mathematical row-major layout (`np.float32`,
  shape `(4, 4)`), and uploaded to OpenGL with `transpose=GL_TRUE` so GLSL's
  column-major `mat4 * vec4` multiplication matches `M @ v` in NumPy!
"""

from __future__ import annotations

import math
import numpy as np


def normalize(v: np.ndarray) -> np.ndarray:
    """Return unit-length vector (safe against zero-length vectors)."""
    v = np.asarray(v, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    if norm < 1e-8:
        return np.zeros_like(v, dtype=np.float32)
    return v / norm


def mat4_identity() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def mat4_translate(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 3] = x
    m[1, 3] = y
    m[2, 3] = z
    return m


def mat4_scale(sx: float, sy: float, sz: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = sx
    m[1, 1] = sy
    m[2, 2] = sz
    return m


def mat4_rotate_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c, -s, 0.0],
            [0.0, s, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def mat4_rotate_y(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [
            [c, 0.0, s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def mat4_rotate_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def mat4_perspective(
    fov_y_deg: float,
    aspect: float,
    near: float,
    far: float,
    jitter_ndc: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """
    Standard OpenGL perspective projection matrix (NDC depth in [-1, 1]).

    Optional `jitter_ndc` shifts the projection center by sub-pixel offsets for
    temporal supersampling / anti-aliasing across the 4 samples per frame.
    """
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[0, 2] = jitter_ndc[0]
    m[1, 2] = jitter_ndc[1]
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def mat4_ortho(
    left: float,
    right: float,
    bottom: float,
    top: float,
    near: float,
    far: float,
) -> np.ndarray:
    """Orthographic projection matrix used for directional sunlight shadow mapping."""
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


def mat4_look_at(
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray | None = None,
) -> np.ndarray:
    """Right-handed OpenGL LookAt view matrix."""
    eye_v = np.asarray(eye, dtype=np.float32)
    target_v = np.asarray(target, dtype=np.float32)
    up_v = np.array([0.0, 1.0, 0.0], dtype=np.float32) if up is None else np.asarray(up, dtype=np.float32)

    forward = normalize(target_v - eye_v)
    right = normalize(np.cross(forward, up_v))
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    true_up = np.cross(right, forward)

    m = np.eye(4, dtype=np.float32)
    m[0, 0:3] = right
    m[1, 0:3] = true_up
    m[2, 0:3] = -forward
    m[0, 3] = -float(np.dot(right, eye_v))
    m[1, 3] = -float(np.dot(true_up, eye_v))
    m[2, 3] = float(np.dot(forward, eye_v))
    return m


def mat4_from_position_forward_bank(
    position: np.ndarray,
    forward: np.ndarray,
    bank_rad: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    """
    Build a 4x4 model matrix for a spaceship flying along `forward` with a
    cinematic roll (`bank_rad`) around its local forward axis.

    Local ship coordinates: +Z is nose/forward, +Y is dorsal/up, +X is right wing.
    """
    fwd = normalize(forward)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = normalize(np.cross(world_up, fwd))
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    up = normalize(np.cross(fwd, right))

    # Apply banking roll around the local forward (+Z) axis
    c, s = math.cos(bank_rad), math.sin(bank_rad)
    banked_right = right * c + up * s
    banked_up = -right * s + up * c

    m = np.eye(4, dtype=np.float32)
    m[0:3, 0] = banked_right * scale
    m[0:3, 1] = banked_up * scale
    m[0:3, 2] = fwd * scale
    m[0:3, 3] = np.asarray(position, dtype=np.float32)
    return m
