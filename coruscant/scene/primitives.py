"""
Pure NumPy 3D primitive mesh generators.

Every mesh uses our standard 12-float interleaved vertex layout:
  [px, py, pz,  nx, ny, nz,  r, g, b,  metallic, roughness, material_tag]

Material tags (`material_tag` in vertex attribute 3.z):
  0.0 = Structural building wall (receives procedural illuminated window grid!)
  1.0 = Metal dome / trim / structural roof / observation deck (specular metal)
  2.0 = Emissive beacon / window strip / spaceship engine glow (HDR > 1.0 -> Bloom!)
  3.0 = Spaceship hull (glossy brushed titanium/alloy)
  4.0 = Skybridge deck & light rail (illuminated side rails)
"""

from __future__ import annotations

import math
import numpy as np


def pack_vertices(
    positions: np.ndarray,
    normals: np.ndarray,
    color: tuple[float, float, float],
    metallic: float,
    roughness: float,
    material_tag: float,
) -> np.ndarray:
    """Pack `(N, 3)` positions & normals + uniform material into `(N, 12)` float32."""
    n = positions.shape[0]
    out = np.empty((n, 12), dtype=np.float32)
    out[:, 0:3] = positions
    out[:, 3:6] = normals
    out[:, 6] = color[0]
    out[:, 7] = color[1]
    out[:, 8] = color[2]
    out[:, 9] = metallic
    out[:, 10] = roughness
    out[:, 11] = material_tag
    return out


def merge_meshes(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate a list of `(vertices, indices)` tuples into one indexed mesh."""
    if not parts:
        return np.zeros((0, 12), dtype=np.float32), np.zeros((0,), dtype=np.uint32)
    verts_list = []
    inds_list = []
    offset = 0
    for v, idx in parts:
        verts_list.append(v)
        inds_list.append(idx.astype(np.uint32) + np.uint32(offset))
        offset += v.shape[0]
    return np.concatenate(verts_list, axis=0), np.concatenate(inds_list, axis=0)


def make_unit_cylinder(segments: int = 16, cap_top: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Unit cylinder aligned along +Y: y in [0, 1], radius 1.
    Returns `(positions, normals, indices)` with smooth radial normals on sides
    and flat +Y normal on the top cap.
    """
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False, dtype=np.float32)
    ca = np.cos(angles)
    sa = np.sin(angles)

    # Side ring bottom (0..segments-1) and top (segments..2*segments-1)
    bot_pos = np.stack([ca, np.zeros_like(ca), sa], axis=1)
    top_pos = np.stack([ca, np.ones_like(ca), sa], axis=1)
    side_nrm = np.stack([ca, np.zeros_like(ca), sa], axis=1)

    positions = [bot_pos, top_pos]
    normals = [side_nrm, side_nrm]

    i = np.arange(segments, dtype=np.uint32)
    nxt = (i + 1) % segments
    # Counter-clockwise outward triangles
    t1 = np.stack([i, segments + i, segments + nxt], axis=1)
    t2 = np.stack([i, segments + nxt, nxt], axis=1)
    idx_parts = [t1.reshape(-1), t2.reshape(-1)]

    if cap_top:
        center_idx = 2 * segments
        ring_start = center_idx + 1
        cap_center = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
        cap_ring = top_pos.copy()
        cap_nrm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (segments + 1, 1))
        positions.extend([cap_center, cap_ring])
        normals.append(cap_nrm)
        ci = np.full(segments, center_idx, dtype=np.uint32)
        r0 = ring_start + i
        r1 = ring_start + nxt
        cap_tris = np.stack([ci, r1, r0], axis=1).reshape(-1)
        idx_parts.append(cap_tris)

    return (
        np.concatenate(positions, axis=0),
        np.concatenate(normals, axis=0),
        np.concatenate(idx_parts, axis=0),
    )


def make_unit_tapered_cylinder(
    segments: int = 16, top_scale: float = 0.75, cap_top: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frustum / tapered skyscraper cylinder: bottom radius 1.0, top radius `top_scale`, y in [0, 1]."""
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False, dtype=np.float32)
    ca = np.cos(angles)
    sa = np.sin(angles)

    bot_pos = np.stack([ca, np.zeros_like(ca), sa], axis=1)
    top_pos = np.stack([ca * top_scale, np.ones_like(ca), sa * top_scale], axis=1)

    # Sloped outward normal
    slope_y = 1.0 - top_scale
    n_len = math.sqrt(1.0 + slope_y * slope_y)
    side_nrm = np.stack([ca / n_len, np.full_like(ca, slope_y / n_len), sa / n_len], axis=1)

    positions = [bot_pos, top_pos]
    normals = [side_nrm, side_nrm]

    i = np.arange(segments, dtype=np.uint32)
    nxt = (i + 1) % segments
    t1 = np.stack([i, segments + i, segments + nxt], axis=1)
    t2 = np.stack([i, segments + nxt, nxt], axis=1)
    idx_parts = [t1.reshape(-1), t2.reshape(-1)]

    if cap_top:
        center_idx = 2 * segments
        ring_start = center_idx + 1
        positions.extend([np.array([[0.0, 1.0, 0.0]], dtype=np.float32), top_pos.copy()])
        normals.append(np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (segments + 1, 1)))
        ci = np.full(segments, center_idx, dtype=np.uint32)
        cap_tris = np.stack([ci, ring_start + nxt, ring_start + i], axis=1).reshape(-1)
        idx_parts.append(cap_tris)

    return (
        np.concatenate(positions, axis=0),
        np.concatenate(normals, axis=0),
        np.concatenate(idx_parts, axis=0),
    )


def make_unit_dome(segments: int = 16, rings: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Unit hemisphere dome: y in [0, 1], base radius 1.
    Used for Coruscant-style domed rooftops (Senate / temple cupolas).
    """
    verts = []
    # Rings from equator (phi=0) up to near apex
    phis = np.linspace(0.0, math.pi * 0.5, rings + 1, dtype=np.float32)[:-1]
    thetas = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False, dtype=np.float32)
    ct, st = np.cos(thetas), np.sin(thetas)

    for phi in phis:
        cp, sp = math.cos(float(phi)), math.sin(float(phi))
        ring = np.stack([cp * ct, np.full(segments, sp, dtype=np.float32), cp * st], axis=1)
        verts.append(ring)

    apex_idx = rings * segments
    verts.append(np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    pos = np.concatenate(verts, axis=0)
    nrm = pos.copy()  # On unit sphere, normal == position!

    idx_parts = []
    i = np.arange(segments, dtype=np.uint32)
    nxt = (i + 1) % segments
    for r in range(rings - 1):
        b0 = r * segments
        b1 = (r + 1) * segments
        t1 = np.stack([b0 + i, b1 + i, b1 + nxt], axis=1)
        t2 = np.stack([b0 + i, b1 + nxt, b0 + nxt], axis=1)
        idx_parts.extend([t1.reshape(-1), t2.reshape(-1)])

    # Top fan to apex
    top_base = (rings - 1) * segments
    apex_arr = np.full(segments, apex_idx, dtype=np.uint32)
    fan = np.stack([top_base + i, apex_arr, top_base + nxt], axis=1).reshape(-1)
    idx_parts.append(fan)

    return pos, nrm, np.concatenate(idx_parts, axis=0)


def make_unit_box() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit box centered in X/Z ([-0.5, 0.5]) and y in [0, 1] with crisp per-face normals."""
    faces = [
        # (normal, 4 CCW corners)
        ((0, 0, 1), [(-0.5, 0, 0.5), (0.5, 0, 0.5), (0.5, 1, 0.5), (-0.5, 1, 0.5)]),
        ((0, 0, -1), [(0.5, 0, -0.5), (-0.5, 0, -0.5), (-0.5, 1, -0.5), (0.5, 1, -0.5)]),
        ((1, 0, 0), [(0.5, 0, 0.5), (0.5, 0, -0.5), (0.5, 1, -0.5), (0.5, 1, 0.5)]),
        ((-1, 0, 0), [(-0.5, 0, -0.5), (-0.5, 0, 0.5), (-0.5, 1, 0.5), (-0.5, 1, -0.5)]),
        ((0, 1, 0), [(-0.5, 1, 0.5), (0.5, 1, 0.5), (0.5, 1, -0.5), (-0.5, 1, -0.5)]),
        ((0, -1, 0), [(-0.5, 0, -0.5), (0.5, 0, -0.5), (0.5, 0, 0.5), (-0.5, 0, 0.5)]),
    ]
    pos_list, nrm_list, idx_list = [], [], []
    for fi, (n, corners) in enumerate(faces):
        pos_list.append(np.array(corners, dtype=np.float32))
        nrm_list.append(np.tile(np.array(n, dtype=np.float32), (4, 1)))
        b = fi * 4
        idx_list.append(np.array([b, b + 1, b + 2, b, b + 2, b + 3], dtype=np.uint32))
    return (
        np.concatenate(pos_list, axis=0),
        np.concatenate(nrm_list, axis=0),
        np.concatenate(idx_list, axis=0),
    )


def _transform_part(
    pos: np.ndarray,
    nrm: np.ndarray,
    idx: np.ndarray,
    scale: tuple[float, float, float],
    translate: tuple[float, float, float],
    color: tuple[float, float, float],
    metallic: float,
    roughness: float,
    material_tag: float,
) -> tuple[np.ndarray, np.ndarray]:
    sx, sy, sz = scale
    tx, ty, tz = translate
    p = pos * np.array([sx, sy, sz], dtype=np.float32) + np.array([tx, ty, tz], dtype=np.float32)
    # Inverse-transpose normal scaling
    inv_s = np.array([1.0 / max(abs(sx), 1e-5), 1.0 / max(abs(sy), 1e-5), 1.0 / max(abs(sz), 1e-5)], dtype=np.float32)
    n = nrm * inv_s
    n_len = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(n_len, 1e-6)
    return pack_vertices(p, n, color, metallic, roughness, material_tag), idx.copy()


def build_spaceship_mesh(
    hull_color: tuple[float, float, float] = (0.72, 0.76, 0.82),
    engine_color: tuple[float, float, float] = (0.25, 0.85, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a sleek procedural sci-fi speeder/cruiser mesh oriented with nose at +Z
    and glowing HDR thruster engines at -Z!

    Components:
      - Tapered fuselage body (brushed metallic hull)
      - Swept delta wings + dorsal stabilizer fin
      - Cockpit canopy (dark glossy reflective glass)
      - Twin glowing HDR ion engine nozzles + forward headlight strip (material_tag = 2.0)
    """
    box_p, box_n, box_i = make_unit_box()
    cyl_p, cyl_n, cyl_i = make_unit_tapered_cylinder(segments=12, top_scale=0.25, cap_top=True)
    # Rotate cylinder from +Y to +Z (nose forward)
    cyl_p_z = np.stack([cyl_p[:, 0], cyl_p[:, 2], cyl_p[:, 1]], axis=1)
    cyl_n_z = np.stack([cyl_n[:, 0], cyl_n[:, 2], cyl_n[:, 1]], axis=1)
    # Flip winding after coordinate swap
    cyl_i_z = cyl_i.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)

    parts: list[tuple[np.ndarray, np.ndarray]] = []

    # Forward fuselage cone (+Z)
    parts.append(
        _transform_part(cyl_p_z, cyl_n_z, cyl_i_z, (1.6, 0.9, 6.5), (0.0, 0.0, 0.5), hull_color, 0.85, 0.24, 3.0)
    )
    # Main mid-body hull
    parts.append(
        _transform_part(box_p, box_n, box_i, (2.6, 1.25, 4.8), (0.0, -0.6, -1.6), hull_color, 0.82, 0.28, 3.0)
    )
    # Swept wing plane
    wing_col = (hull_color[0] * 0.85, hull_color[1] * 0.88, hull_color[2] * 0.92)
    parts.append(
        _transform_part(box_p, box_n, box_i, (8.2, 0.28, 2.4), (0.0, -0.15, -1.9), wing_col, 0.88, 0.22, 3.0)
    )
    # Wingtip pods
    for side in (-1.0, 1.0):
        parts.append(
            _transform_part(box_p, box_n, box_i, (0.55, 0.55, 3.2), (side * 4.1, -0.25, -1.8), wing_col, 0.9, 0.2, 3.0)
        )
    # Dorsal fin
    parts.append(
        _transform_part(box_p, box_n, box_i, (0.22, 1.4, 2.2), (0.0, 0.55, -2.5), wing_col, 0.85, 0.25, 3.0)
    )
    # Glossy dark cockpit canopy
    parts.append(
        _transform_part(box_p, box_n, box_i, (1.35, 0.65, 2.5), (0.0, 0.45, 0.4), (0.08, 0.14, 0.22), 0.95, 0.08, 1.0)
    )

    # Twin HDR glowing ion thrusters at rear (-Z) -> triggers Bloom shader!
    for side in (-0.85, 0.85):
        parts.append(
            _transform_part(
                box_p, box_n, box_i, (0.72, 0.58, 1.15), (side, -0.25, -4.15), engine_color, 0.0, 0.2, 2.0
            )
        )
    # Forward navigation headlight bar (warm white HDR)
    parts.append(
        _transform_part(
            box_p, box_n, box_i, (1.1, 0.18, 0.35), (0.0, -0.05, 6.2), (1.0, 0.94, 0.80), 0.0, 0.2, 2.0
        )
    )

    return merge_meshes(parts)
