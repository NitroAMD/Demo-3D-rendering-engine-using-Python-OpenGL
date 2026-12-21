"""
Procedural sci-fi megacity generator ("Coruscant" ecumenopolis).

Architectural features generated purely from code (no Blender, no 3D models):
  1. Cylindrical skyscrapers & tapered/stepped megatowers
  2. Domed rooftops (Senate / temple cupolas)
  3. Communication antennas & warning beacons
  4. Illuminated windows (procedural facade bands + emissive strips)
  5. Observation platforms (cantilevered circular/polygonal landing decks)
  6. Connecting skybridges spanning between neighboring towers

Performance note:
Rather than appending one vertex at a time in Python loops, we construct
reusable unit templates (cylinders, domes, boxes) in NumPy and apply vectorized
affine transforms per feature batch. Generating ~969,000 triangles takes ~1 second!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from coruscant.scene.primitives import (
    make_unit_box,
    make_unit_cylinder,
    make_unit_dome,
    make_unit_tapered_cylinder,
)


@dataclass(frozen=True)
class CityStats:
    """Breakdown of procedural architectural geometry."""

    tower_count: int
    cylindrical_towers: int
    domed_rooftops: int
    communication_antennas: int
    observation_platforms: int
    connecting_bridges: int
    vertex_count: int
    triangle_count: int


@dataclass
class CityData:
    """Complete procedural city mesh + statistics + tower layout metadata."""

    vertices: np.ndarray  # (V, 12) float32
    indices: np.ndarray  # (I,) uint32
    stats: CityStats
    tower_centers: np.ndarray  # (N, 4): [x, z, height, radius]


class _MeshBatchBuilder:
    """
    Fast vectorized batch builder that stamps a unit template `(pos, nrm, idx)`
    across `K` instances in one NumPy broadcast operation!
    """

    def __init__(self) -> None:
        self._verts: list[np.ndarray] = []
        self._inds: list[np.ndarray] = []
        self._vertex_offset = 0

    def add_batch(
        self,
        tmpl_pos: np.ndarray,
        tmpl_nrm: np.ndarray,
        tmpl_idx: np.ndarray,
        translations: np.ndarray,  # (K, 3)
        scales: np.ndarray,  # (K, 3)
        colors: np.ndarray,  # (K, 3)
        metallic: np.ndarray | float,
        roughness: np.ndarray | float,
        material_tag: float,
        yaw_angles: np.ndarray | None = None,  # optional (K,) Y-rotation in radians
    ) -> None:
        k = int(translations.shape[0])
        if k == 0:
            return
        v_per = int(tmpl_pos.shape[0])

        # Broadcast scale: (K, V, 3)
        p = tmpl_pos[None, :, :] * scales[:, None, :]
        inv_s = 1.0 / np.maximum(np.abs(scales), 1e-5)
        n = tmpl_nrm[None, :, :] * inv_s[:, None, :]

        if yaw_angles is not None:
            ca = np.cos(yaw_angles).astype(np.float32)[:, None]
            sa = np.sin(yaw_angles).astype(np.float32)[:, None]
            px = p[:, :, 0] * ca + p[:, :, 2] * sa
            pz = -p[:, :, 0] * sa + p[:, :, 2] * ca
            p[:, :, 0] = px
            p[:, :, 2] = pz
            nx = n[:, :, 0] * ca + n[:, :, 2] * sa
            nz = -n[:, :, 0] * sa + n[:, :, 2] * ca
            n[:, :, 0] = nx
            n[:, :, 2] = nz

        n_norm = np.linalg.norm(n, axis=2, keepdims=True)
        n = n / np.maximum(n_norm, 1e-6)

        p += translations[:, None, :]

        out = np.empty((k, v_per, 12), dtype=np.float32)
        out[:, :, 0:3] = p
        out[:, :, 3:6] = n
        out[:, :, 6:9] = colors[:, None, :]
        if np.ndim(metallic) == 0:
            out[:, :, 9] = float(metallic)
        else:
            out[:, :, 9] = np.asarray(metallic, dtype=np.float32)[:, None]
        if np.ndim(roughness) == 0:
            out[:, :, 10] = float(roughness)
        else:
            out[:, :, 10] = np.asarray(roughness, dtype=np.float32)[:, None]
        out[:, :, 11] = float(material_tag)

        # Indices: (K, I_per)
        offsets = (np.arange(k, dtype=np.uint32) * np.uint32(v_per) + np.uint32(self._vertex_offset))[:, None]
        inds = tmpl_idx[None, :].astype(np.uint32) + offsets

        self._verts.append(out.reshape(-1, 12))
        self._inds.append(inds.reshape(-1))
        self._vertex_offset += k * v_per

    def build(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._verts:
            return np.zeros((0, 12), dtype=np.float32), np.zeros((0,), dtype=np.uint32)
        return np.concatenate(self._verts, axis=0), np.concatenate(self._inds, axis=0)


def generate_city(
    tower_count: int = 2650,
    bridge_count: int = 480,
    seed: int = 42,
) -> CityData:
    """
    Generate the procedural Coruscant megacity.

    Spatial layout
    --------------
    - X in [-2400, 2400], Z in [-250, 3800]
    - Central grand canyon corridor around X in [-95, +95] is kept clear for the
      camera flight path (`camera_z = time * 21`) and multi-altitude sky traffic!
    - Towering hero megastructures flank the boulevard (|X| in [105, 420]) to
      frame the dramatic horizon and cast deep diagonal shadows across the canyon.

    Triangle budget calibration
    ---------------------------
    With `tower_count=2650` and `bridge_count=480` (the `production` preset),
    the generated city contains ~969,000 triangles of pure procedural geometry.
    """
    rng = np.random.default_rng(seed)
    builder = _MeshBatchBuilder()

    # ------------------------------------------------------------------
    # 1. Sample tower positions, heights, and radii with avenue clearance
    # ------------------------------------------------------------------
    xs = np.empty(tower_count, dtype=np.float32)
    zs = np.empty(tower_count, dtype=np.float32)
    heights = np.empty(tower_count, dtype=np.float32)
    radii = np.empty(tower_count, dtype=np.float32)

    # First 18% are dramatic hero towers lining the central flight corridor
    # Varied heights (145..410m) keep domed rooftops, antennas & skybridges in full view!
    n_hero = int(tower_count * 0.18)
    side_hero = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n_hero)
    xs[:n_hero] = side_hero * rng.uniform(118.0, 440.0, size=n_hero).astype(np.float32)
    zs[:n_hero] = rng.uniform(-120.0, 2400.0, size=n_hero).astype(np.float32)
    heights[:n_hero] = rng.uniform(145.0, 410.0, size=n_hero).astype(np.float32)
    radii[:n_hero] = rng.uniform(22.0, 56.0, size=n_hero).astype(np.float32)

    # Remaining 82% fill the vast urban sprawl stretching to the hazy horizon
    n_sprawl = tower_count - n_hero
    raw_x = rng.uniform(-2400.0, 2400.0, size=n_sprawl).astype(np.float32)
    # Push any tower inside the central flight corridor outside |X| >= 115
    in_corridor = np.abs(raw_x) < 115.0
    raw_x[in_corridor] = np.where(raw_x[in_corridor] >= 0.0, 115.0, -115.0) + rng.uniform(
        0.0, 180.0, size=int(np.sum(in_corridor))
    ).astype(np.float32) * np.where(raw_x[in_corridor] >= 0.0, 1.0, -1.0)
    xs[n_hero:] = raw_x
    zs[n_hero:] = rng.uniform(-250.0, 3800.0, size=n_sprawl).astype(np.float32)

    # Heights taper slightly with extreme lateral distance, creating a rich skyline silhouette
    dist_factor = np.clip(1.15 - np.abs(raw_x) / 3600.0, 0.45, 1.15)
    heights[n_hero:] = (rng.uniform(75.0, 480.0, size=n_sprawl) * dist_factor).astype(np.float32)
    radii[n_hero:] = rng.uniform(16.0, 56.0, size=n_sprawl).astype(np.float32)

    # Architectural palette: warm durasteel, cool titanium, brushed bronze, dark slate
    palette = np.array(
        [
            [0.34, 0.37, 0.42],  # Cool durasteel
            [0.44, 0.41, 0.39],  # Warm sandstone-alloy
            [0.28, 0.31, 0.36],  # Dark gunmetal
            [0.50, 0.47, 0.44],  # Sunlit silver-bronze
            [0.38, 0.40, 0.45],  # Brushed titanium
        ],
        dtype=np.float32,
    )
    pal_idx = rng.integers(0, len(palette), size=tower_count)
    base_colors = palette[pal_idx] * rng.uniform(0.84, 1.16, size=(tower_count, 1)).astype(np.float32)
    base_colors = np.clip(base_colors, 0.12, 0.78)
    base_metallic = rng.uniform(0.35, 0.80, size=tower_count).astype(np.float32)
    base_roughness = rng.uniform(0.24, 0.58, size=tower_count).astype(np.float32)

    # Split archetypes:
    #   62% cylindrical / tapered cylindrical skyscrapers
    #   38% octagonal / stepped monumental block towers
    archetype = rng.random(tower_count)
    cyl_mask = archetype < 0.62
    box_mask = ~cyl_mask

    # Unit primitive templates (calibrated for ~969k triangles at tower_count=2650)
    cyl24 = make_unit_cylinder(segments=24, cap_top=True)  # 72 tris
    taper20 = make_unit_tapered_cylinder(segments=20, top_scale=0.72, cap_top=True)  # 60 tris
    cyl16 = make_unit_cylinder(segments=16, cap_top=True)  # 48 tris
    cyl10 = make_unit_cylinder(segments=10, cap_top=True)  # 30 tris
    cyl8 = make_unit_cylinder(segments=8, cap_top=True)  # 24 tris
    dome_tmpl = make_unit_dome(segments=18, rings=6)  # 198 tris
    box_tmpl = make_unit_box()  # 12 tris

    # ------------------------------------------------------------------
    # 2. Cylindrical Skyscrapers (multi-tier stepped shafts + light collars)
    # ------------------------------------------------------------------
    c_idx = np.nonzero(cyl_mask)[0]
    cx, cz, ch, cr = xs[c_idx], zs[c_idx], heights[c_idx], radii[c_idx]
    ccol, cmet, crgh = base_colors[c_idx], base_metallic[c_idx], base_roughness[c_idx]

    # Lower pedestal / plinth (0 -> 0.28 H)
    builder.add_batch(
        *cyl24,
        translations=np.stack([cx, np.zeros_like(cx), cz], axis=1),
        scales=np.stack([cr * 1.18, ch * 0.28, cr * 1.18], axis=1),
        colors=ccol * 0.85,
        metallic=cmet,
        roughness=crgh,
        material_tag=0.0,
    )
    # Mid cylindrical shaft (0.28 H -> 0.78 H)
    builder.add_batch(
        *cyl24,
        translations=np.stack([cx, ch * 0.27, cz], axis=1),
        scales=np.stack([cr * 0.96, ch * 0.52, cr * 0.96], axis=1),
        colors=ccol,
        metallic=cmet,
        roughness=crgh,
        material_tag=0.0,
    )
    # Upper tapered crown (0.78 H -> 1.00 H)
    builder.add_batch(
        *taper20,
        translations=np.stack([cx, ch * 0.78, cz], axis=1),
        scales=np.stack([cr * 0.86, ch * 0.22, cr * 0.86], axis=1),
        colors=np.clip(ccol * 1.08, 0.0, 0.85),
        metallic=np.clip(cmet + 0.12, 0.0, 0.95),
        roughness=np.clip(crgh - 0.08, 0.12, 0.7),
        material_tag=0.0,
    )
    # Illuminated architectural light collar ring around the upper waist
    warm_cool = rng.random(len(c_idx))
    collar_col = np.where(
        (warm_cool < 0.6)[:, None],
        np.array([[1.0, 0.78, 0.42]], dtype=np.float32),
        np.array([[0.45, 0.82, 1.0]], dtype=np.float32),
    )
    builder.add_batch(
        *cyl16,
        translations=np.stack([cx, ch * 0.775, cz], axis=1),
        scales=np.stack([cr * 0.99, np.full_like(ch, 2.2), cr * 0.99], axis=1),
        colors=collar_col,
        metallic=0.0,
        roughness=0.2,
        material_tag=2.0,
    )

    # ------------------------------------------------------------------
    # 3. Stepped / Octagonal / Monumental Block Skyscrapers
    # ------------------------------------------------------------------
    b_idx = np.nonzero(box_mask)[0]
    bx, bz, bh, br = xs[b_idx], zs[b_idx], heights[b_idx], radii[b_idx]
    bcol, bmet, brgh = base_colors[b_idx], base_metallic[b_idx], base_roughness[b_idx]
    byaw = rng.choice(np.array([0.0, math.pi * 0.25, math.pi * 0.5], dtype=np.float32), size=len(b_idx))

    # Tier 1: Heavy octagonal/faceted base
    builder.add_batch(
        *cyl8,
        translations=np.stack([bx, np.zeros_like(bx), bz], axis=1),
        scales=np.stack([br * 1.25, bh * 0.36, br * 1.25], axis=1),
        colors=bcol * 0.82,
        metallic=bmet,
        roughness=brgh,
        material_tag=0.0,
        yaw_angles=byaw,
    )
    # Tier 2: Main rectangular / chamfered tower core
    builder.add_batch(
        *box_tmpl,
        translations=np.stack([bx, bh * 0.35, bz], axis=1),
        scales=np.stack([br * 1.55, bh * 0.45, br * 1.35], axis=1),
        colors=bcol,
        metallic=bmet,
        roughness=brgh,
        material_tag=0.0,
        yaw_angles=byaw,
    )
    # Tier 3: Stepped setback spire block + twin corner buttresses
    builder.add_batch(
        *box_tmpl,
        translations=np.stack([bx, bh * 0.79, bz], axis=1),
        scales=np.stack([br * 1.05, bh * 0.21, br * 1.05], axis=1),
        colors=np.clip(bcol * 1.1, 0.0, 0.85),
        metallic=np.clip(bmet + 0.1, 0.0, 0.95),
        roughness=np.clip(brgh - 0.08, 0.14, 0.7),
        material_tag=0.0,
        yaw_angles=byaw,
    )
    # Architectural crown cornice ring
    builder.add_batch(
        *cyl10,
        translations=np.stack([bx, bh * 0.97, bz], axis=1),
        scales=np.stack([br * 0.82, bh * 0.035, br * 0.82], axis=1),
        colors=np.clip(bcol * 1.25, 0.0, 0.9),
        metallic=0.88,
        roughness=0.22,
        material_tag=1.0,
        yaw_angles=byaw,
    )

    # ------------------------------------------------------------------
    # 4. Domed Rooftops (~42% of towers get gleaming metallic cupolas!)
    # ------------------------------------------------------------------
    dome_mask = rng.random(tower_count) < 0.42
    d_idx = np.nonzero(dome_mask)[0]
    dome_scale_r = radii[d_idx] * rng.uniform(0.50, 0.72, size=len(d_idx)).astype(np.float32)
    dome_scale_h = dome_scale_r * rng.uniform(0.65, 1.05, size=len(d_idx)).astype(np.float32)
    dome_col = np.clip(base_colors[d_idx] * 1.32 + 0.08, 0.35, 0.92)
    builder.add_batch(
        *dome_tmpl,
        translations=np.stack([xs[d_idx], heights[d_idx] - 0.5, zs[d_idx]], axis=1),
        scales=np.stack([dome_scale_r, dome_scale_h, dome_scale_r], axis=1),
        colors=dome_col,
        metallic=0.90,
        roughness=0.18,
        material_tag=1.0,
    )

    # ------------------------------------------------------------------
    # 5. Communication Antennas (~58% of towers get tall spires & red beacons!)
    # ------------------------------------------------------------------
    ant_mask = rng.random(tower_count) < 0.58
    a_idx = np.nonzero(ant_mask)[0]
    ant_h = rng.uniform(35.0, 125.0, size=len(a_idx)).astype(np.float32)
    # Offset base slightly if the tower also has a dome
    has_dome_a = dome_mask[a_idx]
    ant_base_y = heights[a_idx] + np.where(has_dome_a, radii[a_idx] * 0.42, 0.0)
    ant_col = np.full((len(a_idx), 3), [0.68, 0.72, 0.78], dtype=np.float32)

    # Main mast
    builder.add_batch(
        *cyl8,
        translations=np.stack([xs[a_idx], ant_base_y, zs[a_idx]], axis=1),
        scales=np.stack([np.full_like(ant_h, 1.3), ant_h, np.full_like(ant_h, 1.3)], axis=1),
        colors=ant_col,
        metallic=0.92,
        roughness=0.22,
        material_tag=1.0,
    )
    # Crossbar relay dish ring at 60% mast height
    builder.add_batch(
        *cyl8,
        translations=np.stack([xs[a_idx], ant_base_y + ant_h * 0.58, zs[a_idx]], axis=1),
        scales=np.stack([np.full_like(ant_h, 5.2), np.full_like(ant_h, 1.5), np.full_like(ant_h, 5.2)], axis=1),
        colors=ant_col,
        metallic=0.88,
        roughness=0.25,
        material_tag=1.0,
    )
    # Glowing crimson aviation warning beacon at the very tip (triggers Bloom!)
    beacon_col = np.full((len(a_idx), 3), [1.0, 0.22, 0.14], dtype=np.float32)
    builder.add_batch(
        *box_tmpl,
        translations=np.stack([xs[a_idx], ant_base_y + ant_h, zs[a_idx]], axis=1),
        scales=np.full((len(a_idx), 3), [2.6, 3.2, 2.6], dtype=np.float32),
        colors=beacon_col,
        metallic=0.0,
        roughness=0.2,
        material_tag=2.0,
    )

    # ------------------------------------------------------------------
    # 6. Observation Platforms (cantilevered landing pads & sky decks!)
    # ------------------------------------------------------------------
    plat_mask = rng.random(tower_count) < 0.48
    p_idx = np.nonzero(plat_mask)[0]
    plat_angle = rng.uniform(0.0, 2.0 * math.pi, size=len(p_idx)).astype(np.float32)
    plat_y = heights[p_idx] * rng.uniform(0.52, 0.88, size=len(p_idx)).astype(np.float32)
    plat_r = radii[p_idx] * rng.uniform(0.42, 0.65, size=len(p_idx)).astype(np.float32)
    offset_dist = radii[p_idx] * 0.92 + plat_r * 0.45
    px = xs[p_idx] + np.cos(plat_angle) * offset_dist
    pz = zs[p_idx] + np.sin(plat_angle) * offset_dist

    # Circular landing pad slab
    builder.add_batch(
        *cyl16,
        translations=np.stack([px, plat_y, pz], axis=1),
        scales=np.stack([plat_r, np.full_like(plat_r, 3.4), plat_r], axis=1),
        colors=np.full((len(p_idx), 3), [0.48, 0.52, 0.58], dtype=np.float32),
        metallic=0.84,
        roughness=0.26,
        material_tag=1.0,
    )
    # Illuminated pad perimeter rim (glowing cyan/gold landing ring!)
    pad_light_col = np.where(
        (rng.random(len(p_idx)) < 0.5)[:, None],
        np.array([[0.35, 0.85, 1.0]], dtype=np.float32),
        np.array([[1.0, 0.72, 0.30]], dtype=np.float32),
    )
    builder.add_batch(
        *cyl16,
        translations=np.stack([px, plat_y + 2.8, pz], axis=1),
        scales=np.stack([plat_r * 1.03, np.full_like(plat_r, 0.9), plat_r * 1.03], axis=1),
        colors=pad_light_col,
        metallic=0.0,
        roughness=0.2,
        material_tag=2.0,
    )
    # Cantilever support beam connecting tower to platform
    beam_mid_x = 0.5 * (xs[p_idx] + px)
    beam_mid_z = 0.5 * (zs[p_idx] + pz)
    beam_yaw = -plat_angle  # aligns box +X with radial direction
    builder.add_batch(
        *box_tmpl,
        translations=np.stack([beam_mid_x, plat_y - 3.0, beam_mid_z], axis=1),
        scales=np.stack([offset_dist, np.full_like(offset_dist, 4.0), plat_r * 0.42], axis=1),
        colors=np.full((len(p_idx), 3), [0.30, 0.33, 0.38], dtype=np.float32),
        metallic=0.78,
        roughness=0.35,
        material_tag=1.0,
        yaw_angles=beam_yaw,
    )

    # ------------------------------------------------------------------
    # 7. Connecting Skybridges spanning neighboring towers!
    # ------------------------------------------------------------------
    # Pick candidate pairs close in XZ (including dramatic bridges spanning
    # across the central canyon at high altitude!).
    br_trans, br_scales, br_yaws, br_cols = [], [], [], []
    rail_trans, rail_scales, rail_yaws, rail_cols = [], [], [], []

    # Sort towers by Z so neighbor lookup is O(N) and super fast!
    order = np.argsort(zs)
    actual_bridges = 0
    window = 28
    for idx_pos in range(0, len(order) - 1, max(1, len(order) // max(bridge_count * 2, 1))):
        if actual_bridges >= bridge_count:
            break
        i = int(order[idx_pos])
        best_j = -1
        best_d = 1e9
        for step in range(1, min(window, len(order) - idx_pos)):
            j = int(order[idx_pos + step])
            dx = float(xs[j] - xs[i])
            dz = float(zs[j] - zs[i])
            dist = math.hypot(dx, dz)
            if 95.0 <= dist <= 340.0 and dist < best_d:
                # Keep central canyon bridges high above the camera path (y > 235)
                crosses_canyon = (xs[i] * xs[j] < 0.0)
                min_h = min(float(heights[i]), float(heights[j]))
                if crosses_canyon and min_h < 275.0:
                    continue
                if min_h >= 120.0:
                    best_d = dist
                    best_j = j
        if best_j < 0:
            continue

        dx = float(xs[best_j] - xs[i])
        dz = float(zs[best_j] - zs[i])
        dist = math.hypot(dx, dz)
        mid_x = 0.5 * (float(xs[i]) + float(xs[best_j]))
        mid_z = 0.5 * (float(zs[i]) + float(zs[best_j]))
        min_h = min(float(heights[i]), float(heights[best_j]))
        crosses_canyon = (xs[i] * xs[best_j] < 0.0)
        low_y = 250.0 if crosses_canyon else max(75.0, min_h * 0.42)
        high_y = max(low_y + 10.0, min_h * 0.84)
        by = float(rng.uniform(low_y, high_y))
        yaw = -math.atan2(dz, dx)

        br_trans.append([mid_x, by, mid_z])
        br_scales.append([dist, 4.2, 9.5])
        br_yaws.append(yaw)
        br_cols.append([0.36, 0.39, 0.44])

        # Glowing skybridge handrail strip along top edge
        rail_trans.append([mid_x, by + 4.2, mid_z])
        rail_scales.append([dist * 0.96, 1.1, 10.2])
        rail_yaws.append(yaw)
        rail_cols.append([1.0, 0.78, 0.42] if (actual_bridges % 2 == 0) else [0.45, 0.85, 1.0])
        actual_bridges += 1

    if br_trans:
        builder.add_batch(
            *box_tmpl,
            translations=np.array(br_trans, dtype=np.float32),
            scales=np.array(br_scales, dtype=np.float32),
            colors=np.array(br_cols, dtype=np.float32),
            metallic=0.80,
            roughness=0.28,
            material_tag=4.0,
            yaw_angles=np.array(br_yaws, dtype=np.float32),
        )
        builder.add_batch(
            *box_tmpl,
            translations=np.array(rail_trans, dtype=np.float32),
            scales=np.array(rail_scales, dtype=np.float32),
            colors=np.array(rail_cols, dtype=np.float32),
            metallic=0.0,
            roughness=0.2,
            material_tag=2.0,
            yaw_angles=np.array(rail_yaws, dtype=np.float32),
        )

    # ------------------------------------------------------------------
    # 8. Deep undercity metallic floor plane (canyon abyss)
    # ------------------------------------------------------------------
    builder.add_batch(
        *box_tmpl,
        translations=np.array([[0.0, -8.0, 1800.0]], dtype=np.float32),
        scales=np.array([[6200.0, 8.0, 5600.0]], dtype=np.float32),
        colors=np.array([[0.06, 0.08, 0.11]], dtype=np.float32),
        metallic=0.55,
        roughness=0.65,
        material_tag=1.0,
    )

    vertices, indices = builder.build()
    stats = CityStats(
        tower_count=int(tower_count),
        cylindrical_towers=int(np.sum(cyl_mask)),
        domed_rooftops=int(np.sum(dome_mask)),
        communication_antennas=int(np.sum(ant_mask)),
        observation_platforms=int(np.sum(plat_mask)),
        connecting_bridges=int(actual_bridges),
        vertex_count=int(vertices.shape[0]),
        triangle_count=int(indices.size // 3),
    )
    tower_centers = np.stack([xs, zs, heights, radii], axis=1)
    return CityData(vertices=vertices, indices=indices, stats=stats, tower_centers=tower_centers)
