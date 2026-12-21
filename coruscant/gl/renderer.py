"""
Multi-pass OpenGL 4.6 Cinematic Renderer.

Pipeline stages per frame
-------------------------
  1. Shadow Mapping Pass       (DEPTH_COMPONENT32F orthographic sun depth map)
  2. HDR Scene + Velocity MRT  (RGBA16F linear radiance + RG16F screen velocity)
     2a. Procedural Sky Dome   (Rayleigh/Mie scattering + FBM cloud deck)
     2b. City & Spaceships     (PCF shadows, GGX specular, procedural noise, lit windows, haze)
  3. Motion Blur + 4x Temporal Supersampling Accumulation (RGBA16F)
  4. HDR Bloom                 (Bright-pass extract + 3x separable Gaussian H/V blur)
  5. ACES Filmic Tone Mapping  (HDR + Bloom -> cinematic LDR RGBA8 + sRGB gamma)

Every one of the 7 shader effects can be toggled independently via `ShaderEffects`
for educational A/B visual comparisons (see `examples/03_shaders_showcase.py`).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from coruscant.config import RenderConfig
from coruscant.gl.gl46 import (
    GL46,
    GL_BACK,
    GL_BLEND,
    GL_CCW,
    GL_COLOR_BUFFER_BIT,
    GL_CULL_FACE,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_FALSE,
    GL_LEQUAL,
    GL_LESS,
    GL_ONE,
    GL_PACK_ALIGNMENT,
    GL_RG16F,
    GL_RGB,
    GL_RGBA8,
    GL_RGBA16F,
    GL_TEXTURE0,
    GL_TEXTURE1,
    GL_TEXTURE_2D,
    GL_TRIANGLES,
    GL_TRUE,
    GL_UNSIGNED_BYTE,
    GLuint,
)
from coruscant.gl.resources import Framebuffer, Mesh, ShaderProgram
from coruscant.math3d import mat4_identity, mat4_look_at, mat4_ortho, mat4_perspective, normalize
from coruscant.scene.animation import TrafficSystem, evaluate_camera
from coruscant.scene.city import CityData
from coruscant.scene.primitives import build_spaceship_mesh


SHADERS_DIR = Path(__file__).resolve().parent.parent / "shaders"

# 4-sample Halton (2, 3) sub-pixel jitter offsets in [-0.5, 0.5] pixels
_HALTON_4: tuple[tuple[float, float], ...] = (
    (-0.25, -0.1667),
    (+0.25, +0.1667),
    (-0.125, +0.3333),
    (+0.375, -0.3333),
)


@dataclass
class ShaderEffects:
    """Toggle switches for all 7 cinematic GLSL shader effects."""

    atmospheric_scattering: bool = True
    bloom: bool = True
    shadow_mapping: bool = True
    specular_reflections: bool = True
    procedural_noise: bool = True
    tone_mapping: bool = True
    motion_blur: bool = True


class CinematicRenderer:
    """Owns all GPU meshes, GLSL 4.60 shaders, and offscreen FBOs."""

    def __init__(self, gl: GL46, config: RenderConfig, city: CityData) -> None:
        self.gl = gl
        self.config = config
        self.width = config.width
        self.height = config.height

        # Golden-hour Coruscant sun hovering low ahead-left of the boulevard
        self.sun_dir = normalize(np.array([-0.42, 0.24, 0.87], dtype=np.float32))
        self.sun_color = np.array([1.55, 0.96, 0.56], dtype=np.float32)

        # Empty VAO required by OpenGL 4.6 Core Profile for gl_VertexID fullscreen triangles
        fs_vao = GLuint(0)
        gl.glGenVertexArrays(1, ctypes.byref(fs_vao))
        self._fullscreen_vao = int(fs_vao.value)

        # Compile all GLSL 4.60 shader programs
        self.sh_shadow = ShaderProgram.from_files(gl, SHADERS_DIR / "shadow.vert", SHADERS_DIR / "shadow.frag")
        self.sh_sky = ShaderProgram.from_files(gl, SHADERS_DIR / "post_common.vert", SHADERS_DIR / "sky.frag")
        self.sh_city = ShaderProgram.from_files(gl, SHADERS_DIR / "city.vert", SHADERS_DIR / "city.frag")
        self.sh_motion_blur = ShaderProgram.from_files(
            gl, SHADERS_DIR / "post_common.vert", SHADERS_DIR / "motion_blur.frag"
        )
        self.sh_bloom_extract = ShaderProgram.from_files(
            gl, SHADERS_DIR / "post_common.vert", SHADERS_DIR / "bloom_extract.frag"
        )
        self.sh_bloom_blur = ShaderProgram.from_files(
            gl, SHADERS_DIR / "post_common.vert", SHADERS_DIR / "bloom_blur.frag"
        )
        self.sh_tonemap = ShaderProgram.from_files(
            gl, SHADERS_DIR / "post_common.vert", SHADERS_DIR / "tonemap.frag"
        )

        # Upload procedural city mesh (~969k triangles in production!)
        self.city_mesh = Mesh(gl, city.vertices, city.indices)

        # Build 3 procedural spaceship variants with different glowing HDR engine colors
        engine_colors = [
            (0.22, 0.88, 1.00),  # Ion cyan
            (1.00, 0.65, 0.18),  # Plasma amber
            (1.00, 0.34, 0.18),  # Afterburner orange-red
        ]
        hull_colors = [
            (0.72, 0.76, 0.82),
            (0.62, 0.66, 0.70),
            (0.78, 0.74, 0.70),
        ]
        self.ship_meshes: list[Mesh] = [
            Mesh(gl, *build_spaceship_mesh(hull_colors[i], engine_colors[i])) for i in range(3)
        ]

        # Offscreen Framebuffer Objects
        self.shadow_fbo = Framebuffer(
            gl, config.shadow_map_size, config.shadow_map_size, color_formats=[], has_depth=True, depth_is_shadow=True
        )
        self.scene_fbo = Framebuffer(
            gl, self.width, self.height, color_formats=[GL_RGBA16F, GL_RG16F], has_depth=True
        )
        self.accum_fbo = Framebuffer(gl, self.width, self.height, color_formats=[GL_RGBA16F], has_depth=False)
        bw, bh = max(1, self.width // 2), max(1, self.height // 2)
        self.bloom_a = Framebuffer(gl, bw, bh, color_formats=[GL_RGBA16F], has_depth=False)
        self.bloom_b = Framebuffer(gl, bw, bh, color_formats=[GL_RGBA16F], has_depth=False)
        self.final_fbo = Framebuffer(gl, self.width, self.height, color_formats=[GL_RGBA8], has_depth=False)

        # Reusable pixel readback buffer (RGB24, 1-byte aligned)
        self._readback_buf = np.empty((self.height, self.width, 3), dtype=np.uint8)
        gl.glPixelStorei(GL_PACK_ALIGNMENT, 1)
        gl.glFrontFace(GL_CCW)
        gl.glCullFace(GL_BACK)

    def _compute_light_space_matrix(self, center_z: float) -> np.ndarray:
        """Build an orthographic sun matrix centered on the visible canyon stretch."""
        focus = np.array([0.0, 140.0, center_z + 420.0], dtype=np.float32)
        light_eye = focus + self.sun_dir * 1250.0
        light_view = mat4_look_at(light_eye, focus)
        light_proj = mat4_ortho(-920.0, 920.0, -720.0, 720.0, 100.0, 2900.0)
        return light_proj @ light_view

    def _draw_fullscreen(self) -> None:
        self.gl.glBindVertexArray(self._fullscreen_vao)
        self.gl.glDrawArrays(GL_TRIANGLES, 0, 3)

    def render_frame(
        self,
        frame_index: int,
        traffic: TrafficSystem,
        effects: ShaderEffects | None = None,
    ) -> np.ndarray:
        """
        Render one complete frame (with `config.samples_per_frame` temporal
        supersamples) and return a top-down `(H, W, 3)` `uint8` RGB NumPy array.
        """
        gl = self.gl
        fx = ShaderEffects() if effects is None else effects
        fps = float(self.config.fps)
        n_samples = max(1, int(self.config.samples_per_frame))
        shutter_dt = 0.5 / fps  # 180-degree cinematic film shutter
        identity = mat4_identity()

        # Clear HDR temporal accumulation buffer
        self.accum_fbo.bind()
        gl.glDisable(GL_DEPTH_TEST)
        gl.glDisable(GL_BLEND)
        gl.glClearColor(0.0, 0.0, 0.0, 1.0)
        gl.glClear(GL_COLOR_BUFFER_BIT)

        base_time = frame_index / fps
        cam_center = evaluate_camera(base_time, self.config.camera_speed)
        light_space = self._compute_light_space_matrix(float(cam_center.position[2]))

        # ------------------------------------------------------------------
        # Pass 1: Directional Shadow Map (Sun depth buffer)
        # ------------------------------------------------------------------
        if fx.shadow_mapping:
            self.shadow_fbo.bind()
            gl.glEnable(GL_DEPTH_TEST)
            gl.glDepthMask(GL_TRUE)
            gl.glDepthFunc(GL_LESS)
            gl.glEnable(GL_CULL_FACE)
            gl.glClear(GL_DEPTH_BUFFER_BIT)

            self.sh_shadow.use()
            self.sh_shadow.set_mat4("uLightSpaceMatrix", light_space)
            self.sh_shadow.set_mat4("uModel", identity)
            self.city_mesh.draw()

            # Cast spaceship shadows too!
            mid_ships = traffic.evaluate_all(base_time)
            cam_z = float(cam_center.position[2])
            for ship in mid_ships:
                if -200.0 <= float(ship.position[2]) - cam_z <= 1400.0:
                    self.sh_shadow.set_mat4("uModel", ship.model_matrix)
                    self.ship_meshes[ship.spec.engine_color_idx].draw()

        # ------------------------------------------------------------------
        # Passes 2 & 3: Temporal Sub-Samples (HDR Scene + Velocity Motion Blur)
        # ------------------------------------------------------------------
        for s_idx in range(n_samples):
            sub_frac = (s_idx / float(n_samples)) if n_samples > 1 else 0.0
            t_curr = base_time + sub_frac * shutter_dt
            t_prev = t_curr - (0.75 / fps)

            cam_curr = evaluate_camera(t_curr, self.config.camera_speed)
            cam_prev = evaluate_camera(t_prev, self.config.camera_speed)

            if n_samples > 1:
                hx, hy = _HALTON_4[s_idx % len(_HALTON_4)]
                jitter = (2.0 * hx / self.width, 2.0 * hy / self.height)
            else:
                jitter = (0.0, 0.0)

            proj = mat4_perspective(
                self.config.fov_y_deg,
                self.config.aspect_ratio,
                self.config.near_plane,
                self.config.far_plane,
                jitter_ndc=jitter,
            )
            view_curr = mat4_look_at(cam_curr.position, cam_curr.target, cam_curr.up)
            view_prev = mat4_look_at(cam_prev.position, cam_prev.target, cam_prev.up)
            vp_curr = proj @ view_curr
            vp_prev = proj @ view_prev
            inv_vp = np.linalg.inv(vp_curr).astype(np.float32)

            # Bind HDR + Velocity MRT framebuffer
            self.scene_fbo.bind()
            gl.glDisable(GL_BLEND)
            gl.glEnable(GL_DEPTH_TEST)
            gl.glDepthMask(GL_TRUE)
            gl.glClearColor(0.0, 0.0, 0.0, 1.0)
            gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

            # Pass 2a: Procedural Sky Dome (Atmosphere + FBM Clouds)
            gl.glDisable(GL_CULL_FACE)
            gl.glDepthMask(GL_FALSE)
            gl.glDepthFunc(GL_LEQUAL)
            self.sh_sky.use()
            self.sh_sky.set_mat4("uInvViewProj", inv_vp)
            self.sh_sky.set_vec3("uCameraPos", cam_curr.position)
            self.sh_sky.set_vec3("uSunDir", self.sun_dir)
            self.sh_sky.set_float("uTime", t_curr)
            self.sh_sky.set_int("uEnableAtmosphere", int(fx.atmospheric_scattering))
            self.sh_sky.set_int("uEnableNoise", int(fx.procedural_noise))
            self._draw_fullscreen()

            # Pass 2b: Procedural City + Banking Spaceships
            gl.glDepthMask(GL_TRUE)
            gl.glDepthFunc(GL_LESS)
            gl.glEnable(GL_CULL_FACE)

            self.sh_city.use()
            self.sh_city.set_mat4("uViewProj", vp_curr)
            self.sh_city.set_mat4("uPrevViewProj", vp_prev)
            self.sh_city.set_mat4("uLightSpaceMatrix", light_space)
            self.sh_city.set_vec3("uCameraPos", cam_curr.position)
            self.sh_city.set_vec3("uSunDir", self.sun_dir)
            self.sh_city.set_vec3("uSunColor", self.sun_color)
            self.sh_city.set_float("uTime", t_curr)
            self.sh_city.set_int("uEnableShadows", int(fx.shadow_mapping))
            self.sh_city.set_int("uEnableSpecular", int(fx.specular_reflections))
            self.sh_city.set_int("uEnableNoise", int(fx.procedural_noise))
            self.sh_city.set_int("uEnableAtmosphere", int(fx.atmospheric_scattering))

            gl.glActiveTexture(GL_TEXTURE0)
            gl.glBindTexture(GL_TEXTURE_2D, self.shadow_fbo.depth_texture)
            self.sh_city.set_int("uShadowMap", 0)

            # Draw static megacity
            self.sh_city.set_mat4("uModel", identity)
            self.sh_city.set_mat4("uPrevModel", identity)
            self.city_mesh.draw()

            # Draw animated spaceships with exact per-ship prevModel for Motion Blur!
            cam_z = float(cam_curr.position[2])
            for spec in traffic.specs:
                ship_curr = traffic.evaluate_ship(spec, t_curr)
                dz = float(ship_curr.position[2]) - cam_z
                if -40.0 <= dz <= 2800.0:
                    ship_prev = traffic.evaluate_ship(spec, t_prev)
                    self.sh_city.set_mat4("uModel", ship_curr.model_matrix)
                    self.sh_city.set_mat4("uPrevModel", ship_prev.model_matrix)
                    self.ship_meshes[spec.engine_color_idx].draw()

            # Pass 3: Velocity Motion Blur + Additive Accumulation into accum_fbo
            self.accum_fbo.bind()
            gl.glDisable(GL_DEPTH_TEST)
            gl.glDisable(GL_CULL_FACE)
            gl.glEnable(GL_BLEND)
            gl.glBlendFunc(GL_ONE, GL_ONE)

            self.sh_motion_blur.use()
            gl.glActiveTexture(GL_TEXTURE0)
            gl.glBindTexture(GL_TEXTURE_2D, self.scene_fbo.color_textures[0])
            gl.glActiveTexture(GL_TEXTURE1)
            gl.glBindTexture(GL_TEXTURE_2D, self.scene_fbo.color_textures[1])
            self.sh_motion_blur.set_int("uSceneTex", 0)
            self.sh_motion_blur.set_int("uVelocityTex", 1)
            self.sh_motion_blur.set_int("uEnableMotionBlur", int(fx.motion_blur))
            self.sh_motion_blur.set_float("uBlurScale", 0.85)
            self.sh_motion_blur.set_float("uWeight", 1.0 / float(n_samples))
            self._draw_fullscreen()

        gl.glDisable(GL_BLEND)

        # ------------------------------------------------------------------
        # Pass 4: HDR Bloom (Bright-pass extract + 3x separable Gaussian H/V)
        # ------------------------------------------------------------------
        if fx.bloom:
            self.bloom_a.bind()
            self.sh_bloom_extract.use()
            gl.glActiveTexture(GL_TEXTURE0)
            gl.glBindTexture(GL_TEXTURE_2D, self.accum_fbo.color_textures[0])
            self.sh_bloom_extract.set_int("uHDRTex", 0)
            self.sh_bloom_extract.set_float("uThreshold", 0.95)
            self._draw_fullscreen()

            self.sh_bloom_blur.use()
            self.sh_bloom_blur.set_int("uImage", 0)
            inv_bw = 1.0 / float(self.bloom_a.width)
            inv_bh = 1.0 / float(self.bloom_a.height)
            for _ in range(3):
                # Horizontal pass: bloom_a -> bloom_b
                self.bloom_b.bind()
                gl.glActiveTexture(GL_TEXTURE0)
                gl.glBindTexture(GL_TEXTURE_2D, self.bloom_a.color_textures[0])
                self.sh_bloom_blur.set_vec2("uDirection", inv_bw, 0.0)
                self._draw_fullscreen()

                # Vertical pass: bloom_b -> bloom_a
                self.bloom_a.bind()
                gl.glActiveTexture(GL_TEXTURE0)
                gl.glBindTexture(GL_TEXTURE_2D, self.bloom_b.color_textures[0])
                self.sh_bloom_blur.set_vec2("uDirection", 0.0, inv_bh)
                self._draw_fullscreen()

        # ------------------------------------------------------------------
        # Pass 5: Bloom Combine + ACES Filmic Tone Mapping + Gamma -> RGBA8
        # ------------------------------------------------------------------
        self.final_fbo.bind()
        self.sh_tonemap.use()
        gl.glActiveTexture(GL_TEXTURE0)
        gl.glBindTexture(GL_TEXTURE_2D, self.accum_fbo.color_textures[0])
        gl.glActiveTexture(GL_TEXTURE1)
        gl.glBindTexture(GL_TEXTURE_2D, self.bloom_a.color_textures[0])
        self.sh_tonemap.set_int("uHDRTex", 0)
        self.sh_tonemap.set_int("uBloomTex", 1)
        self.sh_tonemap.set_int("uEnableBloom", int(fx.bloom))
        self.sh_tonemap.set_int("uEnableTonemap", int(fx.tone_mapping))
        self.sh_tonemap.set_float("uExposure", 0.80)
        self.sh_tonemap.set_float("uBloomIntensity", 0.50)
        self._draw_fullscreen()

        # Readback RGB24 frame from GPU memory (flip vertically: OpenGL origin is bottom-left!)
        gl.glReadPixels(
            0,
            0,
            self.width,
            self.height,
            GL_RGB,
            GL_UNSIGNED_BYTE,
            self._readback_buf.ctypes.data,
        )
        return np.ascontiguousarray(self._readback_buf[::-1])

    def close(self) -> None:
        for sh in (
            self.sh_shadow,
            self.sh_sky,
            self.sh_city,
            self.sh_motion_blur,
            self.sh_bloom_extract,
            self.sh_bloom_blur,
            self.sh_tonemap,
        ):
            sh.delete()
        self.city_mesh.delete()
        for sm in self.ship_meshes:
            sm.delete()
        for fbo in (
            self.shadow_fbo,
            self.scene_fbo,
            self.accum_fbo,
            self.bloom_a,
            self.bloom_b,
            self.final_fbo,
        ):
            fbo.delete()
        if self._fullscreen_vao:
            vao = GLuint(self._fullscreen_vao)
            self.gl.glDeleteVertexArrays(1, ctypes.byref(vao))
            self._fullscreen_vao = 0
