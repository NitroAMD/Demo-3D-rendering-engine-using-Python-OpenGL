"""
High-level educational GPU resource wrappers built on top of GL46:
- `ShaderProgram`: Compiles/links GLSL 4.60 vertex + fragment shaders and sets uniforms.
- `Mesh`: Uploads interleaved NumPy vertex arrays + uint32 index buffers into a VAO/VBO/EBO.
- `Framebuffer`: Manages offscreen HDR (`RGBA16F`), velocity (`RG16F`), shadow (`DEPTH_COMPONENT32F`),
  and LDR (`RGBA8`) render targets for our multi-pass cinematic pipeline.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import numpy as np

from coruscant.gl.gl46 import (
    GL46,
    GL_ARRAY_BUFFER,
    GL_CLAMP_TO_BORDER,
    GL_CLAMP_TO_EDGE,
    GL_COLOR_ATTACHMENT0,
    GL_COMPILE_STATUS,
    GL_DEPTH_ATTACHMENT,
    GL_DEPTH_COMPONENT,
    GL_DEPTH_COMPONENT32F,
    GL_ELEMENT_ARRAY_BUFFER,
    GL_FALSE,
    GL_FLOAT,
    GL_FRAGMENT_SHADER,
    GL_FRAMEBUFFER,
    GL_FRAMEBUFFER_COMPLETE,
    GL_INFO_LOG_LENGTH,
    GL_LINEAR,
    GL_LINK_STATUS,
    GL_MAJOR_VERSION,
    GL_MINOR_VERSION,
    GL_NEAREST,
    GL_NONE,
    GL_RG,
    GL_RG16F,
    GL_RGBA,
    GL_RGBA8,
    GL_RGBA16F,
    GL_STATIC_DRAW,
    GL_TEXTURE_2D,
    GL_TEXTURE_BORDER_COLOR,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_TRIANGLES,
    GL_TRUE,
    GL_UNSIGNED_BYTE,
    GL_UNSIGNED_INT,
    GL_VERTEX_SHADER,
    GLenum,
    GLfloat,
    GLint,
    GLsizei,
    GLuint,
)


class ShaderProgram:
    """Compiles, links, and binds a GLSL vertex + fragment shader pair."""

    def __init__(self, gl: GL46, vertex_src: str, fragment_src: str, name: str = "shader") -> None:
        self.gl = gl
        self.name = name
        self._uniform_cache: dict[str, int] = {}

        vs = self._compile(GL_VERTEX_SHADER, vertex_src)
        fs = self._compile(GL_FRAGMENT_SHADER, fragment_src)
        try:
            self.program = gl.glCreateProgram()
            gl.glAttachShader(self.program, vs)
            gl.glAttachShader(self.program, fs)
            gl.glLinkProgram(self.program)

            ok = GLint(0)
            gl.glGetProgramiv(self.program, GL_LINK_STATUS, ctypes.byref(ok))
            if not ok.value:
                log = self._get_program_log(self.program)
                gl.glDeleteProgram(self.program)
                raise RuntimeError(f"GLSL link error in '{name}':\n{log}")
        finally:
            gl.glDeleteShader(vs)
            gl.glDeleteShader(fs)

    @classmethod
    def from_files(cls, gl: GL46, vert_path: Path, frag_path: Path) -> "ShaderProgram":
        return cls(
            gl,
            vert_path.read_text(encoding="utf-8"),
            frag_path.read_text(encoding="utf-8"),
            name=f"{vert_path.name}+{frag_path.name}",
        )

    def _compile(self, shader_type: int, source: str) -> int:
        gl = self.gl
        # Adapt `#version 460 core` -> `#version 410 core` on OpenGL 4.1 drivers (e.g. macOS)
        maj = gl.get_int(GL_MAJOR_VERSION)
        min_ = gl.get_int(GL_MINOR_VERSION)
        if (maj, min_) < (4, 6) and "#version 460 core" in source:
            source = source.replace("#version 460 core", f"#version {maj}{min_}0 core", 1)

        shader = gl.glCreateShader(shader_type)
        src_bytes = source.encode("utf-8")
        src_ptr = ctypes.c_char_p(src_bytes)
        length = GLint(len(src_bytes))
        gl.glShaderSource(shader, 1, ctypes.byref(src_ptr), ctypes.byref(length))
        gl.glCompileShader(shader)

        ok = GLint(0)
        gl.glGetShaderiv(shader, GL_COMPILE_STATUS, ctypes.byref(ok))
        if not ok.value:
            log = self._get_shader_log(shader)
            gl.glDeleteShader(shader)
            kind = "VERTEX" if shader_type == GL_VERTEX_SHADER else "FRAGMENT"
            raise RuntimeError(f"GLSL {kind} compile error in '{self.name}':\n{log}")
        return int(shader)

    def _get_shader_log(self, shader: int) -> str:
        length = GLint(0)
        self.gl.glGetShaderiv(shader, GL_INFO_LOG_LENGTH, ctypes.byref(length))
        if length.value <= 1:
            return "(empty log)"
        buf = ctypes.create_string_buffer(length.value)
        written = GLsizei(0)
        self.gl.glGetShaderInfoLog(shader, length.value, ctypes.byref(written), buf)
        return buf.value.decode("utf-8", errors="replace")

    def _get_program_log(self, program: int) -> str:
        length = GLint(0)
        self.gl.glGetProgramiv(program, GL_INFO_LOG_LENGTH, ctypes.byref(length))
        if length.value <= 1:
            return "(empty log)"
        buf = ctypes.create_string_buffer(length.value)
        written = GLsizei(0)
        self.gl.glGetProgramInfoLog(program, length.value, ctypes.byref(written), buf)
        return buf.value.decode("utf-8", errors="replace")

    def use(self) -> None:
        self.gl.glUseProgram(self.program)

    def loc(self, name: str) -> int:
        if name not in self._uniform_cache:
            self._uniform_cache[name] = int(
                self.gl.glGetUniformLocation(self.program, name.encode("ascii"))
            )
        return self._uniform_cache[name]

    def set_int(self, name: str, value: int) -> None:
        loc = self.loc(name)
        if loc >= 0:
            self.gl.glUniform1i(loc, int(value))

    def set_float(self, name: str, value: float) -> None:
        loc = self.loc(name)
        if loc >= 0:
            self.gl.glUniform1f(loc, float(value))

    def set_vec2(self, name: str, x: float, y: float) -> None:
        loc = self.loc(name)
        if loc >= 0:
            self.gl.glUniform2f(loc, float(x), float(y))

    def set_vec3(self, name: str, v) -> None:
        loc = self.loc(name)
        if loc >= 0:
            self.gl.glUniform3f(loc, float(v[0]), float(v[1]), float(v[2]))

    def set_mat4(self, name: str, mat: np.ndarray) -> None:
        loc = self.loc(name)
        if loc >= 0:
            arr = np.ascontiguousarray(mat, dtype=np.float32)
            ptr = arr.ctypes.data_as(ctypes.POINTER(GLfloat))
            # GL_TRUE transposes our row-major NumPy mat4 into GLSL column-major layout!
            self.gl.glUniformMatrix4fv(loc, 1, GL_TRUE, ptr)

    def delete(self) -> None:
        if self.program:
            self.gl.glDeleteProgram(self.program)
            self.program = 0


class Mesh:
    """
    Interleaved GPU mesh stored in a VAO + VBO + EBO.

    Standard vertex layout (12 floats = 48 bytes per vertex):
      location 0: vec3 position  (offset  0)
      location 1: vec3 normal    (offset 12)
      location 2: vec3 color     (offset 24)  -- base albedo RGB
      location 3: vec3 material  (offset 36)  -- (metallic, roughness, material_id/emissive_flag)
    """

    FLOATS_PER_VERTEX = 12
    STRIDE_BYTES = FLOATS_PER_VERTEX * 4

    def __init__(self, gl: GL46, vertices: np.ndarray, indices: np.ndarray) -> None:
        self.gl = gl
        verts = np.ascontiguousarray(vertices, dtype=np.float32)
        inds = np.ascontiguousarray(indices, dtype=np.uint32)
        assert verts.ndim == 2 and verts.shape[1] == self.FLOATS_PER_VERTEX
        self.vertex_count = int(verts.shape[0])
        self.index_count = int(inds.size)
        self.triangle_count = self.index_count // 3

        vao, vbo, ebo = GLuint(0), GLuint(0), GLuint(0)
        gl.glGenVertexArrays(1, ctypes.byref(vao))
        gl.glGenBuffers(1, ctypes.byref(vbo))
        gl.glGenBuffers(1, ctypes.byref(ebo))
        self.vao, self.vbo, self.ebo = int(vao.value), int(vbo.value), int(ebo.value)

        gl.glBindVertexArray(self.vao)

        gl.glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        gl.glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts.ctypes.data, GL_STATIC_DRAW)

        gl.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        gl.glBufferData(GL_ELEMENT_ARRAY_BUFFER, inds.nbytes, inds.ctypes.data, GL_STATIC_DRAW)

        # Configure the 4 vec3 vertex attributes
        for loc_idx, byte_offset in enumerate((0, 12, 24, 36)):
            gl.glEnableVertexAttribArray(loc_idx)
            gl.glVertexAttribPointer(
                loc_idx, 3, GL_FLOAT, GL_FALSE, self.STRIDE_BYTES, ctypes.c_void_p(byte_offset)
            )

        gl.glBindVertexArray(0)

    def draw(self) -> None:
        self.gl.glBindVertexArray(self.vao)
        self.gl.glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)

    def delete(self) -> None:
        if self.ebo:
            buf = GLuint(self.ebo)
            self.gl.glDeleteBuffers(1, ctypes.byref(buf))
            self.ebo = 0
        if self.vbo:
            buf = GLuint(self.vbo)
            self.gl.glDeleteBuffers(1, ctypes.byref(buf))
            self.vbo = 0
        if self.vao:
            arr = GLuint(self.vao)
            self.gl.glDeleteVertexArrays(1, ctypes.byref(arr))
            self.vao = 0


class Framebuffer:
    """
    Flexible offscreen Framebuffer Object (FBO) supporting:
    - Shadow depth-only FBO (`color_formats=[]`, `has_depth=True`, `depth_is_shadow=True`)
    - HDR + Velocity MRT FBO (`color_formats=[GL_RGBA16F, GL_RG16F]`, `has_depth=True`)
    - Post-processing HDR FBO (`color_formats=[GL_RGBA16F]`, `has_depth=False`)
    - Final LDR output FBO (`color_formats=[GL_RGBA8]`, `has_depth=False`)
    """

    def __init__(
        self,
        gl: GL46,
        width: int,
        height: int,
        color_formats: list[int] | None = None,
        has_depth: bool = False,
        depth_is_shadow: bool = False,
    ) -> None:
        self.gl = gl
        self.width = int(width)
        self.height = int(height)
        self.color_textures: list[int] = []
        self.depth_texture: int = 0

        fbo = GLuint(0)
        gl.glGenFramebuffers(1, ctypes.byref(fbo))
        self.fbo = int(fbo.value)
        gl.glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)

        formats = [] if color_formats is None else list(color_formats)
        draw_attachments: list[int] = []

        for idx, internal_fmt in enumerate(formats):
            tex = GLuint(0)
            gl.glGenTextures(1, ctypes.byref(tex))
            tex_id = int(tex.value)
            gl.glBindTexture(GL_TEXTURE_2D, tex_id)

            if internal_fmt == GL_RGBA16F:
                fmt, pix_type = GL_RGBA, GL_FLOAT
            elif internal_fmt == GL_RG16F:
                fmt, pix_type = GL_RG, GL_FLOAT
            elif internal_fmt == GL_RGBA8:
                fmt, pix_type = GL_RGBA, GL_UNSIGNED_BYTE
            else:
                raise ValueError(f"Unsupported color format: 0x{internal_fmt:X}")

            gl.glTexImage2D(GL_TEXTURE_2D, 0, internal_fmt, self.width, self.height, 0, fmt, pix_type, None)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

            attachment = GL_COLOR_ATTACHMENT0 + idx
            gl.glFramebufferTexture2D(GL_FRAMEBUFFER, attachment, GL_TEXTURE_2D, tex_id, 0)
            self.color_textures.append(tex_id)
            draw_attachments.append(attachment)

        if has_depth:
            dtex = GLuint(0)
            gl.glGenTextures(1, ctypes.byref(dtex))
            self.depth_texture = int(dtex.value)
            gl.glBindTexture(GL_TEXTURE_2D, self.depth_texture)
            gl.glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_DEPTH_COMPONENT32F,
                self.width,
                self.height,
                0,
                GL_DEPTH_COMPONENT,
                GL_FLOAT,
                None,
            )
            flt = GL_NEAREST if depth_is_shadow else GL_LINEAR
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, flt)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, flt)
            if depth_is_shadow:
                gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER)
                gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER)
                border = (GLfloat * 4)(1.0, 1.0, 1.0, 1.0)
                gl.glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border)
            else:
                gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
                gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            gl.glFramebufferTexture2D(
                GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, self.depth_texture, 0
            )

        if draw_attachments:
            arr = (GLenum * len(draw_attachments))(*draw_attachments)
            gl.glDrawBuffers(len(draw_attachments), arr)
        else:
            gl.glDrawBuffer(GL_NONE)
            gl.glReadBuffer(GL_NONE)

        status = gl.glCheckFramebufferStatus(GL_FRAMEBUFFER)
        gl.glBindFramebuffer(GL_FRAMEBUFFER, 0)
        if status != GL_FRAMEBUFFER_COMPLETE:
            self.delete()
            raise RuntimeError(f"Framebuffer incomplete: status=0x{status:X}")

    def bind(self) -> None:
        self.gl.glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        self.gl.glViewport(0, 0, self.width, self.height)

    def delete(self) -> None:
        if self.color_textures:
            arr = (GLuint * len(self.color_textures))(*self.color_textures)
            self.gl.glDeleteTextures(len(self.color_textures), arr)
            self.color_textures.clear()
        if self.depth_texture:
            d = GLuint(self.depth_texture)
            self.gl.glDeleteTextures(1, ctypes.byref(d))
            self.depth_texture = 0
        if self.fbo:
            f = GLuint(self.fbo)
            self.gl.glDeleteFramebuffers(1, ctypes.byref(f))
            self.fbo = 0
