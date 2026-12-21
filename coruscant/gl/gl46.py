"""
Minimal, educational OpenGL 4.6 Core Profile function loader via `ctypes`.

How OpenGL function loading works on Windows
--------------------------------------------
`opengl32.dll` only exports OpenGL 1.1 symbols directly (such as `glViewport`,
`glClear`, `glDrawElements`, `glTexImage2D`, `glReadPixels`). Every modern
OpenGL 2.0–4.6 function (`glCreateShader`, `glGenVertexArrays`,
`glBindFramebuffer`, `glUniformMatrix4fv`, etc.) lives inside the GPU vendor's
ICD driver (e.g., AMD Radeon OpenGL driver) and is fetched at runtime via
`wglGetProcAddress` AFTER an OpenGL context is current.
"""

from __future__ import annotations

import ctypes
import sys

# Basic GL types
GLenum = ctypes.c_uint
GLboolean = ctypes.c_ubyte
GLbitfield = ctypes.c_uint
GLint = ctypes.c_int
GLuint = ctypes.c_uint
GLsizei = ctypes.c_int
GLfloat = ctypes.c_float
GLsizeiptr = ctypes.c_ssize_t
GLintptr = ctypes.c_ssize_t
GLchar = ctypes.c_char
GLvoid_p = ctypes.c_void_p

# Constants
GL_FALSE = 0
GL_TRUE = 1
GL_NO_ERROR = 0

GL_DEPTH_BUFFER_BIT = 0x00000100
GL_COLOR_BUFFER_BIT = 0x00004000

GL_TRIANGLES = 0x0004
GL_LESS = 0x0201
GL_LEQUAL = 0x0203
GL_SRC_ALPHA = 0x0302
GL_ONE_MINUS_SRC_ALPHA = 0x0303
GL_ONE = 1
GL_FRONT = 0x0404
GL_BACK = 0x0405
GL_CCW = 0x0901

GL_CULL_FACE = 0x0B44
GL_DEPTH_TEST = 0x0B71
GL_BLEND = 0x0BE2
GL_MULTISAMPLE = 0x809D
GL_PACK_ALIGNMENT = 0x0D05
GL_UNPACK_ALIGNMENT = 0x0CF5

GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE_MAG_FILTER = 0x2800
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_TEXTURE_BORDER_COLOR = 0x1004
GL_TEXTURE_COMPARE_MODE = 0x884C
GL_TEXTURE_COMPARE_FUNC = 0x884D
GL_COMPARE_REF_TO_TEXTURE = 0x884E

GL_NEAREST = 0x2600
GL_LINEAR = 0x2601
GL_CLAMP_TO_EDGE = 0x812F
GL_CLAMP_TO_BORDER = 0x812D
GL_REPEAT = 0x2901

GL_UNSIGNED_BYTE = 0x1401
GL_UNSIGNED_INT = 0x1405
GL_FLOAT = 0x1406

GL_DEPTH_COMPONENT = 0x1902
GL_RGB = 0x1907
GL_RGBA = 0x1908
GL_RG = 0x8227
GL_RGBA8 = 0x8058
GL_RGBA16F = 0x881A
GL_RG16F = 0x822F
GL_DEPTH_COMPONENT24 = 0x81A6
GL_DEPTH_COMPONENT32F = 0x8CAC

GL_NONE = 0

GL_ARRAY_BUFFER = 0x8892
GL_ELEMENT_ARRAY_BUFFER = 0x8893
GL_STATIC_DRAW = 0x88E4
GL_DYNAMIC_DRAW = 0x88E8

GL_FRAGMENT_SHADER = 0x8B30
GL_VERTEX_SHADER = 0x8B31
GL_COMPILE_STATUS = 0x8B81
GL_LINK_STATUS = 0x8B82
GL_INFO_LOG_LENGTH = 0x8B84

GL_TEXTURE0 = 0x84C0
GL_TEXTURE1 = 0x84C1
GL_TEXTURE2 = 0x84C2
GL_TEXTURE3 = 0x84C3

GL_FRAMEBUFFER = 0x8D40
GL_READ_FRAMEBUFFER = 0x8CA8
GL_DRAW_FRAMEBUFFER = 0x8CA9
GL_RENDERBUFFER = 0x8D41
GL_COLOR_ATTACHMENT0 = 0x8CE0
GL_COLOR_ATTACHMENT1 = 0x8CE1
GL_DEPTH_ATTACHMENT = 0x8D00
GL_FRAMEBUFFER_COMPLETE = 0x8CD5

GL_MAJOR_VERSION = 0x821B
GL_MINOR_VERSION = 0x821C
GL_MAX_TEXTURE_SIZE = 0x0D33
GL_MAX_SAMPLES = 0x8D57


class GL46:
    """
    Loads and exposes OpenGL 4.6 Core functions for the currently active WGL context.
    """

    def __init__(self) -> None:
        self._is_win32 = sys.platform == "win32"
        if self._is_win32:
            self._opengl32 = ctypes.windll.opengl32
            self._opengl32.wglGetProcAddress.argtypes = [ctypes.c_char_p]
            self._opengl32.wglGetProcAddress.restype = ctypes.c_void_p
            self._posix_get_proc = None
        else:
            from coruscant.gl.posix_gl import get_posix_gl_libs

            self._opengl32, self._posix_get_proc = get_posix_gl_libs()

        # ------------------------------------------------------------------
        # 1. Core OpenGL 1.1 functions exported directly by opengl32.dll
        # ------------------------------------------------------------------
        self.glGetError = self._bind_legacy("glGetError", GLenum, [])
        self.glGetIntegerv = self._bind_legacy("glGetIntegerv", None, [GLenum, ctypes.POINTER(GLint)])
        self.glViewport = self._bind_legacy("glViewport", None, [GLint, GLint, GLsizei, GLsizei])
        self.glClearColor = self._bind_legacy("glClearColor", None, [GLfloat, GLfloat, GLfloat, GLfloat])
        self.glClear = self._bind_legacy("glClear", None, [GLbitfield])
        self.glEnable = self._bind_legacy("glEnable", None, [GLenum])
        self.glDisable = self._bind_legacy("glDisable", None, [GLenum])
        self.glDepthFunc = self._bind_legacy("glDepthFunc", None, [GLenum])
        self.glDepthMask = self._bind_legacy("glDepthMask", None, [GLboolean])
        self.glCullFace = self._bind_legacy("glCullFace", None, [GLenum])
        self.glFrontFace = self._bind_legacy("glFrontFace", None, [GLenum])
        self.glBlendFunc = self._bind_legacy("glBlendFunc", None, [GLenum, GLenum])
        self.glDrawArrays = self._bind_legacy("glDrawArrays", None, [GLenum, GLint, GLsizei])
        self.glDrawElements = self._bind_legacy("glDrawElements", None, [GLenum, GLsizei, GLenum, GLvoid_p])
        self.glDrawBuffer = self._bind_legacy("glDrawBuffer", None, [GLenum])
        self.glReadBuffer = self._bind_legacy("glReadBuffer", None, [GLenum])
        self.glPixelStorei = self._bind_legacy("glPixelStorei", None, [GLenum, GLint])
        self.glReadPixels = self._bind_legacy(
            "glReadPixels", None, [GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, GLvoid_p]
        )
        self.glFinish = self._bind_legacy("glFinish", None, [])
        self.glFlush = self._bind_legacy("glFlush", None, [])

        # Textures (1.1)
        self.glGenTextures = self._bind_legacy("glGenTextures", None, [GLsizei, ctypes.POINTER(GLuint)])
        self.glDeleteTextures = self._bind_legacy("glDeleteTextures", None, [GLsizei, ctypes.POINTER(GLuint)])
        self.glBindTexture = self._bind_legacy("glBindTexture", None, [GLenum, GLuint])
        self.glTexImage2D = self._bind_legacy(
            "glTexImage2D",
            None,
            [GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, GLvoid_p],
        )
        self.glTexParameteri = self._bind_legacy("glTexParameteri", None, [GLenum, GLenum, GLint])
        self.glTexParameterfv = self._bind_legacy(
            "glTexParameterfv", None, [GLenum, GLenum, ctypes.POINTER(GLfloat)]
        )

        # ------------------------------------------------------------------
        # 2. Modern OpenGL 2.0–4.6 functions fetched via wglGetProcAddress
        # ------------------------------------------------------------------
        self.glActiveTexture = self._bind_ext("glActiveTexture", None, [GLenum])

        # Shaders & Programs
        self.glCreateShader = self._bind_ext("glCreateShader", GLuint, [GLenum])
        self.glShaderSource = self._bind_ext(
            "glShaderSource",
            None,
            [GLuint, GLsizei, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(GLint)],
        )
        self.glCompileShader = self._bind_ext("glCompileShader", None, [GLuint])
        self.glGetShaderiv = self._bind_ext("glGetShaderiv", None, [GLuint, GLenum, ctypes.POINTER(GLint)])
        self.glGetShaderInfoLog = self._bind_ext(
            "glGetShaderInfoLog", None, [GLuint, GLsizei, ctypes.POINTER(GLsizei), ctypes.c_char_p]
        )
        self.glDeleteShader = self._bind_ext("glDeleteShader", None, [GLuint])

        self.glCreateProgram = self._bind_ext("glCreateProgram", GLuint, [])
        self.glAttachShader = self._bind_ext("glAttachShader", None, [GLuint, GLuint])
        self.glLinkProgram = self._bind_ext("glLinkProgram", None, [GLuint])
        self.glGetProgramiv = self._bind_ext("glGetProgramiv", None, [GLuint, GLenum, ctypes.POINTER(GLint)])
        self.glGetProgramInfoLog = self._bind_ext(
            "glGetProgramInfoLog", None, [GLuint, GLsizei, ctypes.POINTER(GLsizei), ctypes.c_char_p]
        )
        self.glUseProgram = self._bind_ext("glUseProgram", None, [GLuint])
        self.glDeleteProgram = self._bind_ext("glDeleteProgram", None, [GLuint])

        # Uniforms
        self.glGetUniformLocation = self._bind_ext("glGetUniformLocation", GLint, [GLuint, ctypes.c_char_p])
        self.glUniform1i = self._bind_ext("glUniform1i", None, [GLint, GLint])
        self.glUniform1f = self._bind_ext("glUniform1f", None, [GLint, GLfloat])
        self.glUniform2f = self._bind_ext("glUniform2f", None, [GLint, GLfloat, GLfloat])
        self.glUniform3f = self._bind_ext("glUniform3f", None, [GLint, GLfloat, GLfloat, GLfloat])
        self.glUniform4f = self._bind_ext("glUniform4f", None, [GLint, GLfloat, GLfloat, GLfloat, GLfloat])
        self.glUniformMatrix4fv = self._bind_ext(
            "glUniformMatrix4fv", None, [GLint, GLsizei, GLboolean, ctypes.POINTER(GLfloat)]
        )

        # VAOs & VBOs
        self.glGenVertexArrays = self._bind_ext("glGenVertexArrays", None, [GLsizei, ctypes.POINTER(GLuint)])
        self.glDeleteVertexArrays = self._bind_ext("glDeleteVertexArrays", None, [GLsizei, ctypes.POINTER(GLuint)])
        self.glBindVertexArray = self._bind_ext("glBindVertexArray", None, [GLuint])

        self.glGenBuffers = self._bind_ext("glGenBuffers", None, [GLsizei, ctypes.POINTER(GLuint)])
        self.glDeleteBuffers = self._bind_ext("glDeleteBuffers", None, [GLsizei, ctypes.POINTER(GLuint)])
        self.glBindBuffer = self._bind_ext("glBindBuffer", None, [GLenum, GLuint])
        self.glBufferData = self._bind_ext("glBufferData", None, [GLenum, GLsizeiptr, GLvoid_p, GLenum])
        self.glBufferSubData = self._bind_ext("glBufferSubData", None, [GLenum, GLintptr, GLsizeiptr, GLvoid_p])

        self.glEnableVertexAttribArray = self._bind_ext("glEnableVertexAttribArray", None, [GLuint])
        self.glVertexAttribPointer = self._bind_ext(
            "glVertexAttribPointer", None, [GLuint, GLint, GLenum, GLboolean, GLsizei, GLvoid_p]
        )
        self.glVertexAttribDivisor = self._bind_ext("glVertexAttribDivisor", None, [GLuint, GLuint])
        self.glDrawElementsInstanced = self._bind_ext(
            "glDrawElementsInstanced", None, [GLenum, GLsizei, GLenum, GLvoid_p, GLsizei]
        )

        # Framebuffers & MRT
        self.glGenFramebuffers = self._bind_ext("glGenFramebuffers", None, [GLsizei, ctypes.POINTER(GLuint)])
        self.glDeleteFramebuffers = self._bind_ext("glDeleteFramebuffers", None, [GLsizei, ctypes.POINTER(GLuint)])
        self.glBindFramebuffer = self._bind_ext("glBindFramebuffer", None, [GLenum, GLuint])
        self.glFramebufferTexture2D = self._bind_ext(
            "glFramebufferTexture2D", None, [GLenum, GLenum, GLenum, GLuint, GLint]
        )
        self.glCheckFramebufferStatus = self._bind_ext("glCheckFramebufferStatus", GLenum, [GLenum])
        self.glDrawBuffers = self._bind_ext("glDrawBuffers", None, [GLsizei, ctypes.POINTER(GLenum)])

        # Renderbuffers
        self.glGenRenderbuffers = self._bind_ext("glGenRenderbuffers", None, [GLsizei, ctypes.POINTER(GLuint)])
        self.glDeleteRenderbuffers = self._bind_ext("glDeleteRenderbuffers", None, [GLsizei, ctypes.POINTER(GLuint)])
        self.glBindRenderbuffer = self._bind_ext("glBindRenderbuffer", None, [GLenum, GLuint])
        self.glRenderbufferStorage = self._bind_ext(
            "glRenderbufferStorage", None, [GLenum, GLenum, GLsizei, GLsizei]
        )
        self.glFramebufferRenderbuffer = self._bind_ext(
            "glFramebufferRenderbuffer", None, [GLenum, GLenum, GLenum, GLuint]
        )

    def _bind_legacy(self, name: str, restype, argtypes):
        if not self._is_win32 and self._posix_get_proc is not None:
            addr = self._posix_get_proc(name.encode("ascii"))
            if addr:
                proto = ctypes.CFUNCTYPE(restype, *argtypes)
                return proto(addr)
        fn = getattr(self._opengl32, name)
        fn.restype = restype
        fn.argtypes = argtypes
        return fn

    def _bind_ext(self, name: str, restype, argtypes):
        if self._is_win32:
            addr = self._opengl32.wglGetProcAddress(name.encode("ascii"))
            if not addr or addr in (1, 2, 3, -1):
                if hasattr(self._opengl32, name):
                    return self._bind_legacy(name, restype, argtypes)
                raise RuntimeError(f"Failed to load OpenGL 4.6 entry point: {name}")
            proto = ctypes.WINFUNCTYPE(restype, *argtypes)
            return proto(addr)

        if self._posix_get_proc is not None:
            addr = self._posix_get_proc(name.encode("ascii"))
            if addr:
                proto = ctypes.CFUNCTYPE(restype, *argtypes)
                return proto(addr)
        if hasattr(self._opengl32, name):
            fn = getattr(self._opengl32, name)
            fn.restype = restype
            fn.argtypes = argtypes
            return fn
        raise RuntimeError(f"Failed to load OpenGL entry point: {name}")

    def get_int(self, pname: int) -> int:
        val = GLint(0)
        self.glGetIntegerv(pname, ctypes.byref(val))
        return int(val.value)

    def check_error(self, label: str = "") -> None:
        err = self.glGetError()
        if err != GL_NO_ERROR:
            raise RuntimeError(f"OpenGL error 0x{err:04X} after {label}")
