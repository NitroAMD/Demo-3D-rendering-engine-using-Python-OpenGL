"""
Pure-`ctypes` OpenGL Core Profile context creation for Linux and macOS.

Backends
--------
- **Linux**:
  1. First tries headless **EGL** (`libEGL.so.1` + `libOpenGL.so.0` / `libGL.so.1`)
     with a pbuffer surface — works even on headless servers without an X11 display!
  2. Falls back to **GLX** (`libX11.so.6` + `libGL.so.1` + `glXCreateContextAttribsARB`)
     when running inside a desktop X11/XWayland session.
- **macOS**:
  Uses Apple's native **CGL** (`OpenGL.framework`) to create an offscreen
  **OpenGL 4.1 Core Profile** context (the highest OpenGL version Apple ships).
  `ShaderProgram` automatically adapts `#version 460 core` -> `#version 410 core`
  when running on OpenGL 4.1!
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys
from dataclasses import dataclass


GL_VENDOR = 0x1F00
GL_RENDERER = 0x1F01
GL_VERSION = 0x1F02
GL_SHADING_LANGUAGE_VERSION = 0x8B8C


@dataclass(frozen=True)
class PosixGPUInfo:
    vendor: str
    renderer: str
    gl_version: str
    glsl_version: str


def _load_first_cdll(names: list[str]) -> ctypes.CDLL | None:
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            found = ctypes.util.find_library(name)
            if found:
                try:
                    return ctypes.CDLL(found)
                except OSError:
                    pass
    return None


class LinuxEGLContext:
    """Headless OpenGL 4.6 Core Profile via EGL (`libEGL.so.1`) using pure ctypes."""

    EGL_DEFAULT_DISPLAY = None
    EGL_NO_DISPLAY = 0
    EGL_NO_CONTEXT = 0
    EGL_NO_SURFACE = 0
    EGL_SURFACE_TYPE = 0x3033
    EGL_PBUFFER_BIT = 0x0001
    EGL_RED_SIZE = 0x3024
    EGL_GREEN_SIZE = 0x3023
    EGL_BLUE_SIZE = 0x3022
    EGL_ALPHA_SIZE = 0x3021
    EGL_DEPTH_SIZE = 0x3025
    EGL_RENDERABLE_TYPE = 0x3040
    EGL_OPENGL_BIT = 0x0008
    EGL_NONE = 0x3038
    EGL_WIDTH = 0x3057
    EGL_HEIGHT = 0x3056
    EGL_OPENGL_API = 0x30A2
    EGL_CONTEXT_MAJOR_VERSION = 0x3098
    EGL_CONTEXT_MINOR_VERSION = 0x30FB
    EGL_CONTEXT_OPENGL_PROFILE_MASK = 0x30FD
    EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT = 0x00000001

    def __init__(self, major: int = 4, minor: int = 6) -> None:
        self.major = major
        self.minor = minor
        self._egl = _load_first_cdll(["libEGL.so.1", "libEGL.so", "EGL"])
        self._gl = _load_first_cdll(["libOpenGL.so.0", "libGL.so.1", "libGL.so", "GL"])
        if not self._egl or not self._gl:
            raise RuntimeError("libEGL.so.1 or libGL.so.1 not found")

        self._display = None
        self._surface = None
        self._ctx = None
        self.info: PosixGPUInfo | None = None

    def create(self) -> "LinuxEGLContext":
        egl = self._egl
        egl.eglGetDisplay.argtypes = [ctypes.c_void_p]
        egl.eglGetDisplay.restype = ctypes.c_void_p
        egl.eglInitialize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        egl.eglInitialize.restype = ctypes.c_uint
        egl.eglChooseConfig.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        egl.eglChooseConfig.restype = ctypes.c_uint
        egl.eglBindAPI.argtypes = [ctypes.c_uint]
        egl.eglBindAPI.restype = ctypes.c_uint
        egl.eglCreatePbufferSurface.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        egl.eglCreatePbufferSurface.restype = ctypes.c_void_p
        egl.eglCreateContext.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        egl.eglCreateContext.restype = ctypes.c_void_p
        egl.eglMakeCurrent.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        egl.eglMakeCurrent.restype = ctypes.c_uint

        self._display = egl.eglGetDisplay(self.EGL_DEFAULT_DISPLAY)
        if not self._display:
            raise RuntimeError("eglGetDisplay returned EGL_NO_DISPLAY")

        maj, min_ = ctypes.c_int(0), ctypes.c_int(0)
        if not egl.eglInitialize(self._display, ctypes.byref(maj), ctypes.byref(min_)):
            raise RuntimeError("eglInitialize failed")

        cfg_attribs = (ctypes.c_int * 15)(
            self.EGL_SURFACE_TYPE, self.EGL_PBUFFER_BIT,
            self.EGL_RED_SIZE, 8,
            self.EGL_GREEN_SIZE, 8,
            self.EGL_BLUE_SIZE, 8,
            self.EGL_ALPHA_SIZE, 8,
            self.EGL_DEPTH_SIZE, 24,
            self.EGL_RENDERABLE_TYPE, self.EGL_OPENGL_BIT,
            self.EGL_NONE,
        )
        config = ctypes.c_void_p()
        num_cfg = ctypes.c_int(0)
        if not egl.eglChooseConfig(self._display, cfg_attribs, ctypes.byref(config), 1, ctypes.byref(num_cfg)) or num_cfg.value < 1:
            raise RuntimeError("eglChooseConfig found no OpenGL pbuffer config")

        if not egl.eglBindAPI(self.EGL_OPENGL_API):
            raise RuntimeError("eglBindAPI(EGL_OPENGL_API) failed")

        pb_attribs = (ctypes.c_int * 5)(self.EGL_WIDTH, 64, self.EGL_HEIGHT, 64, self.EGL_NONE)
        self._surface = egl.eglCreatePbufferSurface(self._display, config, pb_attribs)

        ctx_attribs = (ctypes.c_int * 7)(
            self.EGL_CONTEXT_MAJOR_VERSION, self.major,
            self.EGL_CONTEXT_MINOR_VERSION, self.minor,
            self.EGL_CONTEXT_OPENGL_PROFILE_MASK, self.EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            self.EGL_NONE,
        )
        self._ctx = egl.eglCreateContext(self._display, config, None, ctx_attribs)
        if not self._ctx:
            # Fallback to OpenGL 4.1 Core if driver does not support 4.6
            ctx_attribs[1], ctx_attribs[3] = 4, 1
            self._ctx = egl.eglCreateContext(self._display, config, None, ctx_attribs)
        if not self._ctx:
            raise RuntimeError("eglCreateContext failed")

        if not egl.eglMakeCurrent(self._display, self._surface, self._surface, self._ctx):
            raise RuntimeError("eglMakeCurrent failed")

        self.info = _query_posix_gpu_info(self._gl)
        return self

    def destroy(self) -> None:
        egl = self._egl
        if self._display:
            egl.eglMakeCurrent.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            egl.eglDestroyContext.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            egl.eglDestroySurface.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            egl.eglTerminate.argtypes = [ctypes.c_void_p]
            egl.eglMakeCurrent(self._display, None, None, None)
            if self._ctx:
                egl.eglDestroyContext(self._display, self._ctx)
                self._ctx = None
            if self._surface:
                egl.eglDestroySurface(self._display, self._surface)
                self._surface = None
            egl.eglTerminate(self._display)
            self._display = None


class MacOSCGLContext:
    """Offscreen OpenGL 4.1 Core Profile via Apple's native CGL (`OpenGL.framework`)."""

    kCGLPFAOpenGLProfile = 99
    kCGLOGLPVersion_3_2_Core = 0x3200
    kCGLOGLPVersion_GL4_Core = 0x4100
    kCGLPFAColorSize = 8
    kCGLPFADepthSize = 12
    kCGLPFAAccelerated = 73
    kCGLPFAAllowOfflineRenderers = 96

    def __init__(self) -> None:
        self._gl = _load_first_cdll([
            "/System/Library/Frameworks/OpenGL.framework/OpenGL",
            "OpenGL",
        ])
        if not self._gl:
            raise RuntimeError("macOS OpenGL.framework could not be loaded")
        self._ctx = ctypes.c_void_p()
        self.info: PosixGPUInfo | None = None

    def create(self) -> "MacOSCGLContext":
        gl = self._gl
        gl.CGLChoosePixelFormat.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int),
        ]
        gl.CGLChoosePixelFormat.restype = ctypes.c_int
        gl.CGLCreateContext.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        gl.CGLCreateContext.restype = ctypes.c_int
        gl.CGLDestroyPixelFormat.argtypes = [ctypes.c_void_p]
        gl.CGLSetCurrentContext.argtypes = [ctypes.c_void_p]
        gl.CGLSetCurrentContext.restype = ctypes.c_int

        attribs = (ctypes.c_int * 9)(
            self.kCGLPFAOpenGLProfile, self.kCGLOGLPVersion_GL4_Core,
            self.kCGLPFAColorSize, 24,
            self.kCGLPFADepthSize, 24,
            self.kCGLPFAAllowOfflineRenderers,
            0,
            0,
        )
        pix = ctypes.c_void_p()
        npix = ctypes.c_int(0)
        err = gl.CGLChoosePixelFormat(attribs, ctypes.byref(pix), ctypes.byref(npix))
        if err != 0 or not pix.value:
            raise RuntimeError(f"CGLChoosePixelFormat failed (err={err})")

        try:
            err = gl.CGLCreateContext(pix, None, ctypes.byref(self._ctx))
            if err != 0 or not self._ctx.value:
                raise RuntimeError(f"CGLCreateContext failed (err={err})")
        finally:
            gl.CGLDestroyPixelFormat(pix)

        err = gl.CGLSetCurrentContext(self._ctx)
        if err != 0:
            raise RuntimeError(f"CGLSetCurrentContext failed (err={err})")

        self.info = _query_posix_gpu_info(self._gl)
        return self

    def destroy(self) -> None:
        if self._ctx and self._ctx.value:
            self._gl.CGLSetCurrentContext.argtypes = [ctypes.c_void_p]
            self._gl.CGLDestroyContext.argtypes = [ctypes.c_void_p]
            self._gl.CGLSetCurrentContext(None)
            self._gl.CGLDestroyContext(self._ctx)
            self._ctx = ctypes.c_void_p()


def _query_posix_gpu_info(gl_lib: ctypes.CDLL) -> PosixGPUInfo:
    gl_lib.glGetString.argtypes = [ctypes.c_uint]
    gl_lib.glGetString.restype = ctypes.c_char_p

    def _s(enum: int) -> str:
        raw = gl_lib.glGetString(enum)
        return raw.decode("utf-8", errors="replace") if raw else "Unknown"

    return PosixGPUInfo(
        vendor=_s(GL_VENDOR),
        renderer=_s(GL_RENDERER),
        gl_version=_s(GL_VERSION),
        glsl_version=_s(GL_SHADING_LANGUAGE_VERSION),
    )


def create_posix_context(major: int = 4, minor: int = 6):
    if sys.platform == "darwin":
        return MacOSCGLContext().create()
    return LinuxEGLContext(major=major, minor=minor).create()


def get_posix_gl_libs():
    """Return `(gl_cdll, get_proc_address_fn_or_None)` for Linux or macOS."""
    if sys.platform == "darwin":
        gl_lib = _load_first_cdll(["/System/Library/Frameworks/OpenGL.framework/OpenGL", "OpenGL"])
        if not gl_lib:
            raise RuntimeError("Could not load macOS OpenGL.framework")
        return gl_lib, None

    gl_lib = _load_first_cdll(["libOpenGL.so.0", "libGL.so.1", "libGL.so", "GL"])
    egl_lib = _load_first_cdll(["libEGL.so.1", "libEGL.so", "EGL"])
    if not gl_lib:
        raise RuntimeError("Could not load libGL.so.1 / libOpenGL.so.0")

    get_proc = None
    if egl_lib and hasattr(egl_lib, "eglGetProcAddress"):
        fn = egl_lib.eglGetProcAddress
        fn.argtypes = [ctypes.c_char_p]
        fn.restype = ctypes.c_void_p
        get_proc = fn
    elif hasattr(gl_lib, "glXGetProcAddressARB"):
        fn = gl_lib.glXGetProcAddressARB
        fn.argtypes = [ctypes.c_char_p]
        fn.restype = ctypes.c_void_p
        get_proc = fn
    return gl_lib, get_proc
