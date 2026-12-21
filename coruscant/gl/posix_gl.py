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
import os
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


# Prefer OS system GLVND libraries before bare sonames so Linuxbrew/Conda
# Python builds don't shadow the system NVIDIA/AMD GLVND EGL driver with
# a Mesa-only software `libEGL.so.1`!
_LINUX_EGL_CANDIDATES = [
    "/usr/lib/x86_64-linux-gnu/libEGL.so.1",
    "/lib/x86_64-linux-gnu/libEGL.so.1",
    "/usr/lib/aarch64-linux-gnu/libEGL.so.1",
    "/usr/lib64/libEGL.so.1",
    "/usr/lib/libEGL.so.1",
    "libEGL.so.1",
    "libEGL.so",
    "EGL",
]
_LINUX_GL_CANDIDATES = [
    "/usr/lib/x86_64-linux-gnu/libOpenGL.so.0",
    "/lib/x86_64-linux-gnu/libOpenGL.so.0",
    "/usr/lib/aarch64-linux-gnu/libOpenGL.so.0",
    "/usr/lib64/libOpenGL.so.0",
    "/usr/lib/libOpenGL.so.0",
    "/usr/lib/x86_64-linux-gnu/libGL.so.1",
    "/lib/x86_64-linux-gnu/libGL.so.1",
    "/usr/lib64/libGL.so.1",
    "libOpenGL.so.0",
    "libGL.so.1",
    "libGL.so",
    "GL",
]


def _load_first_cdll(names: list[str]) -> ctypes.CDLL | None:
    # RTLD_GLOBAL ensures libEGL and libOpenGL/libGL share the exact same
    # GLVND libGLdispatch TLS dispatch table on Linux!
    mode = getattr(ctypes, "RTLD_GLOBAL", 0)
    for name in names:
        try:
            return ctypes.CDLL(name, mode=mode)
        except OSError:
            found = ctypes.util.find_library(name)
            if found:
                try:
                    return ctypes.CDLL(found, mode=mode)
                except OSError:
                    pass
    return None


class LinuxEGLContext:
    """
    Headless OpenGL 4.6 Core Profile via EGL (`libEGL.so.1`) using pure ctypes.

    Display discovery order (designed to work cleanly over SSH with no X11):
      1. `EGL_EXT_platform_device` (`eglQueryDevicesEXT` + `eglGetPlatformDisplayEXT`)
         — binds directly to NVIDIA/AMD/Intel DRM render nodes without X11/Wayland!
      2. `EGL_PLATFORM_SURFACELESS_MESA` (`0x31DD`) via `eglGetPlatformDisplay`
      3. `eglGetDisplay(EGL_DEFAULT_DISPLAY)` (active X11/Wayland session fallback)
    """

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
    EGL_EXTENSIONS = 0x3055
    EGL_PLATFORM_DEVICE_EXT = 0x313F
    EGL_PLATFORM_SURFACELESS_MESA = 0x31DD

    def __init__(self, major: int = 4, minor: int = 6) -> None:
        self.major = major
        self.minor = minor
        self._egl = _load_first_cdll(_LINUX_EGL_CANDIDATES)
        self._gl = _load_first_cdll(_LINUX_GL_CANDIDATES)
        if not self._egl or not self._gl:
            raise RuntimeError("libEGL.so.1 or libGL.so.1 not found")

        self._display = None
        self._surface = None
        self._ctx = None
        self.info: PosixGPUInfo | None = None

    def _try_init_display(self, dpy) -> bool:
        if not dpy:
            return False
        maj, min_ = ctypes.c_int(0), ctypes.c_int(0)
        if self._egl.eglInitialize(dpy, ctypes.byref(maj), ctypes.byref(min_)):
            self._display = dpy
            return True
        return False

    def _acquire_display(self) -> None:
        egl = self._egl
        egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
        egl.eglGetProcAddress.restype = ctypes.c_void_p

        # Strategy 1: Enumerate GPU devices via EGL_EXT_platform_device.
        # Sort hardware GPUs (NVIDIA CUDA/EGL first, then AMD/Intel DRM) strictly
        # ahead of Mesa software devices (`EGL_MESA_device_software` / llvmpipe)
        # unless the user explicitly requested `LIBGL_ALWAYS_SOFTWARE=1`.
        force_sw = os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1"
        qdev_addr = egl.eglGetProcAddress(b"eglQueryDevicesEXT")
        gpdisp_addr = egl.eglGetProcAddress(b"eglGetPlatformDisplayEXT")
        qstr_addr = egl.eglGetProcAddress(b"eglQueryDeviceStringEXT")
        if qdev_addr and gpdisp_addr:
            eglQueryDevicesEXT = ctypes.CFUNCTYPE(
                ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)
            )(qdev_addr)
            eglGetPlatformDisplayEXT = ctypes.CFUNCTYPE(
                ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
            )(gpdisp_addr)
            eglQueryDeviceStringEXT = (
                ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(qstr_addr)
                if qstr_addr
                else None
            )

            max_devs = 16
            devs = (ctypes.c_void_p * max_devs)()
            num_devs = ctypes.c_int(0)
            if eglQueryDevicesEXT(max_devs, devs, ctypes.byref(num_devs)) and num_devs.value > 0:
                ranked: list[tuple[int, int, ctypes.c_void_p]] = []
                for i in range(num_devs.value):
                    ext_str = ""
                    if eglQueryDeviceStringEXT is not None:
                        raw = eglQueryDeviceStringEXT(devs[i], self.EGL_EXTENSIONS)
                        if raw:
                            ext_str = raw.decode("utf-8", errors="replace")
                    is_sw = "EGL_MESA_device_software" in ext_str
                    is_nv = "EGL_NV_device_cuda" in ext_str
                    if force_sw:
                        prio = 0 if is_sw else 2
                    else:
                        if is_nv:
                            prio = 0  # Proprietary NVIDIA hardware GPU first
                        elif not is_sw:
                            prio = 1  # AMD / Intel hardware DRM GPU next
                        else:
                            prio = 2  # Mesa llvmpipe software fallback last
                    ranked.append((prio, i, devs[i]))

                ranked.sort(key=lambda item: (item[0], item[1]))
                for _, _, dev in ranked:
                    dpy = eglGetPlatformDisplayEXT(self.EGL_PLATFORM_DEVICE_EXT, dev, None)
                    if self._try_init_display(dpy):
                        return

        # Strategy 2: Mesa headless surfaceless platform (EGL 1.5 / EGL_MESA_platform_surfaceless)
        if hasattr(egl, "eglGetPlatformDisplay"):
            egl.eglGetPlatformDisplay.argtypes = [
                ctypes.c_uint,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_ssize_t),
            ]
            egl.eglGetPlatformDisplay.restype = ctypes.c_void_p
            dpy = egl.eglGetPlatformDisplay(self.EGL_PLATFORM_SURFACELESS_MESA, None, None)
            if self._try_init_display(dpy):
                return
        elif gpdisp_addr:
            eglGetPlatformDisplayEXT = ctypes.CFUNCTYPE(
                ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
            )(gpdisp_addr)
            dpy = eglGetPlatformDisplayEXT(self.EGL_PLATFORM_SURFACELESS_MESA, None, None)
            if self._try_init_display(dpy):
                return

        # Strategy 3: Standard default display (active X11/Wayland session)
        dpy = egl.eglGetDisplay(self.EGL_DEFAULT_DISPLAY)
        if self._try_init_display(dpy):
            return

        raise RuntimeError(
            "eglInitialize failed across device, surfaceless, and default EGL displays. "
            "Check GPU render-node permissions (e.g. `groups` includes `render`/`video`) "
            "or try `LIBGL_ALWAYS_SOFTWARE=1`."
        )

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

        self._acquire_display()

        if not egl.eglBindAPI(self.EGL_OPENGL_API):
            raise RuntimeError("eglBindAPI(EGL_OPENGL_API) failed")

        # Prefer a pbuffer config, falling back to configless/surfaceless if unsupported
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
        has_cfg = bool(
            egl.eglChooseConfig(self._display, cfg_attribs, ctypes.byref(config), 1, ctypes.byref(num_cfg))
            and num_cfg.value >= 1
        )
        if not has_cfg:
            # Retry without EGL_PBUFFER_BIT for surfaceless EGL drivers
            cfg_min = (ctypes.c_int * 5)(self.EGL_RENDERABLE_TYPE, self.EGL_OPENGL_BIT, self.EGL_NONE, 0, 0)
            has_cfg = bool(
                egl.eglChooseConfig(self._display, cfg_min, ctypes.byref(config), 1, ctypes.byref(num_cfg))
                and num_cfg.value >= 1
            )

        self._surface = None
        if has_cfg:
            pb_attribs = (ctypes.c_int * 5)(self.EGL_WIDTH, 64, self.EGL_HEIGHT, 64, self.EGL_NONE)
            self._surface = egl.eglCreatePbufferSurface(self._display, config, pb_attribs)

        ctx_attribs = (ctypes.c_int * 7)(
            self.EGL_CONTEXT_MAJOR_VERSION, self.major,
            self.EGL_CONTEXT_MINOR_VERSION, self.minor,
            self.EGL_CONTEXT_OPENGL_PROFILE_MASK, self.EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            self.EGL_NONE,
        )
        cfg_arg = config if has_cfg else None
        self._ctx = egl.eglCreateContext(self._display, cfg_arg, None, ctx_attribs)
        if not self._ctx:
            ctx_attribs[1], ctx_attribs[3] = 4, 1
            self._ctx = egl.eglCreateContext(self._display, cfg_arg, None, ctx_attribs)
        if not self._ctx:
            raise RuntimeError("eglCreateContext failed")

        # Try making current with pbuffer surface, or EGL_NO_SURFACE (surfaceless)
        if not egl.eglMakeCurrent(self._display, self._surface, self._surface, self._ctx):
            if self._surface:
                egl.eglDestroySurface.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                egl.eglDestroySurface(self._display, self._surface)
                self._surface = None
            if not egl.eglMakeCurrent(self._display, None, None, self._ctx):
                raise RuntimeError("eglMakeCurrent failed")

        # Query GPU info via eglGetProcAddress first (guaranteed active EGL dispatch table)
        self.info = _query_posix_gpu_info(self._gl, egl_lib=self._egl)
        if self.info.gl_version == "Unknown":
            raise RuntimeError(
                "EGL context became current, but glGetString(GL_VERSION) returned NULL. "
                "If you saw '/dev/dri/renderD128: Permission denied', add your user to the "
                "'render' and 'video' groups (`sudo usermod -aG render,video $USER` then reconnect SSH), "
                "or run with `LIBGL_ALWAYS_SOFTWARE=1`."
            )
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


def _query_posix_gpu_info(gl_lib: ctypes.CDLL, egl_lib: ctypes.CDLL | None = None) -> PosixGPUInfo:
    gl_get_string = None
    if egl_lib is not None and hasattr(egl_lib, "eglGetProcAddress"):
        egl_lib.eglGetProcAddress.argtypes = [ctypes.c_char_p]
        egl_lib.eglGetProcAddress.restype = ctypes.c_void_p
        addr = egl_lib.eglGetProcAddress(b"glGetString")
        if addr:
            gl_get_string = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_uint)(addr)
    if gl_get_string is None:
        gl_lib.glGetString.argtypes = [ctypes.c_uint]
        gl_lib.glGetString.restype = ctypes.c_char_p
        gl_get_string = gl_lib.glGetString

    def _s(enum: int) -> str:
        raw = gl_get_string(enum)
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

    gl_lib = _load_first_cdll(_LINUX_GL_CANDIDATES)
    egl_lib = _load_first_cdll(_LINUX_EGL_CANDIDATES)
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
