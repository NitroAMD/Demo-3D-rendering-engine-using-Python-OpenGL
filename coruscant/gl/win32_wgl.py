"""
Native Windows OpenGL 4.6 Core Profile context creation using pure `ctypes`.

Why is this educational?
------------------------
Instead of depending on GLFW, SDL2, Pygame, or PyOpenGL, we talk directly to
three Windows system DLLs:
  1. `user32.dll`  - Registers a Win32 window class and creates a hidden host window
  2. `gdi32.dll`   - Negotiates a 32-bit RGBA + 24-bit Depth Pixel Format Descriptor
  3. `opengl32.dll`- Creates a legacy WGL bootstrap context, looks up the WGL
                     extension `wglCreateContextAttribsARB`, and upgrades to a
                     true **OpenGL 4.6 Core Profile** hardware context on the GPU.

Note on 64-bit Windows ctypes safety:
All Win32 handle/pointer arguments (`HWND`, `HDC`, `HGLRC`, `HINSTANCE`) MUST
declare explicit `.argtypes` and `.restype`; otherwise `ctypes` truncates
64-bit handles to 32-bit C `int`, causing access violations or OverflowError.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
import uuid

if sys.platform == "win32":
    from ctypes import wintypes
    HGLRC = wintypes.HANDLE
else:
    wintypes = None
    HGLRC = ctypes.c_void_p

# Win32 constants
CS_OWNDC = 0x0020
WS_OVERLAPPEDWINDOW = 0x00CF0000
PFD_DOUBLEBUFFER = 0x00000001
PFD_DRAW_TO_WINDOW = 0x00000004
PFD_SUPPORT_OPENGL = 0x00000020
PFD_TYPE_RGBA = 0

# WGL_ARB_create_context constants
WGL_CONTEXT_MAJOR_VERSION_ARB = 0x2091
WGL_CONTEXT_MINOR_VERSION_ARB = 0x2092
WGL_CONTEXT_PROFILE_MASK_ARB = 0x9126
WGL_CONTEXT_CORE_PROFILE_BIT_ARB = 0x00000001

# OpenGL string query enums
GL_VENDOR = 0x1F00
GL_RENDERER = 0x1F01
GL_VERSION = 0x1F02
GL_SHADING_LANGUAGE_VERSION = 0x8B8C

if sys.platform == "win32":
    WNDPROC = ctypes.WINFUNCTYPE(
        ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
    )


    class WNDCLASSW(ctypes.Structure):
        _fields_ = [
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HANDLE),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
        ]


    class PIXELFORMATDESCRIPTOR(ctypes.Structure):
        _fields_ = [
            ("nSize", wintypes.WORD),
            ("nVersion", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("iPixelType", wintypes.BYTE),
            ("cColorBits", wintypes.BYTE),
            ("cRedBits", wintypes.BYTE),
            ("cRedShift", wintypes.BYTE),
            ("cGreenBits", wintypes.BYTE),
            ("cGreenShift", wintypes.BYTE),
            ("cBlueBits", wintypes.BYTE),
            ("cBlueShift", wintypes.BYTE),
            ("cAlphaBits", wintypes.BYTE),
            ("cAlphaShift", wintypes.BYTE),
            ("cAccumBits", wintypes.BYTE),
            ("cAccumRedBits", wintypes.BYTE),
            ("cAccumGreenBits", wintypes.BYTE),
            ("cAccumBlueBits", wintypes.BYTE),
            ("cAccumAlphaBits", wintypes.BYTE),
            ("cDepthBits", wintypes.BYTE),
            ("cStencilBits", wintypes.BYTE),
            ("cAuxBuffers", wintypes.BYTE),
            ("iLayerType", wintypes.BYTE),
            ("bReserved", wintypes.BYTE),
            ("dwLayerMask", wintypes.DWORD),
            ("dwVisibleMask", wintypes.DWORD),
            ("dwDamageMask", wintypes.DWORD),
        ]


@dataclass(frozen=True)
class GPUInfo:
    vendor: str
    renderer: str
    gl_version: str
    glsl_version: str


def _bind_win32_apis():
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    opengl32 = ctypes.windll.opengl32
    kernel32 = ctypes.windll.kernel32

    user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.DefWindowProcW.restype = ctypes.c_ssize_t

    user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
    user32.RegisterClassW.restype = wintypes.ATOM
    user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
    user32.UnregisterClassW.restype = wintypes.BOOL

    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HWND,
        wintypes.HMENU,
        wintypes.HINSTANCE,
        wintypes.LPVOID,
    ]
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    user32.DestroyWindow.restype = wintypes.BOOL
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int

    gdi32.ChoosePixelFormat.argtypes = [wintypes.HDC, ctypes.POINTER(PIXELFORMATDESCRIPTOR)]
    gdi32.ChoosePixelFormat.restype = ctypes.c_int
    gdi32.SetPixelFormat.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.POINTER(PIXELFORMATDESCRIPTOR)]
    gdi32.SetPixelFormat.restype = wintypes.BOOL

    opengl32.wglCreateContext.argtypes = [wintypes.HDC]
    opengl32.wglCreateContext.restype = HGLRC
    opengl32.wglMakeCurrent.argtypes = [wintypes.HDC, HGLRC]
    opengl32.wglMakeCurrent.restype = wintypes.BOOL
    opengl32.wglDeleteContext.argtypes = [HGLRC]
    opengl32.wglDeleteContext.restype = wintypes.BOOL
    opengl32.wglGetProcAddress.argtypes = [ctypes.c_char_p]
    opengl32.wglGetProcAddress.restype = ctypes.c_void_p
    opengl32.glGetString.argtypes = [ctypes.c_uint]
    opengl32.glGetString.restype = ctypes.c_char_p

    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE

    return user32, gdi32, opengl32, kernel32


class GLContext:
    """
    Manages a hidden Win32 window and an OpenGL 4.6 Core Profile WGL context.

    Use as a context manager:
        with GLContext(major=4, minor=6) as ctx:
            print(ctx.info)
            gl = GL46()
            ...
    """

    def __init__(self, major: int = 4, minor: int = 6, title: str = "CoruscantGL46"):
        self.major = major
        self.minor = minor
        self.title = title
        self._posix_ctx = None
        if sys.platform == "win32":
            self._user32, self._gdi32, self._opengl32, self._kernel32 = _bind_win32_apis()
        else:
            self._user32 = self._gdi32 = self._opengl32 = self._kernel32 = None
        self._class_name = f"CoruscantGL_{uuid.uuid4().hex[:12]}"
        self._hinst = None
        self._hwnd = None
        self._hdc = None
        self._hglrc = None
        self._wndproc = None  # Must stay referenced so GC does not free the callback!
        self.info: GPUInfo | None = None

    def create(self) -> "GLContext":
        if sys.platform != "win32":
            from coruscant.gl.posix_gl import create_posix_context

            self._posix_ctx = create_posix_context(major=self.major, minor=self.minor)
            p = self._posix_ctx.info
            self.info = GPUInfo(p.vendor, p.renderer, p.gl_version, p.glsl_version)
            return self

        user32, gdi32, opengl32, kernel32 = (
            self._user32,
            self._gdi32,
            self._opengl32,
            self._kernel32,
        )

        self._wndproc = WNDPROC(lambda h, m, w, l: user32.DefWindowProcW(h, m, w, l))
        self._hinst = kernel32.GetModuleHandleW(None)

        wc = WNDCLASSW(
            style=CS_OWNDC,
            lpfnWndProc=self._wndproc,
            hInstance=self._hinst,
            lpszClassName=self._class_name,
        )
        if not user32.RegisterClassW(ctypes.byref(wc)):
            raise RuntimeError("Win32 RegisterClassW failed")

        self._hwnd = user32.CreateWindowExW(
            0,
            self._class_name,
            self.title,
            WS_OVERLAPPEDWINDOW,
            0,
            0,
            64,
            64,
            None,
            None,
            self._hinst,
            None,
        )
        if not self._hwnd:
            raise RuntimeError("Win32 CreateWindowExW failed")

        self._hdc = user32.GetDC(self._hwnd)
        if not self._hdc:
            raise RuntimeError("Win32 GetDC failed")

        pfd = PIXELFORMATDESCRIPTOR(
            nSize=ctypes.sizeof(PIXELFORMATDESCRIPTOR),
            nVersion=1,
            dwFlags=PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER,
            iPixelType=PFD_TYPE_RGBA,
            cColorBits=32,
            cDepthBits=24,
            cStencilBits=8,
        )
        pf = gdi32.ChoosePixelFormat(self._hdc, ctypes.byref(pfd))
        if not pf or not gdi32.SetPixelFormat(self._hdc, pf, ctypes.byref(pfd)):
            raise RuntimeError("Win32 ChoosePixelFormat/SetPixelFormat failed")

        # Step 1: Create a temporary legacy WGL context so we can query WGL extensions.
        legacy_ctx = opengl32.wglCreateContext(self._hdc)
        if not legacy_ctx:
            raise RuntimeError("wglCreateContext failed")
        if not opengl32.wglMakeCurrent(self._hdc, legacy_ctx):
            opengl32.wglDeleteContext(legacy_ctx)
            raise RuntimeError("wglMakeCurrent (legacy) failed")

        # Step 2: Upgrade to a modern OpenGL Core Profile (e.g., 4.6 Core) via WGL_ARB_create_context.
        create_attribs_ptr = opengl32.wglGetProcAddress(b"wglCreateContextAttribsARB")
        if create_attribs_ptr:
            wglCreateContextAttribsARB = ctypes.WINFUNCTYPE(
                HGLRC, wintypes.HDC, HGLRC, ctypes.POINTER(ctypes.c_int)
            )(create_attribs_ptr)
            attribs = (ctypes.c_int * 7)(
                WGL_CONTEXT_MAJOR_VERSION_ARB,
                self.major,
                WGL_CONTEXT_MINOR_VERSION_ARB,
                self.minor,
                WGL_CONTEXT_PROFILE_MASK_ARB,
                WGL_CONTEXT_CORE_PROFILE_BIT_ARB,
                0,
            )
            core_ctx = wglCreateContextAttribsARB(self._hdc, None, attribs)
            if core_ctx:
                opengl32.wglMakeCurrent(self._hdc, core_ctx)
                opengl32.wglDeleteContext(legacy_ctx)
                self._hglrc = core_ctx
            else:
                self._hglrc = legacy_ctx
        else:
            self._hglrc = legacy_ctx

        self.info = self._query_gpu_info()
        return self

    def _query_gpu_info(self) -> GPUInfo:
        def _s(enum: int) -> str:
            raw = self._opengl32.glGetString(enum)
            return raw.decode("utf-8", errors="replace") if raw else "Unknown"

        return GPUInfo(
            vendor=_s(GL_VENDOR),
            renderer=_s(GL_RENDERER),
            gl_version=_s(GL_VERSION),
            glsl_version=_s(GL_SHADING_LANGUAGE_VERSION),
        )

    def destroy(self) -> None:
        if self._posix_ctx is not None:
            self._posix_ctx.destroy()
            self._posix_ctx = None
            return
        if self._hglrc:
            self._opengl32.wglMakeCurrent(None, None)
            self._opengl32.wglDeleteContext(self._hglrc)
            self._hglrc = None
        if self._hwnd and self._hdc:
            self._user32.ReleaseDC(self._hwnd, self._hdc)
            self._hdc = None
        if self._hwnd:
            self._user32.DestroyWindow(self._hwnd)
            self._hwnd = None
        if self._hinst:
            self._user32.UnregisterClassW(self._class_name, self._hinst)
            self._hinst = None

    def __enter__(self) -> "GLContext":
        return self.create()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.destroy()
