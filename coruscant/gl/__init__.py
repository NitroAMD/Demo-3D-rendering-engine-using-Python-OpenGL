"""
Pure-ctypes OpenGL 4.6 rendering backend for Windows (Win32 + WGL).
"""

from coruscant.gl.win32_wgl import GLContext, GPUInfo
from coruscant.gl.gl46 import GL46
from coruscant.gl.resources import Framebuffer, Mesh, ShaderProgram

__all__ = ["GLContext", "GPUInfo", "GL46", "ShaderProgram", "Mesh", "Framebuffer"]
