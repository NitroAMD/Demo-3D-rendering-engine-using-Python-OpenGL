"""
Example 01: Bootstrapping OpenGL 4.6 Core Profile with Pure `ctypes`
====================================================================

Demonstrates how to talk directly to `user32.dll`, `gdi32.dll`, and
`opengl32.dll` on Windows without GLFW, SDL, Pygame, or PyOpenGL — upgrading
from a legacy WGL context to OpenGL 4.6 Core Profile on your hardware GPU
(e.g., AMD Radeon Graphics).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coruscant.gl import GL46, GLContext
from coruscant.gl.gl46 import GL_MAJOR_VERSION, GL_MAX_SAMPLES, GL_MAX_TEXTURE_SIZE, GL_MINOR_VERSION


def main() -> None:
    backend = {"win32": "Win32 + WGL", "darwin": "macOS CGL"}.get(sys.platform, "Linux EGL")
    print(f"=== Example 01: Native {backend} OpenGL 4.6 via ctypes ===")
    with GLContext(major=4, minor=6, title="Example01_OpenGL46") as ctx:
        gl = GL46()
        info = ctx.info
        print(f"  GPU Vendor   : {info.vendor}")
        print(f"  GPU Renderer : {info.renderer}")
        print(f"  GL Version   : {info.gl_version}")
        print(f"  GLSL Version : {info.glsl_version}")
        print(
            f"  Core Context : {gl.get_int(GL_MAJOR_VERSION)}.{gl.get_int(GL_MINOR_VERSION)} "
            f"| Max Texture: {gl.get_int(GL_MAX_TEXTURE_SIZE)} px "
            f"| Max MSAA Samples: {gl.get_int(GL_MAX_SAMPLES)}"
        )
        gl.check_error("context initialization")
    print("Context destroyed cleanly.")


if __name__ == "__main__":
    main()
