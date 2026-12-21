# Architecture & Educational Deep Dive

This document walks through how every subsystem of the **Coruscant Procedural 3D Engine** works under the hood.

---

## 1. Repository Layout

```text
coruscant/
├── render_production.py            # End-to-end production CLI orchestrator
├── coruscant/
│   ├── config.py                   # Render presets (quick, preview, production)
│   ├── math3d.py                   # Pure NumPy 4x4 matrices, projection, lookAt, banking
│   ├── gl/
│   │   ├── win32_wgl.py            # Win32 hidden window + WGL OpenGL 4.6 Core via ctypes
│   │   ├── posix_gl.py             # Linux EGL & macOS CGL OpenGL Core contexts via ctypes
│   │   ├── gl46.py                 # OpenGL 4.6 entry-point loader (WGL / EGL / macOS)
│   │   ├── resources.py            # ShaderProgram, Mesh (VAO/VBO/EBO), Framebuffer (MRT)
│   │   └── renderer.py             # 5-pass cinematic GPU pipeline + 4x temporal accumulation
│   ├── shaders/                    # Standalone GLSL 4.60 shaders (all 7 effects)
│   ├── scene/
│   │   ├── primitives.py           # Vectorized unit templates & procedural spaceship mesh
│   │   ├── city.py                 # Procedural megacity generator (~969k triangles)
│   │   └── animation.py            # Camera (z = 21*t) & 6-lane banking traffic kinematics
│   ├── audio/
│   │   ├── dsp.py                  # FFT filters, pink noise, additive saw, Schroeder reverb
│   │   └── soundtrack.py           # Engines, Doppler, stereo pan, wind, orchestral chords
│   └── media/
│       ├── frames.py               # Pillow PNG export, exposure metrics, contact sheets
│       ├── obs_libs.py             # Discovers & loads OBS Studio FFmpeg & libx264 DLLs
│       ├── x264_encoder.py         # Direct ctypes libx264 raw H.264 encoder
│       └── ffmpeg_muxer.py         # Direct ctypes FFmpeg 8 H.264 + AAC MP4 muxer & verifier
├── examples/                       # 7 self-contained educational scripts
└── scripts/                        # PowerShell (Windows) & Bash (Linux/macOS) scripts
```

---

## 2. Native OpenGL via Pure `ctypes` (Windows, Linux & macOS)

- **Windows (`coruscant/gl/win32_wgl.py`)**: `opengl32.dll` only exposes OpenGL 1.1 symbols directly. To unlock OpenGL 4.6 Core Profile on your AMD/NVIDIA/Intel GPU without GLFW or PyOpenGL, we register a hidden Win32 window (`user32.RegisterClassW`/`CreateWindowExW`), negotiate a 32-bit RGBA + 24-bit Depth pixel format (`gdi32`), bootstrap a legacy WGL context, query `wglCreateContextAttribsARB`, upgrade to OpenGL 4.6 Core Profile, and bind modern GL functions via `wglGetProcAddress`.
- **Linux (`coruscant/gl/posix_gl.py`)**: Loads the OS's system GLVND libraries (`libEGL.so.1` + `libOpenGL.so.0` / `libGL.so.1`) with `RTLD_GLOBAL` (avoiding Linuxbrew/Conda Mesa shadowing), enumerates GPU devices via `EGL_EXT_platform_device` (prioritizing NVIDIA `EGL_NV_device_cuda` and AMD/Intel hardware DRM GPUs ahead of Mesa `EGL_MESA_device_software` / `llvmpipe`, with `EGL_PLATFORM_SURFACELESS_MESA` fallback), creates a headless OpenGL 4.6 Core Profile context, and resolves GL entry points via `eglGetProcAddress` — works cleanly on desktops and headless SSH GPU servers.
- **macOS (`coruscant/gl/posix_gl.py`)**: Uses Apple's native **CGL** (`OpenGL.framework`) to create an offscreen **OpenGL 4.1 Core Profile** context. `ShaderProgram` detects `< 4.6` and automatically adapts `#version 460 core` → `#version 410 core` at shader compile time.

---

## 3. Five-Pass Cinematic GPU Pipeline

For each frame `f`, we evaluate `samples_per_frame` (up to 4) temporal sub-samples across a 180° film shutter (`dt = 0.5 / fps`) with 4-point Halton sub-pixel projection jitter:

```text
[Pass 1: Shadow Map]  DEPTH_COMPONENT32F (2048x2048)
        │  Orthographic sun frustum tracking camera_z
        ▼
[Pass 2: HDR Scene + Velocity MRT]  RGBA16F (color) + RG16F (2D velocity) + DEPTH32F
        │  2a. Fullscreen Sky Dome (Rayleigh/Mie scattering + 5-octave FBM clouds)
        │  2b. Megacity (~969k tris) + Spaceships (PCF shadows, GGX/Fresnel specular,
        │      3D weathering noise, illuminated windows, distance/canyon haze, velocity)
        ▼
[Pass 3: Motion Blur + 4x Temporal Accumulation]  RGBA16F (additive blend, weight = 1/N)
        │  9-tap directional blur along each pixel's RG16F screen-space motion vector
        ▼
[Pass 4: HDR Bloom]  Half-res RGBA16F ping-pong FBOs
        │  Soft-knee bright-pass (> 0.95 luma) + 3x separable 9-tap Gaussian H/V blur
        ▼
[Pass 5: Tone Mapping & Gamma]  RGBA8
        │  HDR + Bloom → exposure → Narkowicz ACES Filmic → vignette → sRGB gamma
        ▼
[glReadPixels RGB24] → Pillow PNG / Contact Sheet & swscale → libx264 + AAC → MP4
```

---

## 4. Vectorized Procedural City Geometry

Our standard vertex layout is 12 `float32` values (48 bytes) per vertex:
- `location 0`: `vec3 position`
- `location 1`: `vec3 normal`
- `location 2`: `vec3 color`
- `location 3`: `vec3 material` = `(metallic, roughness, material_tag)`

`city.py` stamps unit primitive templates (`make_unit_cylinder`, `make_unit_tapered_cylinder`, `make_unit_dome`, `make_unit_box`) across thousands of towers in single NumPy broadcast operations (`_MeshBatchBuilder.add_batch`), producing ~969k triangles in ~1 second and uploading them once to GPU VRAM in a single VAO/VBO/EBO!

---

## 5. Scene-Synchronized Procedural Audio Math

Both the 3D renderer and the audio synthesizer call the exact same kinematic functions (`evaluate_camera(t)` and `TrafficSystem.evaluate_ship(spec, t)`):

1. **Doppler Shift**: At 100 Hz control rate we compute relative position $\mathbf{r} = \mathbf{p}_s - \mathbf{p}_c$ and velocity $\mathbf{v} = \mathbf{v}_s - \mathbf{v}_c$, radial speed $v_r = \hat{\mathbf{r}} \cdot \mathbf{v}$, and shifted frequency $f(t) = f_0 \frac{c}{c + v_r}$. Upsampling to 48 kHz and integrating phase $\phi[n] = 2\pi \sum_{k \le n} f[k] / f_s$ produces click-free Doppler flybys.
2. **Equal-Power Stereo Panning**: $\text{pan}(t) = \text{clamp}(\hat{\mathbf{r}} \cdot \mathbf{e}_{\text{right}}, -1, 1)$, with $g_L = \cos((\text{pan}+1)\pi/4)$ and $g_R = \sin((\text{pan}+1)\pi/4)$.
3. **Schroeder Artificial Reverb**: Four parallel damped feedback comb filters followed by two series all-pass diffusers per channel, block-vectorized in NumPy in delay-sized chunks so 20 seconds of stereo 48 kHz audio renders in a fraction of a second.

---

## 6. Zero-Install Video & Audio Encoding via OBS Studio DLLs

OBS Studio ships complete 64-bit Windows builds of **FFmpeg 8** (`avutil-60`, `swscale-9`, `swresample-6`, `avcodec-62`, `avformat-62`) and **libx264** (`libx264-164.dll`) in `C:\Program Files\obs-studio\bin\64bit`.

- `coruscant/media/x264_encoder.py` uses `x264_param_parse` + `x264_encoder_open_164` + `x264_encoder_encode` + `sws_scale` to compress NumPy RGB frames straight to a raw H.264 Annex-B elementary stream.
- `coruscant/media/ffmpeg_muxer.py` uses `avcodec` (`libx264` + `aac`), `swscale` (`RGB24 -> YUV420P`), and `avformat` (`mp4` with `+faststart`) on Windows to stream both video and audio directly into a playable `.mp4`, then re-opens the `.mp4` with `avformat_open_input` to verify stream codecs, resolution, duration, and packet counts. On Linux and macOS (where system FFmpeg versions vary across distros/Homebrew), `MP4ProductionWriter` and `verify_mp4` automatically use the system `ffmpeg` (`libx264` + `aac`) and `ffprobe` binaries for rock-solid ABI-independent encoding and verification.
