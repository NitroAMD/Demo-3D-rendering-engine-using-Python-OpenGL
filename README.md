# Coruscant — Procedural 3D Rendering Engine & Audio Synthesizer (Educational Repo)

A complete, runnable educational implementation of a **custom 3D sci-fi city rendering engine and procedural soundtrack synthesizer** built from scratch using **Python, NumPy, OpenGL 4.6, GLSL 4.60, ctypes, Pillow, libx264, FFmpeg native libraries (from OBS Studio), and PowerShell / Bash**.

No AI video generators, no stock footage, no Blender, no game engine, no PyOpenGL/GLFW, and no downloaded audio samples—every skyscraper, dome, skybridge, spaceship, shader pixel, camera trajectory, and musical note is generated purely from mathematics and code.

> [!TIP]
> ### Start Here: Illustrated 5-Page Comic Guide
> New to 3D rendering, triangles, GLSL shaders, or procedural cities? Read the illustrated companion comic first — click the preview below to open **[How Math Builds a 3D City in One Second (PDF)](docs/How_Math_Builds_a_3D_City_in_One_Second.pdf)** directly in GitHub:

[![How Math Builds a 3D City in One Second — Click to read the 5-page comic PDF](docs/comic_cover.jpg)](docs/How_Math_Builds_a_3D_City_in_One_Second.pdf)

<p align="center">
  <strong><a href="docs/How_Math_Builds_a_3D_City_in_One_Second.pdf">📖 Open the Full 5-Page Comic PDF (How Math Builds a 3D City in One Second)</a></strong>
</p>

---

### Rendered Output Previews

![GLSL 4.60 Shader Progression — All 7 Cinematic Effects](docs/shaders_showcase.jpg)

![Procedural City Flight Keyframes (0s to 20s, 420m travel)](docs/contact_sheet.jpg)

---

## 1. Tools & How Each One Is Used in This Repo

| Tool | Role in This Repository | Where to Look |
|---|---|---|
| **Python 3.12+** | Orchestrates the entire rendering, audio, and encoding pipeline | `render_production.py`, `coruscant/config.py` |
| **NumPy** | 3D matrices/transforms, vectorized city geometry, animation kinematics & audio DSP | `coruscant/math3d.py`, `coruscant/scene/`, `coruscant/audio/` |
| **OpenGL 4.6** | Hardware GPU rendering (Core Profile via Win32 + WGL) | `coruscant/gl/win32_wgl.py`, `coruscant/gl/gl46.py`, `coruscant/gl/renderer.py` |
| **GLSL 4.60** | All 7 cinematic lighting, atmosphere, shadow, blur, bloom & tonemap shaders | `coruscant/shaders/*.vert`, `coruscant/shaders/*.frag` |
| **ctypes** | Direct calls into Win32/WGL (`user32`, `gdi32`, `opengl32`) and OBS Studio DLLs | `coruscant/gl/win32_wgl.py`, `coruscant/media/obs_libs.py` |
| **Pillow** | Lossless PNG keyframe saving, luminance/clipping metrics, and contact sheets | `coruscant/media/frames.py` |
| **libx264** | Direct H.264 compression via OBS Studio's `libx264-*.dll` | `coruscant/media/x264_encoder.py` |
| **FFmpeg libraries** | `swscale` RGB→YUV420P, `avcodec` H.264 + AAC encoding, `avformat` MP4 mux & verify | `coruscant/media/ffmpeg_muxer.py` |
| **PowerShell / Bash** | Environment bootstrap, running educational chapters, and managing renders | `scripts/*.ps1` (Windows), `scripts/*.sh` (Linux/macOS) |

---

## 2. Procedural City Generation (~969,000 Triangles)

Instead of manually modeling thousands of buildings, `coruscant/scene/city.py` applies architectural rules in vectorized NumPy batches to generate:

- **Cylindrical skyscrapers** (multi-tier stepped pedestals, shafts, tapered crowns & light collars) + octagonal/monumental setback towers
- **Domed rooftops** (metallic Senate/temple-style hemispherical cupolas)
- **Communication antennas** (slender masts, relay rings, and glowing red aviation beacons)
- **Illuminated windows** (procedural world-space facade window grids + HDR emissive light strips)
- **Observation platforms** (cantilevered circular landing decks with glowing perimeter rings and support beams)
- **Connecting skybridges** (elevated spans linking neighboring towers, including high-altitude bridges crossing the central boulevard)

In the `production` preset, the procedural city contains **~969,000 triangles** of 3D geometry and builds in ~1 second in NumPy.

---

## 3. Cinematic Appearance (All 7 GLSL Shaders)

| Effect | GLSL Shader(s) | Purpose |
|---|---|---|
| **Atmospheric scattering** | `sky.frag`, `city.frag` | Rayleigh twilight gradient, solar Mie glow, and distance/altitude aerial haze |
| **Bloom** | `bloom_extract.frag`, `bloom_blur.frag`, `tonemap.frag` | Soft HDR glow around spaceship ion thrusters, windows, and beacons |
| **Shadow mapping** | `shadow.vert`, `shadow.frag`, `city.frag` | Orthographic directional sunlight depth map with 3×3 PCF soft shadows |
| **Specular reflections** | `city.frag` | GGX microfacet sunlight glints and Schlick Fresnel sky reflections on metal |
| **Procedural noise** | `sky.frag`, `city.frag` | 5-octave FBM volumetric sky clouds and 3D facade surface imperfections |
| **Tone mapping** | `tonemap.frag` | Narkowicz ACES Filmic HDR→LDR curve + gamma correction + anamorphic vignette |
| **Motion blur** | `city.vert`, `city.frag`, `motion_blur.frag` | Per-object screen-space velocity buffer (`RG16F` MRT) + 4× temporal shutter accumulation |

Run `examples/03_shaders_showcase.py` to generate a visual 8-panel A/B comparison image toggling each effect on one by one!

---

## 4. Mathematical Animation & Production Presets

In `coruscant/scene/animation.py`:
- The camera glides forward along the grand avenue via **`camera_z = time * 21.0`** (traveling **420 virtual meters** in 20 seconds).
- Spaceships cruise across **6 multi-altitude traffic lanes** (alternating oncoming and overtaking), weaving smoothly with **analytic banking angles** derived from lateral acceleration.

| Preset | Resolution | Frames @ FPS | Samples / Frame | City Geometry | Typical Use |
|---|---|---|---|---|---|
| `quick` | 960 × 408 | 60 @ 30 FPS (2s) | 2 | ~330k tris | Fast end-to-end verification |
| `preview` | 1280 × 544 | 150 @ 30 FPS (5s) | 4 | ~660k tris | High-quality short preview |
| `production` | **1920 × 816** | **600 @ 30 FPS (20s)** | **4** | **~969k tris** | Full cinematic production |

---

## 5. Procedural Audio Synthesis (Pure NumPy)

In `coruscant/audio/dsp.py` and `coruscant/audio/soundtrack.py`, the entire 48 kHz stereo soundtrack is synthesized mathematically from the exact same ship/camera kinematics used by the renderer:

- **Engine sounds**: Harmonic additive oscillators + bandpass-filtered turbine jet noise
- **Doppler effects**: Exact radial velocity shift $f_{\text{obs}} = f_0 \cdot \frac{c}{c + v_r}$ with continuous phase integration
- **Stereo positioning**: Equal-power azimuth panning projected onto the camera's right vector
- **Atmospheric wind**: Slowly modulated stereo pink noise & canyon gusts
- **Synthesized orchestral chords**: Detuned multi-voice sci-fi progression (`Dm9 → Bbmaj7 → Cadd9 → Asus4`)
- **Artificial reverberation**: Stereo Schroeder parallel comb + series all-pass diffuser bank

---

## Quick Start

First, clone the repository:
```bash
git clone https://github.com/NitroAMD/Demo-3D-rendering-engine-using-Python-OpenGL.git
cd Demo-3D-rendering-engine-using-Python-OpenGL
```

> **Virtual Environment:** Both `./scripts/setup.sh` and `.\scripts\setup.ps1` create `.venv/`, install `numpy` and `Pillow`, and run all scripts through `.venv` automatically — no manual `venv` activation is needed.

### Option A: Bash (Linux & macOS)

#### 0. Prerequisites
- **Linux (Ubuntu / Debian)**:
  ```bash
  sudo apt update && sudo apt install -y python3 python3-venv ffmpeg libegl1 libgl1 libopengl0
  ```
- **Linux (Fedora)**:
  ```bash
  sudo dnf install -y python3 ffmpeg mesa-libEGL mesa-libGL libglvnd-opengl
  ```
- **macOS (Homebrew)**:
  ```bash
  brew install python@3.12 ffmpeg
  ```
- **Notes for Linux & macOS**:
  - **Headless / SSH Linux GPUs**: `coruscant/gl/posix_gl.py` uses headless **EGL** via `ctypes` (no X11/Wayland server required), automatically preferring OS system GLVND libraries (`libEGL.so.1` / `libOpenGL.so.0`) and prioritizing hardware GPUs (NVIDIA / AMD / Intel) over Mesa `llvmpipe` — even when running under Linuxbrew or Conda Python.
  - **Linux SSH GPU permissions**: If running over SSH and you see `failed to open /dev/dri/renderD128: Permission denied`, add your user to the `render` and `video` groups once and reconnect SSH:
    ```bash
    sudo usermod -aG render,video $USER
    ```
  - **Software fallback (no GPU)**: Prefix commands with `LIBGL_ALWAYS_SOFTWARE=1` to render via Mesa `llvmpipe`.
  - **macOS**: Apple ships OpenGL **4.1 Core Profile** via `OpenGL.framework` (CGL). The engine automatically creates a native CGL context via `ctypes` and adapts `#version 460 core` shaders to `#version 410 core` at compile time.

#### 1. Set up the environment
```bash
chmod +x scripts/*.sh
./scripts/setup.sh
```

#### 2. Run all 7 educational examples (chapter by chapter)
```bash
./scripts/run_examples.sh
```

Or run any single example directly:
```bash
.venv/bin/python examples/01_opengl_context_ctypes.py
.venv/bin/python examples/02_procedural_city.py
.venv/bin/python examples/03_shaders_showcase.py
.venv/bin/python examples/04_animation_traffic.py
.venv/bin/python examples/05_procedural_audio.py
.venv/bin/python examples/06_frame_inspection_pillow.py
.venv/bin/python examples/07_encode_obs_dlls.py
```

#### 3. Render a complete movie (Video + Audio → Verified MP4)
```bash
# Fast 2-second test movie
./scripts/render_movie.sh --preset quick

# 5-second 1280x544 preview with 4x supersampling
./scripts/render_movie.sh --preset preview

# Full 1920x816, 600-frame, 4x supersampled cinematic production
./scripts/render_movie.sh --preset production
```

#### 4. Pulling renders from a remote Linux machine (via `scp`)
Run from your **local** machine (replacing `USER@HOST` and repo path as needed):
```bash
scp USER@HOST:~/Demo-3D-rendering-engine-using-Python-OpenGL/output/production/coruscant_production.mp4 ./
```
Or in Windows PowerShell to copy directly to your Desktop:
```powershell
scp USER@HOST:~/Demo-3D-rendering-engine-using-Python-OpenGL/output/production/coruscant_production.mp4 "$env:USERPROFILE\Desktop\"
```

---

### Option B: PowerShell (Windows)

#### 1. Set up the environment
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

#### 2. Run all 7 educational examples (chapter by chapter)
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_examples.ps1
```

Or run any single example directly:
```powershell
.\.venv\Scripts\python.exe examples\01_opengl_context_ctypes.py
.\.venv\Scripts\python.exe examples\02_procedural_city.py
.\.venv\Scripts\python.exe examples\03_shaders_showcase.py
.\.venv\Scripts\python.exe examples\04_animation_traffic.py
.\.venv\Scripts\python.exe examples\05_procedural_audio.py
.\.venv\Scripts\python.exe examples\06_frame_inspection_pillow.py
.\.venv\Scripts\python.exe examples\07_encode_obs_dlls.py
```

#### 3. Render a complete movie (Video + Audio → Verified MP4)
```powershell
# Fast 2-second test movie
powershell -ExecutionPolicy Bypass -File .\scripts\render_movie.ps1 -Preset quick

# Full 1920x816, 600-frame, 4x supersampled cinematic production
powershell -ExecutionPolicy Bypass -File .\scripts\render_movie.ps1 -Preset production
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for a deep dive into the rendering pipeline, shader equations, audio DSP math, and 64-bit Windows `ctypes` ABI design.

## License

This project is licensed under the [MIT License](LICENSE).
