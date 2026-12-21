"""
Scene-synchronized procedural soundtrack synthesizer (100% pure NumPy).

Synthesizes all six musical & sound-design layers directly from math:
  1. Engine sounds        (harmonic oscillators + bandpass-filtered turbine noise)
  2. Doppler effects      (exact radial velocity frequency shift as ships pass camera)
  3. Stereo positioning   (3D equal-power azimuth panning relative to camera right axis)
  4. Atmospheric wind     (modulated pink/brown high-altitude canyon wind gusts)
  5. Orchestral chords    (detuned sci-fi brass/string chord progression + sub bass)
  6. Artificial reverb    (stereo Schroeder comb + all-pass reverberation)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import wave
import numpy as np

from coruscant.audio.dsp import (
    equal_power_pan,
    fft_filter,
    pink_noise,
    schroeder_reverb,
    soft_sawtooth_from_phase,
)
from coruscant.scene.animation import TrafficSystem, evaluate_camera

SPEED_OF_SOUND = 343.0  # Virtual m/s


@dataclass
class SoundtrackLayers:
    """Individual stereo float32 layers plus the mastered final mix."""

    sample_rate: int
    wind: np.ndarray  # (N, 2)
    chords: np.ndarray  # (N, 2)
    engines_dry: np.ndarray  # (N, 2)
    mix_dry: np.ndarray  # (N, 2)
    mix_final: np.ndarray  # (N, 2) after Schroeder reverb + soft limiting


def synthesize_wind(duration_s: float, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Layer 1: High-altitude canyon atmospheric wind (filtered pink noise + slow stereo gusts)."""
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)

    base_l = fft_filter(pink_noise(n, sample_rate, rng), sample_rate, low_hz=45.0, high_hz=480.0)
    base_r = fft_filter(pink_noise(n, sample_rate, rng), sample_rate, low_hz=45.0, high_hz=480.0)

    # Higher whistling gust band through skyscraper canyons
    gust_l = fft_filter(pink_noise(n, sample_rate, rng), sample_rate, low_hz=320.0, high_hz=1150.0)
    gust_r = fft_filter(pink_noise(n, sample_rate, rng), sample_rate, low_hz=320.0, high_hz=1150.0)

    env_l = 0.65 + 0.35 * np.sin(2.0 * math.pi * 0.13 * t + 0.2)
    env_r = 0.65 + 0.35 * np.sin(2.0 * math.pi * 0.11 * t + 1.9)
    gust_env = (0.5 + 0.5 * np.sin(2.0 * math.pi * 0.21 * t + 0.7)) ** 2

    left = (base_l * env_l * 0.55 + gust_l * gust_env * 0.18).astype(np.float32)
    right = (base_r * env_r * 0.55 + gust_r * gust_env * 0.18).astype(np.float32)
    return np.stack([left, right], axis=1) * 0.26


def synthesize_orchestral_chords(duration_s: float, sample_rate: int) -> np.ndarray:
    """
    Layer 2: Lush cinematic sci-fi orchestral pad progression.
    Progression (loops smoothly every 20s):
      0–5s:   D minor 9    (D2, A2, D3, F3, A3, E4)
      5–10s:  Bb major 7   (Bb1, F2, Bb2, D3, A3, F4)
      10–15s: C add 9      (C2, G2, C3, E3, G3, D4)
      15–20s: A sus4 -> Dm (A1, E2, A2, D3, A3, E4)
    Uses detuned multi-voice supersaw strings + warm brass fundamental + slow vibrato!
    """
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    chords_hz = [
        [73.42, 110.00, 146.83, 174.61, 220.00, 329.63],  # Dm9
        [58.27, 87.31, 116.54, 146.83, 220.00, 349.23],   # Bbmaj7
        [65.41, 98.00, 130.81, 164.81, 196.00, 293.66],   # Cadd9
        [55.00, 82.41, 110.00, 146.83, 220.00, 329.63],   # Asus4
    ]
    seg_dur = max(duration_s / len(chords_hz), 0.5)
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    # Detuned chorus offsets (cents -> frequency ratio) for warm symphonic ensemble width
    detunes = [(-6.0, -0.45), (-2.0, -0.15), (+2.0, +0.15), (+6.0, +0.45)]
    vibrato = 1.0 + 0.0022 * np.sin(2.0 * math.pi * 4.8 * t)

    for c_idx, notes in enumerate(chords_hz):
        t0 = c_idx * seg_dur
        t1 = (c_idx + 1) * seg_dur
        # Smooth overlapping crossfade envelope (raised cosine attack/release)
        fade = min(1.2, seg_dur * 0.35)
        env = np.clip((t - (t0 - fade * 0.4)) / fade, 0.0, 1.0) * np.clip(((t1 + fade * 0.4) - t) / fade, 0.0, 1.0)
        env = 0.5 - 0.5 * np.cos(math.pi * env)
        active = env > 1e-4
        if not np.any(active):
            continue

        ta = t[active]
        va = vibrato[active]
        ea = env[active]

        chord_l = np.zeros_like(ta)
        chord_r = np.zeros_like(ta)
        for n_i, base_f in enumerate(notes):
            # Bass notes get warmer fundamental weight; upper voices shimmer
            weight = 0.24 if n_i < 2 else 0.14
            for cents, pan in detunes:
                ratio = 2.0 ** (cents / 1200.0)
                phase = 2.0 * math.pi * (base_f * ratio) * ta * va
                # Blend warm fundamental sine + lush 4-harmonic string sawtooth
                voice = 0.55 * np.sin(phase) + 0.45 * soft_sawtooth_from_phase(phase.astype(np.float32), harmonics=4)
                ang = (pan + 1.0) * (math.pi * 0.25)
                chord_l += voice * weight * math.cos(ang)
                chord_r += voice * weight * math.sin(ang)

        left[active] += chord_l * ea
        right[active] += chord_r * ea

    # Warm orchestral low-pass filter (tames digital brightness into lush cinema strings/brass)
    l_filt = fft_filter(left.astype(np.float32), sample_rate, low_hz=32.0, high_hz=1850.0)
    r_filt = fft_filter(right.astype(np.float32), sample_rate, low_hz=32.0, high_hz=1850.0)
    return np.stack([l_filt, r_filt], axis=1) * 0.26


def synthesize_engines_doppler(
    duration_s: float,
    sample_rate: int,
    traffic: TrafficSystem,
    camera_speed: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Layer 3: Spaceship engine oscillators + filtered turbine noise with REAL
    3D Doppler pitch shifting and stereo positioning synced to the rendered ships!
    """
    n = int(round(duration_s * sample_rate))
    out = np.zeros((n, 2), dtype=np.float32)

    # Evaluate camera kinematics at control rate (100 Hz) and interpolate to audio rate (48 kHz)
    ctrl_hz = 100
    n_ctrl = max(2, int(round(duration_s * ctrl_hz)) + 1)
    t_ctrl = np.linspace(0.0, duration_s, n_ctrl, dtype=np.float64)
    t_audio = np.arange(n, dtype=np.float64) / float(sample_rate)

    cam_pos = np.empty((n_ctrl, 3), dtype=np.float64)
    cam_vel = np.empty((n_ctrl, 3), dtype=np.float64)
    cam_right = np.empty((n_ctrl, 3), dtype=np.float64)
    for i, tc in enumerate(t_ctrl):
        cs = evaluate_camera(float(tc), speed=camera_speed)
        cam_pos[i] = cs.position
        cam_vel[i] = cs.velocity
        cam_right[i] = cs.right

    # Pre-generate one filtered turbine-wash noise pool for jet roar texture
    turbine_pool = fft_filter(pink_noise(n, sample_rate, rng), sample_rate, low_hz=180.0, high_hz=2400.0)

    # Select the ships that pass closest to the camera for crisp, clear flybys (avoid muddiness)
    candidates: list[tuple[float, object]] = []
    for spec in traffic.specs:
        sx = spec.base_x + spec.weave_amp_x * np.sin(spec.weave_freq_x * t_ctrl + spec.weave_phase_x)
        sy = spec.base_y + spec.bob_amp_y * np.sin(spec.bob_freq_y * t_ctrl + spec.bob_phase_y)
        sz = spec.start_z + spec.speed_z * t_ctrl
        d = np.sqrt((sx - cam_pos[:, 0]) ** 2 + (sy - cam_pos[:, 1]) ** 2 + (sz - cam_pos[:, 2]) ** 2)
        min_d = float(np.min(d))
        if min_d < 320.0:
            candidates.append((min_d, spec))

    candidates.sort(key=lambda item: item[0])
    # Mix up to 22 closest flyby ships (plenty for rich bustling traffic without clipping!)
    for idx, (_, spec) in enumerate(candidates[:22]):
        phx = spec.weave_freq_x * t_ctrl + spec.weave_phase_x
        phy = spec.bob_freq_y * t_ctrl + spec.bob_phase_y
        sx = spec.base_x + spec.weave_amp_x * np.sin(phx)
        sy = spec.base_y + spec.bob_amp_y * np.sin(phy)
        sz = spec.start_z + spec.speed_z * t_ctrl

        svx = spec.weave_amp_x * spec.weave_freq_x * np.cos(phx)
        svy = spec.bob_amp_y * spec.bob_freq_y * np.cos(phy)
        svz = np.full_like(t_ctrl, spec.speed_z)

        rel_p = np.stack([sx - cam_pos[:, 0], sy - cam_pos[:, 1], sz - cam_pos[:, 2]], axis=1)
        rel_v = np.stack([svx - cam_vel[:, 0], svy - cam_vel[:, 1], svz - cam_vel[:, 2]], axis=1)
        dist = np.maximum(np.linalg.norm(rel_p, axis=1), 8.0)
        unit_dir = rel_p / dist[:, None]

        # Radial velocity (+ = receding -> lower pitch; - = approaching -> higher pitch!)
        v_radial = np.sum(unit_dir * rel_v, axis=1)
        doppler_ratio = SPEED_OF_SOUND / np.clip(SPEED_OF_SOUND + v_radial, 120.0, 900.0)
        freq_ctrl = spec.engine_pitch_hz * doppler_ratio

        # Distance attenuation + 3D stereo azimuth pan
        att_ctrl = 1.0 / (1.0 + (dist / 42.0) ** 1.65)
        pan_ctrl = np.clip(np.sum(unit_dir * cam_right, axis=1) * 1.15, -1.0, 1.0)

        # Upsample control curves to 48 kHz audio rate
        freq_a = np.interp(t_audio, t_ctrl, freq_ctrl)
        att_a = np.interp(t_audio, t_ctrl, att_ctrl).astype(np.float32)
        pan_a = np.interp(t_audio, t_ctrl, pan_ctrl).astype(np.float32)

        # Continuous phase integration -> click-free physical Doppler glide!
        phase = (2.0 * math.pi * np.cumsum(freq_a) / float(sample_rate)).astype(np.float32)

        # Sci-fi repulsor/ion engine timbre: detuned turbine hum + harmonic whine + filtered jet noise
        osc = (
            0.55 * np.sin(phase)
            + 0.30 * soft_sawtooth_from_phase(phase * 1.5, harmonics=4)
            + 0.15 * np.sin(phase * 3.01)
        ).astype(np.float32)
        rolled_noise = np.roll(turbine_pool, idx * 7919)
        engine_mono = (osc * 0.62 + rolled_noise * 0.45) * att_a * 0.36
        out += equal_power_pan(engine_mono, pan_a)

    return out


def synthesize_soundtrack(
    duration_s: float,
    sample_rate: int,
    traffic: TrafficSystem,
    camera_speed: float = 21.0,
    seed: int = 42,
) -> SoundtrackLayers:
    """
    Generate the complete procedural stereo soundtrack and return both the
    mastered output and every individual stem layer for educational inspection!
    """
    rng = np.random.default_rng(seed + 9001)

    wind = synthesize_wind(duration_s, sample_rate, rng)
    chords = synthesize_orchestral_chords(duration_s, sample_rate)
    engines_dry = synthesize_engines_doppler(duration_s, sample_rate, traffic, camera_speed, rng)

    mix_dry = wind + chords + engines_dry

    # Apply Schroeder artificial reverberation for grand ecumenopolis canyon acoustics
    mix_wet = schroeder_reverb(mix_dry, sample_rate=sample_rate, wet=0.34, decay=0.76)

    # Gentle fade-in (0.4s) & fade-out (0.8s)
    n = mix_wet.shape[0]
    fade_in = min(int(0.4 * sample_rate), n // 4)
    fade_out = min(int(0.8 * sample_rate), n // 3)
    if fade_in > 1:
        mix_wet[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)[:, None]
    if fade_out > 1:
        mix_wet[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)[:, None]

    # Soft mastering limiter (tanh saturation) -> lush cinema loudness without hard clipping
    peak = float(np.max(np.abs(mix_wet))) + 1e-6
    normalized = mix_wet / max(peak, 0.92) * 0.92
    mix_final = np.tanh(normalized * 1.15).astype(np.float32) * 0.90

    return SoundtrackLayers(
        sample_rate=sample_rate,
        wind=wind,
        chords=chords,
        engines_dry=engines_dry,
        mix_dry=mix_dry,
        mix_final=mix_final,
    )


def save_wav(path: Path, stereo_float: np.ndarray, sample_rate: int = 48_000) -> Path:
    """Write `(N, 2)` float32 audio in [-1, 1] to a 16-bit PCM stereo WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(stereo_float * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path
