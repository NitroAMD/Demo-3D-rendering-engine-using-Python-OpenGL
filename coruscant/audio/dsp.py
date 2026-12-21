"""
Pure NumPy Digital Signal Processing (DSP) building blocks:
  - Oscillators (band-limited-ish additive sawtooth, sine)
  - FFT-domain spectral filters (lowpass, bandpass, pink/brown noise) — super fast in NumPy!
  - Equal-power stereo panning
  - Schroeder algorithmic artificial reverberation (parallel comb + series all-pass filters)
"""

from __future__ import annotations

import math
import numpy as np


def fft_filter(signal: np.ndarray, sample_rate: int, low_hz: float | None = None, high_hz: float | None = None) -> np.ndarray:
    """
    Smooth frequency-domain filter implemented purely with NumPy `rfft` / `irfft`.
    Uses gentle cosine-squared transition slopes to avoid ringing artifacts.
    """
    n = signal.shape[0]
    spec = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    gain = np.ones_like(freqs, dtype=np.float64)

    if low_hz is not None and low_hz > 0.0:
        # High-pass roll-off
        gain *= 1.0 / np.sqrt(1.0 + (low_hz / np.maximum(freqs, 1e-3)) ** 4)
    if high_hz is not None and high_hz > 0.0:
        # Low-pass roll-off
        gain *= 1.0 / np.sqrt(1.0 + (freqs / high_hz) ** 4)

    return np.fft.irfft(spec * gain, n=n).astype(np.float32)


def pink_noise(num_samples: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Generate 1/f pink noise via spectral shaping in NumPy."""
    white = rng.standard_normal(num_samples).astype(np.float64)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / sample_rate)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 18.0))
    scale[0] = 0.0
    out = np.fft.irfft(spec * scale, n=num_samples)
    peak = np.max(np.abs(out)) + 1e-8
    return (out / peak).astype(np.float32)


def soft_sawtooth_from_phase(phase: np.ndarray, harmonics: int = 5) -> np.ndarray:
    """
    Additive sawtooth wave from instantaneous phase array `phase` (in radians).
    Using finite harmonics avoids aliasing during dramatic Doppler sweeps!
    """
    out = np.zeros_like(phase, dtype=np.float32)
    for k in range(1, harmonics + 1):
        out += (np.sin(k * phase) / float(k)).astype(np.float32)
    return out * (2.0 / math.pi)


def equal_power_pan(mono: np.ndarray, pan: np.ndarray | float) -> np.ndarray:
    """
    Convert mono signal `(N,)` to stereo `(N, 2)` using equal-power law.
    `pan` in [-1.0 (full left), +1.0 (full right)].
    """
    angle = (np.clip(pan, -1.0, 1.0) + 1.0) * (math.pi * 0.25)
    left = mono * np.cos(angle)
    right = mono * np.sin(angle)
    return np.stack([left, right], axis=1).astype(np.float32)


def _comb_filter(x: np.ndarray, delay_samples: int, feedback: float, damp: float = 0.28) -> np.ndarray:
    """
    Feedback comb filter with one-pole lowpass damping (block-vectorized in chunks
    of `delay_samples` so even a 20-second 48 kHz buffer runs in milliseconds!).
    """
    n = x.shape[0]
    y = np.zeros(n, dtype=np.float32)
    d = max(1, int(delay_samples))
    # Process in exact delay-sized vector slices: each chunk depends only on the previous chunk!
    y[: min(d, n)] = x[: min(d, n)]
    pos = d
    a = 1.0 - damp
    while pos < n:
        end = min(pos + d, n)
        seg_len = end - pos
        prev = y[pos - d : pos - d + seg_len]
        # Simple 2-tap damping lowpass simulates air absorption of high frequencies in large spaces
        if seg_len > 1:
            damped = a * prev + damp * np.concatenate(([prev[0]], prev[:-1]))
        else:
            damped = prev
        y[pos:end] = x[pos:end] + feedback * damped
        pos = end
    return y


def _allpass_filter(x: np.ndarray, delay_samples: int, gain: float = 0.5) -> np.ndarray:
    """Schroeder all-pass diffuser (block-vectorized in delay-sized chunks)."""
    n = x.shape[0]
    d = max(1, int(delay_samples))
    w = np.zeros(n, dtype=np.float32)
    y = np.zeros(n, dtype=np.float32)

    first = min(d, n)
    w[:first] = x[:first]
    y[:first] = -gain * w[:first]

    pos = d
    while pos < n:
        end = min(pos + d, n)
        seg_len = end - pos
        w_delayed = w[pos - d : pos - d + seg_len]
        w_cur = x[pos:end] + gain * w_delayed
        w[pos:end] = w_cur
        y[pos:end] = w_delayed - gain * w_cur
        pos = end
    return y


def schroeder_reverb(
    stereo: np.ndarray,
    sample_rate: int = 48_000,
    wet: float = 0.34,
    decay: float = 0.78,
) -> np.ndarray:
    """
    Stereo Schroeder artificial reverberator:
      4 parallel damped comb filters -> 2 cascaded all-pass diffusers per channel,
      using mutually prime delay times slightly offset between L and R for huge
      architectural canyon depth!
    """
    scale = sample_rate / 48_000.0
    comb_delays_l = [int(1687 * scale), int(1993 * scale), int(2311 * scale), int(2659 * scale)]
    comb_delays_r = [int(1721 * scale), int(2027 * scale), int(2351 * scale), int(2693 * scale)]
    ap_delays_l = [int(347 * scale), int(113 * scale)]
    ap_delays_r = [int(373 * scale), int(127 * scale)]

    wet_out = np.zeros_like(stereo, dtype=np.float32)
    for ch, (c_dels, ap_dels) in enumerate(((comb_delays_l, ap_delays_l), (comb_delays_r, ap_delays_r))):
        mono = stereo[:, ch]
        acc = np.zeros_like(mono)
        for d in c_dels:
            acc += _comb_filter(mono, d, feedback=decay)
        acc *= 0.25
        for d in ap_dels:
            acc = _allpass_filter(acc, d, gain=0.52)
        wet_out[:, ch] = acc

    return (1.0 - wet) * stereo + wet * wet_out
