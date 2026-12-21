"""
Pure NumPy procedural audio synthesis and DSP (no downloaded samples or music).
"""

from coruscant.audio.soundtrack import SoundtrackLayers, save_wav, synthesize_soundtrack

__all__ = ["SoundtrackLayers", "synthesize_soundtrack", "save_wav"]
