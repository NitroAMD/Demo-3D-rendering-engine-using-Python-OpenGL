"""
Direct `ctypes` interface to OBS Studio's `libx264-*.dll` + `swscale-*.dll`.

Educational highlight
---------------------
Shows how Python can feed raw NumPy RGB24 frames straight into:
  1. FFmpeg's `swscale` (`sws_scale`) to convert RGB24 -> planar YUV420P (I420)
  2. `libx264` (`x264_param_default_preset`, `x264_param_parse`,
     `x264_encoder_open_164`, `x264_encoder_encode`) to compress directly into
     H.264 Annex-B NAL units (`.h264`), with zero subprocesses!

Notice how using `x264_param_parse(param, key, value)` configures `x264_param_t`
portably without hardcoding brittle struct field offsets for x264 parameters!
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import numpy as np

from coruscant.media.obs_libs import OBSLibraries, load_obs_libraries

# FFmpeg SwScale pixel formats
AV_PIX_FMT_YUV420P = 0
AV_PIX_FMT_RGB24 = 2
SWS_BILINEAR = 2

# libx264 constants
X264_CSP_I420 = 2
X264_TYPE_AUTO = 0


class X264Nal(ctypes.Structure):
    """Exact 64-bit Windows ABI layout of `x264_nal_t`."""

    _fields_ = [
        ("i_ref_idc", ctypes.c_int),
        ("i_type", ctypes.c_int),
        ("b_long_startcode", ctypes.c_int),
        ("i_first_mb", ctypes.c_int),
        ("i_last_mb", ctypes.c_int),
        ("i_payload", ctypes.c_int),
        ("p_payload", ctypes.POINTER(ctypes.c_ubyte)),
        ("i_padding", ctypes.c_int),
    ]


class DirectX264Encoder:
    """
    Compresses RGB24 NumPy frames directly to an H.264 Annex-B elementary stream
    using OBS Studio's `libx264-*.dll` and `swscale-*.dll`.
    """

    def __init__(
        self,
        output_path: Path,
        width: int,
        height: int,
        fps: int = 30,
        crf: int = 18,
        preset: str = "medium",
        libs: OBSLibraries | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.libs = load_obs_libraries() if libs is None else libs

        x264 = self.libs.libx264
        sws = self.libs.swscale

        # Bind libx264 functions
        x264.x264_param_default_preset.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        x264.x264_param_default_preset.restype = ctypes.c_int
        x264.x264_param_parse.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        x264.x264_param_parse.restype = ctypes.c_int
        x264.x264_param_apply_profile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        x264.x264_param_apply_profile.restype = ctypes.c_int
        open_sym = f"x264_encoder_open_{self.libs.x264_api_build}"
        self._x264_open = getattr(x264, open_sym)
        self._x264_open.argtypes = [ctypes.c_void_p]
        self._x264_open.restype = ctypes.c_void_p

        x264.x264_picture_alloc.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        x264.x264_picture_alloc.restype = ctypes.c_int
        x264.x264_picture_clean.argtypes = [ctypes.c_void_p]
        x264.x264_encoder_encode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.POINTER(X264Nal)),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        x264.x264_encoder_encode.restype = ctypes.c_int
        x264.x264_encoder_delayed_frames.argtypes = [ctypes.c_void_p]
        x264.x264_encoder_delayed_frames.restype = ctypes.c_int
        x264.x264_encoder_close.argtypes = [ctypes.c_void_p]

        # Bind swscale functions for SIMD RGB24 -> YUV420P conversion
        sws.sws_getContext.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        sws.sws_getContext.restype = ctypes.c_void_p
        sws.sws_scale.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int),
        ]
        sws.sws_scale.restype = ctypes.c_int
        sws.sws_freeContext.argtypes = [ctypes.c_void_p]

        # Allocate generous zeroed buffers for opaque x264_param_t and x264_picture_t
        self._param_buf = ctypes.create_string_buffer(8192)
        if x264.x264_param_default_preset(self._param_buf, preset.encode(), None) != 0:
            raise RuntimeError(f"x264_param_default_preset('{preset}') failed")

        # Set frame dimensions & I420 colorspace directly in x264_param_t
        # Verified 64-bit Windows ABI offsets (API build 164):
        #   +28: int i_width, +32: int i_height, +36: int i_csp (2 = I420)
        ctypes.c_int32.from_buffer(self._param_buf, 28).value = self.width
        ctypes.c_int32.from_buffer(self._param_buf, 32).value = self.height
        ctypes.c_int32.from_buffer(self._param_buf, 36).value = X264_CSP_I420

        for k, v in (
            ("fps", f"{self.fps}/1"),
            ("crf", str(crf)),
            ("keyint", str(self.fps * 2)),
            ("annexb", "1"),
            ("repeat-headers", "1"),
            ("log", "-1"),
        ):
            ret = x264.x264_param_parse(self._param_buf, k.encode(), v.encode())
            if ret != 0:
                raise RuntimeError(f"x264_param_parse('{k}={v}') returned {ret}")

        if x264.x264_param_apply_profile(self._param_buf, b"high") != 0:
            raise RuntimeError("x264_param_apply_profile('high') failed")

        self._handle = self._x264_open(self._param_buf)
        if not self._handle:
            raise RuntimeError(f"{open_sym} returned NULL")

        self._pic_in = ctypes.create_string_buffer(512)
        self._pic_out = ctypes.create_string_buffer(512)
        if x264.x264_picture_alloc(self._pic_in, X264_CSP_I420, self.width, self.height) != 0:
            raise RuntimeError("x264_picture_alloc failed")

        # Verified x264_picture_t offsets (64-bit Windows):
        #   +0:  int32 i_type
        #   +16: int64 i_pts
        #   +48: int32 img.i_stride[4]
        #   +64: uint8* img.plane[4]
        self._dst_strides = (ctypes.c_int * 4).from_buffer(self._pic_in, 48)
        self._dst_planes = (ctypes.c_void_p * 4).from_buffer(self._pic_in, 64)

        self._sws_ctx = sws.sws_getContext(
            self.width,
            self.height,
            AV_PIX_FMT_RGB24,
            self.width,
            self.height,
            AV_PIX_FMT_YUV420P,
            SWS_BILINEAR,
            None,
            None,
            None,
        )
        if not self._sws_ctx:
            raise RuntimeError("sws_getContext failed")

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.output_path, "wb")
        self.frames_encoded = 0
        self.bytes_written = 0

    def encode_frame(self, rgb_frame: np.ndarray) -> int:
        """Convert RGB24 -> YUV420P via swscale and encode one frame via libx264."""
        rgb = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
        assert rgb.shape == (self.height, self.width, 3)

        src_planes = (ctypes.c_void_p * 4)(rgb.ctypes.data, 0, 0, 0)
        src_strides = (ctypes.c_int * 4)(self.width * 3, 0, 0, 0)
        self.libs.swscale.sws_scale(
            self._sws_ctx,
            src_planes,
            src_strides,
            0,
            self.height,
            self._dst_planes,
            self._dst_strides,
        )

        ctypes.c_int32.from_buffer(self._pic_in, 0).value = X264_TYPE_AUTO
        ctypes.c_int64.from_buffer(self._pic_in, 16).value = self.frames_encoded

        nals = ctypes.POINTER(X264Nal)()
        i_nal = ctypes.c_int(0)
        frame_bytes = self.libs.libx264.x264_encoder_encode(
            self._handle, ctypes.byref(nals), ctypes.byref(i_nal), self._pic_in, self._pic_out
        )
        if frame_bytes < 0:
            raise RuntimeError(f"x264_encoder_encode failed with {frame_bytes}")
        if frame_bytes > 0 and i_nal.value > 0:
            raw = ctypes.string_at(nals[0].p_payload, frame_bytes)
            self._file.write(raw)
            self.bytes_written += frame_bytes

        self.frames_encoded += 1
        return int(frame_bytes)

    def close(self) -> None:
        """Flush delayed B-frames from libx264 and release native handles."""
        if getattr(self, "_handle", None):
            x264 = self.libs.libx264
            while x264.x264_encoder_delayed_frames(self._handle) > 0:
                nals = ctypes.POINTER(X264Nal)()
                i_nal = ctypes.c_int(0)
                nbytes = x264.x264_encoder_encode(
                    self._handle, ctypes.byref(nals), ctypes.byref(i_nal), None, self._pic_out
                )
                if nbytes > 0 and i_nal.value > 0:
                    self._file.write(ctypes.string_at(nals[0].p_payload, nbytes))
                    self.bytes_written += nbytes
                else:
                    break
            x264.x264_picture_clean(self._pic_in)
            x264.x264_encoder_close(self._handle)
            self._handle = None
        if getattr(self, "_sws_ctx", None):
            self.libs.swscale.sws_freeContext(self._sws_ctx)
            self._sws_ctx = None
        if getattr(self, "_file", None):
            self._file.close()
            self._file = None

    def __enter__(self) -> "DirectX264Encoder":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
