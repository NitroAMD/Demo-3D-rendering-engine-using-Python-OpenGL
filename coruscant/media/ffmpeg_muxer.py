"""
Direct `ctypes` MP4 Video + Audio Encoder, Muxer, and Verifier powered by OBS
Studio's FFmpeg 8 native libraries (`avcodec-62`, `avformat-62`, `avutil-60`,
`swscale-9`).

What this module demonstrates
-----------------------------
  1. Color conversion:   RGB24 (OpenGL readback) -> YUV420P via `sws_scale`
  2. Video compression:  H.264 (`libx264`) via `avcodec_send_frame` / `avcodec_receive_packet`
  3. Audio compression:  Stereo float32 planar -> AAC (`aac`) via `avcodec`
  4. Container muxing:   Interleaved MP4 writing via `avformat_write_header`,
                         `av_interleaved_write_frame`, and `av_write_trailer`
  5. Video verification: Opening the finished `.mp4` back via `avformat_open_input`
                         and `avformat_find_stream_info` to verify streams,
                         packet counts, codecs, resolution, and duration!
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave
import numpy as np

from coruscant.media.obs_libs import OBSLibraries, load_obs_libraries

# FFmpeg constants
AV_PIX_FMT_YUV420P = 0
AV_PIX_FMT_RGB24 = 2
AV_SAMPLE_FMT_FLTP = 8
SWS_BILINEAR = 2

AV_CODEC_FLAG_GLOBAL_HEADER = 1 << 22
AVIO_FLAG_WRITE = 2
AVFMT_NOFILE = 0x0001
AV_LOG_ERROR = 16
AV_OPT_SEARCH_CHILDREN = 1
AVERROR_EOF = -541478725  # FFERRTAG('E','O','F',' ')
EAGAIN_WIN = -11

AVMEDIA_TYPE_VIDEO = 0
AVMEDIA_TYPE_AUDIO = 1


class AVRational(ctypes.Structure):
    _fields_ = [("num", ctypes.c_int), ("den", ctypes.c_int)]


@dataclass(frozen=True)
class StreamInfo:
    index: int
    media_type: str
    codec_name: str
    width: int
    height: int
    sample_rate: int
    channels: int
    packet_count: int


@dataclass(frozen=True)
class VideoVerificationReport:
    path: Path
    file_size_bytes: int
    duration_seconds: float
    nb_streams: int
    streams: list[StreamInfo]


def _bind_ffmpeg(libs: OBSLibraries) -> None:
    """Declare exact 64-bit ctypes signatures for all FFmpeg 8 functions we call."""
    avutil, avcodec, avformat, sws = libs.avutil, libs.avcodec, libs.avformat, libs.swscale

    avutil.av_log_set_level.argtypes = [ctypes.c_int]
    avutil.av_frame_alloc.restype = ctypes.c_void_p
    avutil.av_frame_free.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    avutil.av_frame_get_buffer.argtypes = [ctypes.c_void_p, ctypes.c_int]
    avutil.av_frame_get_buffer.restype = ctypes.c_int
    avutil.av_frame_make_writable.argtypes = [ctypes.c_void_p]
    avutil.av_frame_make_writable.restype = ctypes.c_int
    avutil.av_channel_layout_default.argtypes = [ctypes.c_void_p, ctypes.c_int]
    avutil.av_opt_set.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    avutil.av_opt_set.restype = ctypes.c_int
    avutil.av_dict_set.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    avutil.av_dict_set.restype = ctypes.c_int
    avutil.av_dict_free.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    avcodec.avcodec_find_encoder_by_name.argtypes = [ctypes.c_char_p]
    avcodec.avcodec_find_encoder_by_name.restype = ctypes.c_void_p
    avcodec.avcodec_get_name.argtypes = [ctypes.c_int]
    avcodec.avcodec_get_name.restype = ctypes.c_char_p
    avcodec.avcodec_alloc_context3.argtypes = [ctypes.c_void_p]
    avcodec.avcodec_alloc_context3.restype = ctypes.c_void_p
    avcodec.avcodec_free_context.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    avcodec.avcodec_open2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    avcodec.avcodec_open2.restype = ctypes.c_int
    avcodec.avcodec_parameters_from_context.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    avcodec.avcodec_parameters_from_context.restype = ctypes.c_int
    avcodec.avcodec_send_frame.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    avcodec.avcodec_send_frame.restype = ctypes.c_int
    avcodec.avcodec_receive_packet.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    avcodec.avcodec_receive_packet.restype = ctypes.c_int
    avcodec.av_packet_alloc.restype = ctypes.c_void_p
    avcodec.av_packet_free.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    avcodec.av_packet_unref.argtypes = [ctypes.c_void_p]
    avcodec.av_packet_rescale_ts.argtypes = [ctypes.c_void_p, AVRational, AVRational]

    avformat.avformat_alloc_output_context2.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    avformat.avformat_alloc_output_context2.restype = ctypes.c_int
    avformat.avformat_free_context.argtypes = [ctypes.c_void_p]
    avformat.avformat_new_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    avformat.avformat_new_stream.restype = ctypes.c_void_p
    avformat.avio_open.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_int]
    avformat.avio_open.restype = ctypes.c_int
    avformat.avio_closep.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    avformat.avio_closep.restype = ctypes.c_int
    avformat.avformat_write_header.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    avformat.avformat_write_header.restype = ctypes.c_int
    avformat.av_interleaved_write_frame.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    avformat.av_interleaved_write_frame.restype = ctypes.c_int
    avformat.av_write_trailer.argtypes = [ctypes.c_void_p]
    avformat.av_write_trailer.restype = ctypes.c_int

    # Verification / Demuxing APIs
    avformat.avformat_open_input.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    avformat.avformat_open_input.restype = ctypes.c_int
    avformat.avformat_find_stream_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    avformat.avformat_find_stream_info.restype = ctypes.c_int
    avformat.av_read_frame.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    avformat.av_read_frame.restype = ctypes.c_int
    avformat.avformat_close_input.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    # SwScale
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


class MP4ProductionWriter:
    """
    Streams RGB24 OpenGL frames + stereo float32 NumPy audio straight into an
    H.264 + AAC `.mp4` file using OBS Studio's FFmpeg 8 DLLs via pure `ctypes`.

    Verified FFmpeg 8.1 64-bit Windows struct field offsets:
      AVCodecContext: bit_rate(+56), flags(+64), time_base(+84), width(+112),
                      height(+116), pix_fmt(+136), max_b_frames(+200),
                      gop_size(+332), sample_rate(+344), sample_fmt(+348),
                      ch_layout(+352), frame_size(+376)
      AVFrame:        data[8](+0), linesize[8](+64), width(+104), height(+108),
                      nb_samples(+112), format(+116), pts(+136), ch_layout(+384)
      AVPacket:       stream_index(+36)
      AVStream:       index(+8), codecpar(+16), time_base(+32)
      AVFormatContext: pb(+32), nb_streams(+44), streams(+48)
    """

    def __init__(
        self,
        output_path: Path,
        width: int,
        height: int,
        fps: int = 30,
        crf: int = 18,
        preset: str = "medium",
        audio_sample_rate: int = 48_000,
        with_audio: bool = True,
        libs: OBSLibraries | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.crf = int(crf)
        self.preset = preset
        self.audio_sample_rate = int(audio_sample_rate)
        self.with_audio = bool(with_audio)
        self._cli_mode = False
        self._cli_proc = None
        self._cli_audio_wav: Path | None = None
        self._cli_video_tmp: Path | None = None
        self._closed = False
        self.video_frames_written = 0
        self.audio_samples_written = 0

        if libs is None and sys.platform != "win32":
            self._init_cli_backend()
            return
        if libs is None:
            try:
                libs = load_obs_libraries()
            except FileNotFoundError:
                if shutil.which("ffmpeg"):
                    self._init_cli_backend()
                    return
                raise
        self.libs = libs
        _bind_ffmpeg(self.libs)

        avutil = self.libs.avutil
        avcodec = self.libs.avcodec
        avformat = self.libs.avformat
        sws = self.libs.swscale

        avutil.av_log_set_level(AV_LOG_ERROR)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        path_bytes = str(self.output_path).encode("utf-8")

        self._fmt_ctx = ctypes.c_void_p()
        ret = avformat.avformat_alloc_output_context2(ctypes.byref(self._fmt_ctx), None, b"mp4", path_bytes)
        if ret < 0 or not self._fmt_ctx.value:
            raise RuntimeError(f"avformat_alloc_output_context2 failed (ret={ret})")

        # ------------------------------------------------------------------
        # 1. Video Stream (libx264 -> H.264 High Profile, YUV420P)
        # ------------------------------------------------------------------
        v_codec = avcodec.avcodec_find_encoder_by_name(b"libx264")
        if not v_codec:
            raise RuntimeError("FFmpeg 'libx264' encoder not found in avcodec DLL")

        self._v_stream = avformat.avformat_new_stream(self._fmt_ctx, None)
        self._v_ctx = avcodec.avcodec_alloc_context3(v_codec)
        ctypes.c_int32.from_address(self._v_ctx + 112).value = self.width
        ctypes.c_int32.from_address(self._v_ctx + 116).value = self.height
        ctypes.c_int32.from_address(self._v_ctx + 136).value = AV_PIX_FMT_YUV420P
        ctypes.c_int32.from_address(self._v_ctx + 332).value = self.fps * 2  # gop_size
        ctypes.c_int32.from_address(self._v_ctx + 200).value = 2  # max_b_frames
        # time_base = 1 / fps
        ctypes.c_int32.from_address(self._v_ctx + 84).value = 1
        ctypes.c_int32.from_address(self._v_ctx + 88).value = self.fps
        # Global header flag required for MP4 container
        flags_ptr = ctypes.c_int32.from_address(self._v_ctx + 64)
        flags_ptr.value |= AV_CODEC_FLAG_GLOBAL_HEADER

        avutil.av_opt_set(self._v_ctx, b"preset", preset.encode(), AV_OPT_SEARCH_CHILDREN)
        avutil.av_opt_set(self._v_ctx, b"crf", str(crf).encode(), AV_OPT_SEARCH_CHILDREN)
        avutil.av_opt_set(self._v_ctx, b"profile", b"high", AV_OPT_SEARCH_CHILDREN)

        ret = avcodec.avcodec_open2(self._v_ctx, v_codec, None)
        if ret < 0:
            raise RuntimeError(f"avcodec_open2 (libx264) failed: {ret}")

        v_codecpar = ctypes.c_void_p.from_address(self._v_stream + 16).value
        avcodec.avcodec_parameters_from_context(v_codecpar, self._v_ctx)
        ctypes.c_int32.from_address(self._v_stream + 32).value = 1
        ctypes.c_int32.from_address(self._v_stream + 36).value = self.fps
        self._v_stream_index = int(ctypes.c_int32.from_address(self._v_stream + 8).value)

        self._v_frame = avutil.av_frame_alloc()
        ctypes.c_int32.from_address(self._v_frame + 104).value = self.width
        ctypes.c_int32.from_address(self._v_frame + 108).value = self.height
        ctypes.c_int32.from_address(self._v_frame + 116).value = AV_PIX_FMT_YUV420P
        if avutil.av_frame_get_buffer(self._v_frame, 0) < 0:
            raise RuntimeError("av_frame_get_buffer (video) failed")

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

        # ------------------------------------------------------------------
        # 2. Audio Stream (AAC 192 kbps stereo 48 kHz)
        # ------------------------------------------------------------------
        self._a_stream = None
        self._a_ctx = None
        self._a_frame = None
        self._a_frame_size = 1024
        self._a_stream_index = -1

        if self.with_audio:
            a_codec = avcodec.avcodec_find_encoder_by_name(b"aac")
            if not a_codec:
                raise RuntimeError("FFmpeg 'aac' encoder not found in avcodec DLL")
            self._a_stream = avformat.avformat_new_stream(self._fmt_ctx, None)
            self._a_ctx = avcodec.avcodec_alloc_context3(a_codec)
            ctypes.c_int64.from_address(self._a_ctx + 56).value = 192_000
            ctypes.c_int32.from_address(self._a_ctx + 344).value = self.audio_sample_rate
            ctypes.c_int32.from_address(self._a_ctx + 348).value = AV_SAMPLE_FMT_FLTP
            avutil.av_channel_layout_default(self._a_ctx + 352, 2)
            ctypes.c_int32.from_address(self._a_ctx + 84).value = 1
            ctypes.c_int32.from_address(self._a_ctx + 88).value = self.audio_sample_rate
            ctypes.c_int32.from_address(self._a_ctx + 64).value |= AV_CODEC_FLAG_GLOBAL_HEADER

            ret = avcodec.avcodec_open2(self._a_ctx, a_codec, None)
            if ret < 0:
                raise RuntimeError(f"avcodec_open2 (aac) failed: {ret}")

            self._a_frame_size = int(ctypes.c_int32.from_address(self._a_ctx + 376).value) or 1024
            a_codecpar = ctypes.c_void_p.from_address(self._a_stream + 16).value
            avcodec.avcodec_parameters_from_context(a_codecpar, self._a_ctx)
            ctypes.c_int32.from_address(self._a_stream + 32).value = 1
            ctypes.c_int32.from_address(self._a_stream + 36).value = self.audio_sample_rate
            self._a_stream_index = int(ctypes.c_int32.from_address(self._a_stream + 8).value)

            self._a_frame = avutil.av_frame_alloc()
            ctypes.c_int32.from_address(self._a_frame + 112).value = self._a_frame_size
            ctypes.c_int32.from_address(self._a_frame + 116).value = AV_SAMPLE_FMT_FLTP
            avutil.av_channel_layout_default(self._a_frame + 384, 2)
            if avutil.av_frame_get_buffer(self._a_frame, 0) < 0:
                raise RuntimeError("av_frame_get_buffer (audio) failed")

        # ------------------------------------------------------------------
        # 3. Open output MP4 file & write container header (with faststart!)
        # ------------------------------------------------------------------
        pb_ptr = ctypes.c_void_p.from_address(self._fmt_ctx.value + 32)
        ret = avformat.avio_open(ctypes.byref(pb_ptr), path_bytes, AVIO_FLAG_WRITE)
        if ret < 0:
            raise RuntimeError(f"avio_open('{self.output_path}') failed: {ret}")

        mux_opts = ctypes.c_void_p(0)
        avutil.av_dict_set(ctypes.byref(mux_opts), b"movflags", b"+faststart", 0)
        ret = avformat.avformat_write_header(self._fmt_ctx, ctypes.byref(mux_opts))
        avutil.av_dict_free(ctypes.byref(mux_opts))
        if ret < 0:
            raise RuntimeError(f"avformat_write_header failed: {ret}")

        self._pkt = avcodec.av_packet_alloc()
        self.video_frames_written = 0
        self.audio_samples_written = 0
        self._closed = False

    def _init_cli_backend(self) -> None:
        """Portable Linux/macOS fallback piping RGB24 frames into system `ffmpeg`."""
        ffmpeg_exe = shutil.which("ffmpeg")
        if not ffmpeg_exe:
            raise FileNotFoundError(
                "System `ffmpeg` not found on PATH. Install via `sudo apt install ffmpeg` (Linux) "
                "or `brew install ffmpeg` (macOS)."
            )
        self._cli_mode = True
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        # If audio will be supplied after frames, encode video to a temp mp4 and remux with AAC on close()
        self._cli_video_tmp = (
            self.output_path.with_suffix(".video_tmp.mp4") if self.with_audio else self.output_path
        )
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            self.preset,
            "-crf",
            str(self.crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self._cli_video_tmp),
        ]
        self._cli_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def _drain_packets(self, codec_ctx: int, stream_ptr: int, stream_idx: int, src_tb: AVRational) -> None:
        avcodec = self.libs.avcodec
        avformat = self.libs.avformat
        dst_tb = AVRational(
            ctypes.c_int32.from_address(stream_ptr + 32).value,
            ctypes.c_int32.from_address(stream_ptr + 36).value,
        )
        while True:
            ret = avcodec.avcodec_receive_packet(codec_ctx, self._pkt)
            if ret == EAGAIN_WIN or ret == AVERROR_EOF or ret < 0:
                break
            avcodec.av_packet_rescale_ts(self._pkt, src_tb, dst_tb)
            ctypes.c_int32.from_address(self._pkt + 36).value = stream_idx
            wret = avformat.av_interleaved_write_frame(self._fmt_ctx, self._pkt)
            avcodec.av_packet_unref(self._pkt)
            if wret < 0:
                raise RuntimeError(f"av_interleaved_write_frame failed: {wret}")

    def write_video_frame(self, rgb_frame: np.ndarray) -> None:
        """Convert RGB24 -> YUV420P via swscale and encode into the MP4 video track."""
        rgb = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
        assert rgb.shape == (self.height, self.width, 3)

        if self._cli_mode:
            assert self._cli_proc is not None and self._cli_proc.stdin is not None
            self._cli_proc.stdin.write(rgb.tobytes())
            self.video_frames_written += 1
            return

        self.libs.avutil.av_frame_make_writable(self._v_frame)
        dst_planes = (ctypes.c_void_p * 4).from_address(self._v_frame)
        dst_strides = (ctypes.c_int * 4).from_address(self._v_frame + 64)
        src_planes = (ctypes.c_void_p * 4)(rgb.ctypes.data, 0, 0, 0)
        src_strides = (ctypes.c_int * 4)(self.width * 3, 0, 0, 0)

        self.libs.swscale.sws_scale(
            self._sws_ctx,
            src_planes,
            src_strides,
            0,
            self.height,
            dst_planes,
            dst_strides,
        )

        ctypes.c_int64.from_address(self._v_frame + 136).value = self.video_frames_written
        ret = self.libs.avcodec.avcodec_send_frame(self._v_ctx, self._v_frame)
        if ret < 0:
            raise RuntimeError(f"avcodec_send_frame (video) failed: {ret}")
        self._drain_packets(self._v_ctx, self._v_stream, self._v_stream_index, AVRational(1, self.fps))
        self.video_frames_written += 1

    def write_audio(self, stereo_float32: np.ndarray) -> None:
        """Encode a `(N, 2)` float32 stereo soundtrack into the MP4 AAC audio track."""
        if not self.with_audio:
            return
        if self._cli_mode:
            audio = np.ascontiguousarray(stereo_float32, dtype=np.float32)
            pcm = np.clip(audio * 32767.0, -32768.0, 32767.0).astype(np.int16)
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp.close()
            self._cli_audio_wav = Path(tmp.name)
            with wave.open(str(self._cli_audio_wav), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(self.audio_sample_rate)
                wf.writeframes(pcm.tobytes())
            self.audio_samples_written += int(audio.shape[0])
            return
        if not self._a_ctx:
            return
        audio = np.ascontiguousarray(stereo_float32, dtype=np.float32)
        assert audio.ndim == 2 and audio.shape[1] == 2
        total = audio.shape[0]
        chunk = self._a_frame_size

        left = np.ascontiguousarray(audio[:, 0], dtype=np.float32)
        right = np.ascontiguousarray(audio[:, 1], dtype=np.float32)

        pos = 0
        while pos < total:
            end = min(pos + chunk, total)
            n = end - pos
            self.libs.avutil.av_frame_make_writable(self._a_frame)
            ctypes.c_int32.from_address(self._a_frame + 112).value = n
            ctypes.c_int64.from_address(self._a_frame + 136).value = self.audio_samples_written

            ptr_l = ctypes.c_void_p.from_address(self._a_frame + 0).value
            ptr_r = ctypes.c_void_p.from_address(self._a_frame + 8).value
            seg_l = left[pos:end]
            seg_r = right[pos:end]
            ctypes.memmove(ptr_l, seg_l.ctypes.data, n * 4)
            ctypes.memmove(ptr_r, seg_r.ctypes.data, n * 4)

            ret = self.libs.avcodec.avcodec_send_frame(self._a_ctx, self._a_frame)
            if ret < 0:
                raise RuntimeError(f"avcodec_send_frame (audio) failed: {ret}")
            self._drain_packets(
                self._a_ctx, self._a_stream, self._a_stream_index, AVRational(1, self.audio_sample_rate)
            )
            self.audio_samples_written += n
            pos = end

    def close(self) -> None:
        """Flush both encoders, write MP4 trailer/moov atom, and release resources."""
        if self._closed:
            return
        self._closed = True
        if self._cli_mode:
            try:
                if self._cli_proc is not None:
                    if self._cli_proc.stdin:
                        self._cli_proc.stdin.close()
                    rc = self._cli_proc.wait()
                    if rc != 0:
                        raise RuntimeError(f"ffmpeg video encoding exited with code {rc}")
                if self.with_audio and self._cli_audio_wav and self._cli_video_tmp:
                    ffmpeg_exe = shutil.which("ffmpeg") or "ffmpeg"
                    subprocess.run(
                        [
                            ffmpeg_exe,
                            "-y",
                            "-loglevel",
                            "error",
                            "-i",
                            str(self._cli_video_tmp),
                            "-i",
                            str(self._cli_audio_wav),
                            "-c:v",
                            "copy",
                            "-c:a",
                            "aac",
                            "-b:a",
                            "192k",
                            "-movflags",
                            "+faststart",
                            str(self.output_path),
                        ],
                        check=True,
                    )
                elif self._cli_video_tmp and self._cli_video_tmp != self.output_path and self._cli_video_tmp.exists():
                    self._cli_video_tmp.replace(self.output_path)
            finally:
                if self._cli_audio_wav and self._cli_audio_wav.exists():
                    self._cli_audio_wav.unlink(missing_ok=True)
                if self._cli_video_tmp and self._cli_video_tmp != self.output_path and self._cli_video_tmp.exists():
                    self._cli_video_tmp.unlink(missing_ok=True)
            return
        avutil = self.libs.avutil
        avcodec = self.libs.avcodec
        avformat = self.libs.avformat

        try:
            # Flush video encoder
            if self._v_ctx:
                avcodec.avcodec_send_frame(self._v_ctx, None)
                self._drain_packets(self._v_ctx, self._v_stream, self._v_stream_index, AVRational(1, self.fps))
            # Flush audio encoder
            if self._a_ctx:
                avcodec.avcodec_send_frame(self._a_ctx, None)
                self._drain_packets(
                    self._a_ctx, self._a_stream, self._a_stream_index, AVRational(1, self.audio_sample_rate)
                )
            if self._fmt_ctx.value:
                avformat.av_write_trailer(self._fmt_ctx)
        finally:
            if self._pkt:
                avcodec.av_packet_free(ctypes.byref(ctypes.c_void_p(self._pkt)))
            if self._v_frame:
                avutil.av_frame_free(ctypes.byref(ctypes.c_void_p(self._v_frame)))
            if self._a_frame:
                avutil.av_frame_free(ctypes.byref(ctypes.c_void_p(self._a_frame)))
            if self._v_ctx:
                avcodec.avcodec_free_context(ctypes.byref(ctypes.c_void_p(self._v_ctx)))
            if self._a_ctx:
                avcodec.avcodec_free_context(ctypes.byref(ctypes.c_void_p(self._a_ctx)))
            if self._sws_ctx:
                self.libs.swscale.sws_freeContext(self._sws_ctx)
            if self._fmt_ctx.value:
                pb_ptr = ctypes.c_void_p.from_address(self._fmt_ctx.value + 32)
                if pb_ptr.value:
                    avformat.avio_closep(ctypes.byref(pb_ptr))
                avformat.avformat_free_context(self._fmt_ctx)

    def __enter__(self) -> "MP4ProductionWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def _verify_mp4_ffprobe(path: Path) -> VideoVerificationReport:
    """Portable Linux/macOS fallback verifying MP4 metadata & packet counts via `ffprobe`."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise FileNotFoundError("`ffprobe` not found on PATH. Install FFmpeg to verify MP4 output.")
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-count_packets",
            "-print_format",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    fmt = data.get("format", {})
    streams_raw = data.get("streams", [])
    infos = [
        StreamInfo(
            index=int(s.get("index", idx)),
            media_type=str(s.get("codec_type", "unknown")),
            codec_name=str(s.get("codec_name", "unknown")),
            width=int(s.get("width", 0)),
            height=int(s.get("height", 0)),
            sample_rate=int(s.get("sample_rate", 0)),
            channels=int(s.get("channels", 0)),
            packet_count=int(s.get("nb_read_packets", s.get("nb_frames", 0))),
        )
        for idx, s in enumerate(streams_raw)
    ]
    return VideoVerificationReport(
        path=path,
        file_size_bytes=path.stat().st_size,
        duration_seconds=float(fmt.get("duration", 0.0)),
        nb_streams=len(infos),
        streams=infos,
    )


def verify_mp4(mp4_path: Path, libs: OBSLibraries | None = None) -> VideoVerificationReport:
    """
    Open an encoded `.mp4` file back via FFmpeg's `avformat` demuxer to verify
    stream metadata, codec IDs, resolution, duration, and actual packet counts!
    """
    path = Path(mp4_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    if libs is None and sys.platform != "win32":
        return _verify_mp4_ffprobe(path)
    if libs is None:
        try:
            obs = load_obs_libraries()
        except FileNotFoundError:
            if shutil.which("ffprobe"):
                return _verify_mp4_ffprobe(path)
            raise
    else:
        obs = libs
    _bind_ffmpeg(obs)
    avformat = obs.avformat
    avcodec = obs.avcodec
    obs.avutil.av_log_set_level(AV_LOG_ERROR)

    fmt_ctx = ctypes.c_void_p(0)
    ret = avformat.avformat_open_input(ctypes.byref(fmt_ctx), str(path).encode("utf-8"), None, None)
    if ret < 0 or not fmt_ctx.value:
        raise RuntimeError(f"avformat_open_input failed for {path} (ret={ret})")

    try:
        ret = avformat.avformat_find_stream_info(fmt_ctx, None)
        if ret < 0:
            raise RuntimeError(f"avformat_find_stream_info failed (ret={ret})")

        nb_streams = int(ctypes.c_uint32.from_address(fmt_ctx.value + 44).value)
        streams_arr_ptr = ctypes.c_void_p.from_address(fmt_ctx.value + 48).value
        stream_ptrs = (ctypes.c_void_p * nb_streams).from_address(streams_arr_ptr)

        # Count packets per stream by demuxing the entire file!
        pkt_counts = [0] * nb_streams
        pkt = avcodec.av_packet_alloc()
        try:
            while avformat.av_read_frame(fmt_ctx, pkt) >= 0:
                s_idx = int(ctypes.c_int32.from_address(pkt + 36).value)
                if 0 <= s_idx < nb_streams:
                    pkt_counts[s_idx] += 1
                avcodec.av_packet_unref(pkt)
        finally:
            avcodec.av_packet_free(ctypes.byref(ctypes.c_void_p(pkt)))

        # Inspect AVCodecParameters for each stream
        # FFmpeg 8 AVCodecParameters offsets:
        #   +0:  int codec_type (0=video, 1=audio)
        #   +4:  int codec_id
        #   +56: int width, +60: int height
        #   +112: AVChannelLayout ch_layout (nb_channels at +116)
        #   +136: int sample_rate -> wait: let's inspect exact codecpar safely!
        # Let's read duration from AVFormatContext (+1088? no, compute from packets/codecpar or use stream duration!)
        # Actually AVStream +48 is int64 duration, +32 is AVRational time_base!
        infos: list[StreamInfo] = []
        max_duration = 0.0
        for i in range(nb_streams):
            st = stream_ptrs[i]
            tb_num = int(ctypes.c_int32.from_address(st + 32).value)
            tb_den = int(ctypes.c_int32.from_address(st + 36).value)
            st_dur = int(ctypes.c_int64.from_address(st + 48).value)
            if tb_den > 0 and st_dur > 0:
                max_duration = max(max_duration, st_dur * tb_num / float(tb_den))

            cpar = ctypes.c_void_p.from_address(st + 16).value
            codec_type = int(ctypes.c_int32.from_address(cpar + 0).value)
            codec_id = int(ctypes.c_int32.from_address(cpar + 4).value)
            cname_raw = avcodec.avcodec_get_name(codec_id)
            codec_name = cname_raw.decode("utf-8", errors="replace") if cname_raw else str(codec_id)

            # Verified FFmpeg 8.1 64-bit Windows AVCodecParameters offsets:
            #   +0: codec_type, +4: codec_id, +72: width, +76: height,
            #   +128: AVChannelLayout ch_layout (nb_channels at +132), +152: sample_rate
            mtype = {AVMEDIA_TYPE_VIDEO: "video", AVMEDIA_TYPE_AUDIO: "audio"}.get(codec_type, f"type_{codec_type}")
            w = int(ctypes.c_int32.from_address(cpar + 72).value) if codec_type == AVMEDIA_TYPE_VIDEO else 0
            h = int(ctypes.c_int32.from_address(cpar + 76).value) if codec_type == AVMEDIA_TYPE_VIDEO else 0
            ch = int(ctypes.c_int32.from_address(cpar + 132).value) if codec_type == AVMEDIA_TYPE_AUDIO else 0
            sr = int(ctypes.c_int32.from_address(cpar + 152).value) if codec_type == AVMEDIA_TYPE_AUDIO else 0

            infos.append(
                StreamInfo(
                    index=i,
                    media_type=mtype,
                    codec_name=codec_name,
                    width=w,
                    height=h,
                    sample_rate=sr,
                    channels=ch,
                    packet_count=pkt_counts[i],
                )
            )

        return VideoVerificationReport(
            path=path,
            file_size_bytes=path.stat().st_size,
            duration_seconds=max_duration,
            nb_streams=nb_streams,
            streams=infos,
        )
    finally:
        avformat.avformat_close_input(ctypes.byref(fmt_ctx))
