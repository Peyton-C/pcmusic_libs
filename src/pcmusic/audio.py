"""Reading and writing audio as float32 arrays, through FFmpeg.

Audio is always an array of shape (frames, channels), float32, at the rate asked for.
Mono comes back as one column, and anything wider than asked is downmixed by FFmpeg.
"""
from __future__ import annotations

import os

import numpy as np

from . import ffmpeg as ff


def read(path, *, stream: int = 0, rate: int = 44_100, channels: int = 2,
         ffmpeg: str | None = None) -> np.ndarray:
    """One audio stream of a file, resampled to `rate`. Stream 0 of a stem file is its mix."""
    out = ff.run(["-i", str(path), "-map", f"0:a:{stream}", "-ac", str(channels), "-ar", str(rate),
                  "-f", "f32le", "-"], ffmpeg=ffmpeg)
    audio = np.frombuffer(out, dtype="<f4").reshape(-1, channels)
    if not len(audio):
        raise ValueError(f"{path}: audio stream {stream} is empty")
    # frombuffer is read-only, and callers process in place
    return audio.copy()


def write(path, audio: np.ndarray, rate: int, *, codec: str | None = None,
          args: list[str] | tuple = (), ffmpeg: str | None = None) -> str:
    """Write audio of shape (frames, channels), or one dimension for mono. FFmpeg picks
    the container from the extension. A WAV is 32-bit float unless `codec` says otherwise,
    such as pcm_s24le for a master; other containers take FFmpeg's default codec, and
    `args` carries anything more, such as a bitrate."""
    audio = np.asarray(audio, dtype="<f4")
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.ndim != 2 or not audio.shape[1]:
        raise ValueError("audio is an array of shape (frames, channels)")
    if codec is None and os.path.splitext(str(path))[1].lower() == ".wav":
        codec = "pcm_f32le"
    ff.run(["-y", "-f", "f32le", "-ar", str(rate), "-ac", str(audio.shape[1]), "-i", "-",
            *(["-c:a", codec] if codec else []), *args, str(path)],
           ffmpeg=ffmpeg, input=np.ascontiguousarray(audio).tobytes())
    return str(path)


def streams(path, *, ffmpeg: str | None = None) -> list[dict]:
    """Each audio stream's sample rate, channel count and duration in seconds, in order."""
    found = []
    for stream in ff.probe(path, ffmpeg=ffmpeg).get("streams", []):
        if stream.get("codec_type") == "audio":
            duration = stream.get("duration")
            found.append({"rate": int(stream["sample_rate"]), "channels": int(stream["channels"]),
                          "duration": float(duration) if duration else None})
    return found
