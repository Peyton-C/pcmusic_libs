import json
import shutil
import struct

import numpy as np
import pytest

from pcmusic import audio

RATE = 44_100

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                                  reason="needs FFmpeg")


def tone(freq: float, seconds: float = 1.0, rate: int = RATE) -> np.ndarray:
    """A stereo sine at -6 dB, left and right slightly apart so channels can be told apart."""
    t = np.arange(int(seconds * rate)) / rate
    return np.stack([0.5 * np.sin(2 * np.pi * freq * t), 0.4 * np.sin(2 * np.pi * freq * t)], axis=1)


def _box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def add_stem_box(path, metadata: dict) -> None:
    """Put a stem box in moov/udta of an MP4 FFmpeg wrote, where moov is the last box
    and udta the last in moov, by appending it and growing both."""
    data = bytearray(open(path, "rb").read())
    start = 0
    while start < len(data):
        size, kind = struct.unpack(">I4s", data[start:start + 8])
        if kind == b"moov":
            break
        start += size
    assert start + size == len(data), "moov must be the last box"
    moov = start
    child = moov + 8
    while child < moov + size:
        child_size, child_kind = struct.unpack(">I4s", data[child:child + 8])
        if child_kind == b"udta":
            break
        child += child_size
    stem = _box(b"stem", json.dumps(metadata).encode())
    if child < moov + size:
        assert child + child_size == len(data), "udta must be the last box in moov"
        struct.pack_into(">I", data, child, child_size + len(stem))
        data += stem
    else:
        stem = _box(b"udta", stem)
        data += stem
    struct.pack_into(">I", data, moov, size + len(stem))
    open(path, "wb").write(bytes(data))


def make_stem_file(tmp_path, names=None, *, streams: int = 5) -> str:
    """A .stem.mp4 of `streams` tones in ALAC, each a different pitch, with a stem box
    naming `names` when given."""
    inputs = []
    for i in range(streams):
        wav = tmp_path / f"s{i}.wav"
        audio.write(wav, tone(220 * (i + 1)), RATE)
        inputs += ["-i", str(wav)]
    out = tmp_path / "song.stem.mp4"
    maps = [arg for i in range(streams) for arg in ("-map", str(i))]
    audio.ff.run(["-y", *inputs, *maps, "-c:a", "alac", "-map_metadata", "-1", "-fflags", "+bitexact",
                  str(out)])
    if names is not None:
        add_stem_box(out, {"stems": [{"name": n, "color": c} for n, c in names], "version": 1})
    return str(out)
