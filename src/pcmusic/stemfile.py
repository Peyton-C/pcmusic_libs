"""Reading NI stem files: which stem each audio stream is, and the streams themselves.

A .stem.mp4 holds the mix as its first audio stream and a stem in each after it. The
stems' names and colours are JSON in a moov/udta/stem box, which FFmpeg does not expose,
so the box is read here directly. bejeweled's docs/ni.md describes the format.
"""
from __future__ import annotations

import json
import struct

import numpy as np

from . import audio
from .stems import NI_SLOTS

MIX = "Mix"
_CONTAINERS = (b"moov", b"udta", b"stem")


def _child(file, start: int, end: int, wanted: bytes) -> tuple[int, int] | None:
    """The payload bounds of the first box of kind `wanted` between start and end."""
    while start + 8 <= end:
        file.seek(start)
        size, kind = struct.unpack(">I4s", file.read(8))
        payload = start + 8
        if size == 1 and payload + 8 <= end:
            size, = struct.unpack(">Q", file.read(8))
            payload += 8
        elif size == 0:
            size = end - start
        stop = start + size
        if not payload <= stop <= end:
            raise ValueError("invalid MP4 box size")
        if kind == wanted:
            return payload, stop
        start = stop
    return None


def manifest(path) -> dict | None:
    """The stem box's JSON, or None when the file has no stem box."""
    with open(path, "rb") as file:
        bounds = (0, file.seek(0, 2))
        for kind in _CONTAINERS:
            bounds = _child(file, *bounds, kind)
            if bounds is None:
                return None
        start, end = bounds
        file.seek(start)
        return json.loads(file.read(end - start).decode("utf-8"))


def stream_names(path, *, ffmpeg: str | None = None) -> tuple[str, ...]:
    """The name of each audio stream: Mix, then each stem as the stem box names it.

    A file of five streams without a stem box is taken to be in NI's order. A file of
    one stream is just a mix.
    """
    count = len(audio.streams(path, ffmpeg=ffmpeg))
    if count == 1:
        return (MIX,)
    found = manifest(path) if count > 1 else None
    if found is None:
        if count == len(NI_SLOTS) + 1:
            return (MIX, *NI_SLOTS)
        raise ValueError(f"{path}: expected one audio stream or a stem file, found {count} audio streams")
    stems = found.get("stems") if isinstance(found, dict) else None
    if not isinstance(stems, list) or len(stems) != count - 1:
        raise ValueError(f"{path}: the stem box must name {count - 1} stems for {count} audio streams")
    names = [MIX]
    for stem in stems:
        name = stem.get("name") if isinstance(stem, dict) else None
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{path}: the stem box has an empty or missing name")
        names.append(name.strip())
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError(f"{path}: the stem box repeats a name or uses the name {MIX}")
    return tuple(names)


def stem_colors(path) -> dict[str, str]:
    """Each stem's colour as the stem box gives it, by name. Empty without a stem box."""
    found = manifest(path)
    stems = found.get("stems") if isinstance(found, dict) else None
    return {s["name"].strip(): s["color"] for s in stems or []
            if isinstance(s, dict) and isinstance(s.get("name"), str) and isinstance(s.get("color"), str)}


def read_stems(path, *, rate: int = 44_100, channels: int = 2,
               ffmpeg: str | None = None) -> dict[str, np.ndarray]:
    """Every stream of a stem file by name, Mix first, each as audio.read returns it."""
    return {name: audio.read(path, stream=index, rate=rate, channels=channels, ffmpeg=ffmpeg)
            for index, name in enumerate(stream_names(path, ffmpeg=ffmpeg))}
