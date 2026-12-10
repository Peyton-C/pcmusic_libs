"""Finding and running FFmpeg, which every module that reads or writes audio goes through."""
from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess


class FFmpegError(RuntimeError):
    """FFmpeg failed or is missing. Carries the tail of its output."""


def find_ffmpeg(explicit: str | None = None) -> str:
    """The FFmpeg to use: `explicit`, then PCMUSIC_FFMPEG, then the one on PATH.

    A binary on PATH is the right architecture by definition, which a bundled one is
    not: shipping an x86_64 build to an Apple Silicon machine is how this breaks.
    """
    return _resolve(explicit or os.environ.get("PCMUSIC_FFMPEG"))


@functools.cache
def _resolve(preferred: str | None) -> str:
    for candidate in (preferred, shutil.which("ffmpeg")):
        if candidate and _runs(candidate):
            return candidate
    raise FFmpegError("FFmpeg not found. Install it (brew install ffmpeg / apt install ffmpeg) "
                      "or set PCMUSIC_FFMPEG to its path.")


def find_ffprobe(ffmpeg: str | None = None) -> str:
    """The ffprobe that shipped alongside this FFmpeg, falling back to PATH."""
    sibling = os.path.join(os.path.dirname(find_ffmpeg(ffmpeg)), "ffprobe")
    for candidate in (sibling, shutil.which("ffprobe")):
        if candidate and _runs(candidate):
            return candidate
    raise FFmpegError("ffprobe not found. It ships with FFmpeg, so reinstalling FFmpeg should fix it.")


def _runs(path: str) -> bool:
    try:
        return subprocess.run([path, "-version"], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _failure(stderr: bytes, code: int) -> FFmpegError:
    lines = stderr.decode("utf-8", "replace").strip().splitlines()
    return FFmpegError("\n".join(lines[-12:]) or f"exit {code}")


def run(args: list[str], *, ffmpeg: str | None = None, input: bytes | None = None) -> bytes:
    """Run FFmpeg with `args` and return what it wrote to stdout. A failure raises
    FFmpegError with the end of FFmpeg's own output, rather than discarding it."""
    result = subprocess.run([find_ffmpeg(ffmpeg), "-v", "error", *args], input=input, capture_output=True)
    if result.returncode != 0:
        raise _failure(result.stderr, result.returncode)
    return result.stdout


def probe(path: str, *, ffmpeg: str | None = None) -> dict:
    """ffprobe's view of a file: its streams, and its format-level tags."""
    result = subprocess.run([find_ffprobe(ffmpeg), "-v", "error", "-show_streams", "-show_format",
                             "-of", "json", str(path)], capture_output=True)
    if result.returncode != 0:
        raise _failure(result.stderr, result.returncode)
    return json.loads(result.stdout)
