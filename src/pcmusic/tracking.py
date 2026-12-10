"""Hearing beats and downbeats with Beat This, and fitting a grid to them.

Beat This brings torch, so it is the grid extra: add pcmusic[grid]. Everything after the
tracker is gridfit.py, which needs only numpy.
"""
from __future__ import annotations

import contextlib
import functools
import sys

import numpy as np

from . import audio, stemfile
from .gridfit import Fit, better, fit

# Beat This's own rate. Audio at any other is resampled to it on the way in.
RATE = 22_050


@functools.cache
def _tracker(device: str):
    # Imported on first use: torch takes seconds to load, and nothing else needs it
    try:
        from beat_this.inference import Audio2Beats
    except ImportError as error:
        raise RuntimeError("tracking beats needs Beat This: add pcmusic with the grid extra, "
                           "pcmusic[grid]") from error
    return Audio2Beats(checkpoint_path="final0", device=device)


def track(samples: np.ndarray, rate: int = RATE, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Beat and downbeat times in seconds, as Beat This hears them in mono audio."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    # An MCP server speaks JSON over stdout, so the first-run checkpoint download and any
    # library output must not reach it
    with contextlib.redirect_stdout(sys.stderr):
        beats, downbeats = _tracker(device)(samples, rate)
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)


def analyze(path, *, bpm: float | None = None, device: str = "cpu", ffmpeg: str | None = None) -> Fit:
    """Track a recording's mix and fit a grid to it, tempo changes and drift included. A
    supplied BPM is kept, and the grid then neither changes tempo nor follows drift.

    A stem file with a vocal stem is tracked a second time without it, and the grid its
    beats fit better is kept. The mix is what Beat This was trained on, and the drum stem
    alone misses songs carried by other parts, such as Royals. But a voice can pull it off
    the pulse where little else plays: on Kaleidoscope, piano, strings and Chappell Roan,
    it counted half the song at double time with the grid 200 to 340 ms out, and without
    the vocal held 65 to 69 BPM throughout, within 14 ms.
    """
    mix = audio.read(path, rate=RATE, channels=1, ffmpeg=ffmpeg)[:, 0]
    duration = len(mix) / RATE
    automatic = bpm is None
    found = fit(*track(mix, device=device), duration, bpm, automatic)
    if not automatic:
        return found
    try:
        names = stemfile.stream_names(path, ffmpeg=ffmpeg)
    except ValueError:
        return found
    lowered = [name.lower() for name in names]
    if "vocals" not in lowered or len(names) < 3:
        return found
    instrumental = np.zeros(len(mix), dtype=np.float32)
    for index, name in enumerate(lowered[1:], start=1):
        if name != "vocals":
            stem = audio.read(path, stream=index, rate=RATE, channels=1, ffmpeg=ffmpeg)[:len(mix), 0]
            instrumental[:len(stem)] += stem
    try:
        other = fit(*track(instrumental, device=device), duration)
    except ValueError:
        return found
    other.source = "instrumental"
    return other if better(other, found) else found
