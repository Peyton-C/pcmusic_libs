"""Levels over time: RMS in dB along the beat grid, and where a vocal stem is singing.

numpy only. The energy map, one row per bar and one column per stem, is what an
arrangement is planned from, so it stays a table of plain numbers.
"""
from __future__ import annotations

import math

import numpy as np

from .grid import Grid

# Silence, and anything under it, reads as this many dB, so a table holds only numbers
FLOOR = -90.0


def _mono(audio) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float64)
    return audio.mean(axis=1) if audio.ndim == 2 else audio


def rms_db(audio) -> float:
    """RMS level in dBFS, never under FLOOR."""
    samples = _mono(audio)
    if not len(samples):
        return FLOOR
    rms = math.sqrt(float(np.mean(samples ** 2)))
    return max(FLOOR, 20 * math.log10(rms)) if rms > 0 else FLOOR


def spans_db(audio, rate: int, times) -> np.ndarray:
    """RMS in dB between each two neighbouring times, in seconds. Before zero and past the
    end is silence."""
    samples = _mono(audio)
    square = np.concatenate([[0.0], np.cumsum(samples ** 2)])
    edges = np.clip(np.round(np.asarray(times, dtype=float) * rate).astype(int), 0, len(samples))
    sizes = np.round(np.diff(np.asarray(times, dtype=float)) * rate)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = (square[edges[1:]] - square[edges[:-1]]) / sizes
        db = 10 * np.log10(mean)
    return np.where(np.isfinite(db), np.maximum(db, FLOOR), FLOOR)


def grid_levels(audio, rate: int, grid: Grid, start: float, end: float, step: float = 1.0):
    """RMS in dB for each step along the grid from beat `start` to beat `end`, both in beats:
    a bar at a time for an energy map, a sixteenth for a close look at a splice. Return the
    beats each step starts on and their levels."""
    beats = np.arange(start, end + 1e-9, step)
    if len(beats) < 2:
        return beats[:0], np.zeros(0)
    return beats[:-1], spans_db(audio, rate, grid.time_at(beats))


def energy_map(stems: dict, rate: int, grid: Grid, duration: float) -> dict:
    """One row per bar from the bar playing at zero to the one playing at the end, one
    column per stem, RMS in dB to a tenth. Bars count from 1, with the pickup as bar 0."""
    first = grid.bar_at(0.0)
    last = grid.bar_at(max(0.0, duration - 1e-6))
    bars = np.arange(first, last + 1)
    edges = grid.time_at(np.r_[bars, last + 1] * grid.beats_per_bar - grid.beats_per_bar)
    return {
        "bars": bars.tolist(),
        "start": np.round(edges[:-1], 3).tolist(),
        "levels": {name: np.round(spans_db(audio, rate, edges), 1).tolist() for name, audio in stems.items()},
    }


# Vocal activity, from a vocal stem
FRAME = 0.1
HOP = 0.05
# Singing is within this much of the stem's loud singing, which is the 95th percentile of
# its level where it is above silence. Against the word timings of Apple's lyrics on 56
# stem files, 20 dB agreed best, and looser let in bleed from the other stems.
WITHIN = 20.0
SILENCE = -60.0
# Breaths and gaps between words shorter than this stay inside one stretch of singing
BRIDGE = 0.6
# Shorter stretches are a breath, a click or bleed from another part
SHORTEST = 0.3


def vocal_activity(vocals, rate: int, *, within: float = WITHIN, bridge: float = BRIDGE,
                   shortest: float = SHORTEST) -> list[list[float]]:
    """[start, end] seconds where a vocal stem is singing."""
    samples = _mono(vocals)
    size, hop = round(FRAME * rate), round(HOP * rate)
    if len(samples) < size:
        return []
    starts = np.arange(0, len(samples) - size + 1, hop)
    db = spans_db(samples, rate, np.c_[starts, starts + size].ravel() / rate)[::2]
    sounding = db[db > SILENCE]
    if not len(sounding):
        return []
    active = db > max(np.percentile(sounding, 95) - within, SILENCE)
    # Runs of active frames, as times: a frame counts from its centre less half a hop
    edges = np.flatnonzero(np.diff(np.r_[0, active.astype(int), 0]))
    runs = [[s * HOP, (e - 1) * HOP + FRAME] for s, e in edges.reshape(-1, 2)]
    joined: list[list[float]] = []
    for run in runs:
        if joined and run[0] - joined[-1][1] < bridge:
            joined[-1][1] = run[1]
        else:
            joined.append(run)
    duration = len(samples) / rate
    return [[round(float(s), 2), round(float(min(e, duration)), 2)] for s, e in joined if e - s >= shortest]
