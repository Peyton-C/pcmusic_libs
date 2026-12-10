"""Conversions between samples, seconds, frames and decibels.

Every module converts through these, never inline: a 44-sample hop at 44.1 kHz taken
as 1 ms is 0.23% short, which reads as tempo drift that is not in the music. Each takes
a number or an array and returns the same kind.
"""
from __future__ import annotations

import numpy as np


def _out(value):
    return value.item() if value.ndim == 0 else value


def db_to_gain(db):
    """Linear amplitude for a level in dB: -6 dB is about 0.5."""
    return _out(np.power(10.0, np.asarray(db, dtype=float) / 20))


def gain_to_db(gain, floor: float | None = None):
    """Level in dB for a linear amplitude, its sign ignored. Silence is -inf unless a
    floor is given, in which case nothing reads lower than it."""
    gain = np.abs(np.asarray(gain, dtype=float))
    with np.errstate(divide="ignore"):
        db = 20 * np.log10(gain)
    if floor is not None:
        db = np.maximum(db, floor)
    return _out(db)


def seconds_to_samples(seconds, rate: int):
    """The nearest sample to a time."""
    return _out(np.rint(np.asarray(seconds, dtype=float) * rate).astype(np.int64))


def samples_to_seconds(samples, rate: int):
    return _out(np.asarray(samples, dtype=float) / rate)


def frames_to_seconds(frames, hop: int, rate: int):
    """The start of each analysis frame, for frames `hop` samples apart."""
    return _out(np.asarray(frames, dtype=float) * hop / rate)
