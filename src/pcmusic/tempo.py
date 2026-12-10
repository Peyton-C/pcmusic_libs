"""Tempo arithmetic between songs.

From Crystalize, where it measures how far FUSER stretches a disc.
"""
from __future__ import annotations


def stretch_percent(own_bpm: float | None, bpm: float) -> float | None:
    """How far a song is stretched from its own tempo to `bpm`, in percent to one
    decimal place, positive when faster. Half and double time count as the same tempo,
    so 70 BPM played at 140 is not stretched. None when the song has no tempo."""
    if not own_bpm:
        return None
    best = min((own_bpm * f for f in (0.5, 1, 2)), key=lambda b: abs(bpm / b - 1))
    return round((bpm / best - 1) * 100, 1)
