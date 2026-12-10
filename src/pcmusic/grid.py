"""Beat grids: recording seconds to song beats and bars, and back, across tempo changes.

Beat 0 is the first downbeat and starts bar 1. The pickup before it is bar 0, and both
beats and bars may be fractional. A grid is held as pieces, each running at one tempo
from its time and beat until the next, which is also how Serato and Mixxx store one.

The grid is Red Wine Supernova's, with bejeweled's beat times, bar lines and beat
markers added. Fitting one to tracked beats is in gridfit.py.
"""
from __future__ import annotations

import math
import numbers

import numpy as np


def _finite(value, label: str) -> float:
    # bool is a number to Python, but never a tempo or a time
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def weighted_median(values, weights) -> float:
    order = np.argsort(values)
    total = np.cumsum(np.asarray(weights, dtype=float)[order])
    return float(np.asarray(values)[order][np.searchsorted(total, total[-1] / 2)])


class Grid:
    """Recording seconds to song beats and back, across tempo changes.

    Beat 0 is beat_zero at the main BPM, which also runs before it. Each tempo change
    gives the time of the first beat at its new BPM, and beats count on across it, so
    a beat or bar keeps its meaning when a change is added later in the song. Markers,
    where the music drifts, replace those pieces with ones that follow it.
    """

    def __init__(self, bpm, beat_zero, beats_per_bar: int = 4, changes=(), markers=None):
        self.bpm = _finite(bpm, "BPM")
        if self.bpm <= 0:
            raise ValueError("BPM must be positive")
        self.beat_zero = _finite(beat_zero, "beat_zero")
        if isinstance(beats_per_bar, bool) or not isinstance(beats_per_bar, int) or beats_per_bar < 1:
            raise ValueError("beats_per_bar must be a whole number of at least 1")
        self.beats_per_bar = beats_per_bar
        self.varies = False
        for change in changes:
            if not isinstance(change, dict) or not {"time", "bpm"} <= change.keys() <= {"time", "bpm", "bar"}:
                raise ValueError('a tempo change is {"time": seconds, "bpm": tempo}, with "bar": true'
                                 " if it starts a bar")
            time = _finite(change["time"], "tempo change time")
            if not 40 <= _finite(change["bpm"], "tempo change BPM") <= 240:
                raise ValueError(f"tempo change at {time}: BPM must be between 40 and 240")
            if type(change.get("bar", False)) is not bool:
                raise ValueError(f"tempo change at {time}: bar must be true or false")
        self.changes = sorted(changes, key=lambda change: change["time"])
        # Every conversion uses the arithmetic of the single-tempo grid, beat_zero + beat * 60 / bpm,
        # so a grid without changes gives exactly the times it always did: Girl, so confusing's
        # bar lines fall on 30 fps frame boundaries in Red Wine Supernova, where one rounding
        # difference moves a cue.
        times, beats, tempos = [self.beat_zero], [0], [self.bpm]
        for change in self.changes:
            time, new_bpm = float(change["time"]), float(change["bpm"])
            # The last beat at the old tempo lasts an old beat, so the change falls on the old
            # grid's nearest beat. A change that starts a bar takes the nearest bar line instead,
            # since songs often shorten or stretch the bar where the tempo moves: bad guy's
            # outro starts two beats into a bar of the main tempo.
            anchor_time, anchor_beat = times[-1], beats[-1]
            old_beat = anchor_beat + (time - anchor_time) * tempos[-1] / 60
            unit = beats_per_bar if change.get("bar") else 1
            number = math.floor(old_beat / unit + 0.5) * unit
            # The grid meets the change from the last old beat before it, stretching or
            # shrinking the beats between to land on the change time exactly.
            last = min(number - 1, math.ceil(old_beat - 1e-9) - 1)
            if last <= anchor_beat:
                raise ValueError(f"tempo change at {time}: it must fall more than a beat after beat 0"
                                 " and the change before it")
            last_time = anchor_time + (last - anchor_beat) * 60 / tempos[-1]
            times += [last_time, time]
            beats += [last, number]
            tempos += [60 * (number - last) / (time - last_time), new_bpm]
        self.times = np.array(times, dtype=float)
        self.beats = np.array(beats, dtype=float)
        self.tempos = np.array(tempos, dtype=float)
        if markers is not None:
            self.follow(markers)

    def follow(self, markers) -> None:
        """Replace the pieces with a grid that follows the music: [time, beat] markers, each
        running at the tempo that reaches the next, and the last at the tempo before it."""
        if (not isinstance(markers, (list, tuple)) or len(markers) < 2
                or not all(isinstance(marker, (list, tuple)) and len(marker) == 2 for marker in markers)):
            raise ValueError("grid markers are a list of at least two [time, beat] pairs")
        times = np.array([_finite(time, "marker time") for time, _ in markers], dtype=float)
        beats = np.array([_finite(beat, "marker beat") for _, beat in markers], dtype=float)
        if (np.diff(times) <= 0).any() or (np.diff(beats) <= 0).any() or (beats != np.round(beats)).any():
            raise ValueError("grid markers must move forward in time and in whole beats")
        tempos = 60 * np.diff(beats) / np.diff(times)
        self.times, self.beats, self.tempos = times, beats, np.r_[tempos, tempos[-1]]
        self.varies = True

    @classmethod
    def from_beat_markers(cls, markers, bpm, beats_per_bar: int = 4) -> "Grid":
        """The grid a list of Serato-style beat markers describes: (time, beats until the
        next marker), the last with None and running at `bpm`. The first marker is beat 0."""
        if not markers or markers[-1][1] is not None or any(n is None for _, n in markers[:-1]):
            raise ValueError("beat markers end with one (time, None) and count beats before it")
        times = np.array([_finite(t, "marker time") for t, _ in markers], dtype=float)
        beats = np.r_[0, np.cumsum([n for _, n in markers[:-1]])].astype(float)
        if (np.diff(times) <= 0).any() or (np.diff(beats) <= 0).any():
            raise ValueError("beat markers must move forward in time and in beats")
        if len(times) == 1:
            return cls(bpm, times[0], beats_per_bar)
        tempos = np.r_[60 * np.diff(beats) / np.diff(times), _finite(bpm, "BPM")]
        # The main tempo is the one the song holds longest
        grid = cls(weighted_median(tempos[:-1], np.diff(times)), times[0], beats_per_bar)
        grid.times, grid.beats, grid.tempos = times, beats, tempos
        grid.varies = True
        return grid

    def to_dict(self) -> dict:
        """The grid as pcmusic's analysis JSON holds it. markers is None unless it varies."""
        markers = None
        if self.varies:
            markers = [[float(time), int(beat)] for time, beat in zip(self.times, self.beats)]
            # A grid from beat markers runs its last piece at its own tempo, where markers
            # hold the one before, so one more marker a beat on keeps that tempo
            if len(self.tempos) == 1 or self.tempos[-1] != self.tempos[-2]:
                markers.append([float(self.times[-1] + 60 / self.tempos[-1]), int(self.beats[-1]) + 1])
        return {"bpm": self.bpm, "beat_zero": self.beat_zero, "beats_per_bar": self.beats_per_bar,
                "tempo_changes": [dict(change) for change in self.changes], "markers": markers}

    @classmethod
    def from_dict(cls, fields: dict) -> "Grid":
        return cls(fields["bpm"], fields["beat_zero"], fields.get("beats_per_bar", 4),
                   fields.get("tempo_changes") or (), fields.get("markers"))

    def beat_markers(self) -> list[tuple[float, int | None]]:
        """Each piece's start and how many beats it runs, the last with None.

        Serato and Mixxx both store a grid this way: a marker every time the tempo
        moves, saying how many beats until the next, and a tempo on the last.
        """
        counts = [int(round(b)) for b in np.diff(self.beats)]
        return [(float(t), n) for t, n in zip(self.times[:-1], counts)] + [(float(self.times[-1]), None)]

    def piece_at_time(self, seconds):
        return np.maximum(np.searchsorted(self.times, seconds, side="right") - 1, 0)

    def piece_at_beat(self, beat):
        return np.maximum(np.searchsorted(self.beats, beat, side="right") - 1, 0)

    def beat_at(self, seconds):
        """Fractional song beat at recording seconds. Takes a number or an array."""
        seconds = np.asarray(seconds, dtype=float)
        piece = self.piece_at_time(seconds)
        beat = (seconds - self.times[piece]) * self.tempos[piece] / 60 + self.beats[piece]
        return float(beat) if beat.ndim == 0 else beat

    def time_at(self, beat):
        """Recording seconds at a fractional song beat. Takes a number or an array."""
        beat = np.asarray(beat, dtype=float)
        piece = self.piece_at_beat(beat)
        seconds = self.times[piece] + (beat - self.beats[piece]) * 60 / self.tempos[piece]
        return float(seconds) if seconds.ndim == 0 else seconds

    def bar_time(self, bar) -> float:
        """Recording seconds where a bar starts. Bar 1 starts at beat 0."""
        return self.time_at((bar - 1) * self.beats_per_bar)

    def bar_at(self, seconds) -> int:
        """The bar containing recording seconds. The pickup before beat 0 is bar 0."""
        return math.floor(self.beat_at(seconds) / self.beats_per_bar + 1e-9) + 1

    def bars_until(self, seconds) -> int:
        """The number of bars that start before recording seconds, counting from bar 1."""
        return math.ceil(self.beat_at(seconds) / self.beats_per_bar - 1e-9)

    def offset(self, seconds, beats) -> float:
        """Move recording seconds by a signed number of beats along the grid."""
        if not beats:
            return seconds
        target = self.beat_at(seconds) + beats
        piece = int(self.piece_at_time(seconds))
        if piece == int(self.piece_at_beat(target)):
            return seconds + beats * 60 / float(self.tempos[piece])
        return self.time_at(target)

    def beats_between(self, start, seconds) -> float:
        """Fractional beats from start to seconds, both in recording seconds."""
        piece = int(self.piece_at_time(start))
        if piece == int(self.piece_at_time(seconds)):
            return (seconds - start) * float(self.tempos[piece]) / 60
        return self.beat_at(seconds) - self.beat_at(start)

    def beat_times(self, duration: float) -> np.ndarray:
        """Every beat from the first at or after zero to the end of the recording."""
        first = math.ceil(self.beat_at(0.0) - 1e-9)
        last = math.floor(self.beat_at(duration))
        return self.time_at(np.arange(first, last + 1))

    def bar_lines(self, duration: float) -> np.ndarray:
        """The time every bar starts, from zero to the end of the recording."""
        beats = self.beat_times(duration)
        numbers = np.round(self.beat_at(beats)).astype(int)
        return beats[numbers % self.beats_per_bar == 0]
