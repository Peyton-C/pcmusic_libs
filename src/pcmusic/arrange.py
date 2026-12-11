"""Placing bars of songs' stems on a mashup's grid, as buses for the mix chain.

Every pre-Supercut build wrote its own place(): take a stem from one bar for so many
bars, put it at another bar of the mashup with a gain and short raised-cosine fades, and
add it to a bus (nocomma_nip/work/build_v5.py, mashup/build_mashup_final.py,
faint_daddy/build_fd_v3.py, mashup_paris_nocomma/render_v3.py). Gain windows ducked or
gated a bus between two bars, and a macro curve set each section's level. This is that,
once, with bars counted from 1 on both sides, as build_v5 counted them.

A source on another grid is stretched to the mashup's, a placement at a time, so a
placement fills exactly the bars it is given whatever either song's tempo does.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import dsp, stretch
from .grid import Grid

# build_v5's place() defaults, the last rebuild's
FADE_IN_MS = 10.0
FADE_OUT_MS = 15.0
# build_v5's gain window ramp
RAMP_MS = 100.0
# A stretched placement is cut from this much more of its source either side, and the
# extra trimmed after, so rubberband's start-up and tail land outside it
MARGIN = 0.25


@dataclass
class Source:
    """A song's stems on its own grid, at the arrangement's rate. `semitones` shifts
    every stem, and the stems named in `formant` keep their formants, as vocals should."""

    stems: dict[str, np.ndarray]
    grid: Grid
    semitones: float = 0.0
    formant: tuple[str, ...] = ("Vocals",)


@dataclass
class Placement:
    bus: str
    source: str
    stem: str
    at: float           # mashup bar where it starts, from 1, may be fractional
    start: float        # source bar it is cut from
    bars: float         # how long, in bars
    gain_db: float = 0.0
    fade_in_ms: float = FADE_IN_MS
    fade_out_ms: float = FADE_OUT_MS
    effect: Callable | None = None

    @property
    def end(self) -> float:
        return self.at + self.bars


@dataclass
class Window:
    buses: tuple[str, ...]
    start: float        # mashup bars
    end: float
    gain_db: float
    ramp_ms: float = RAMP_MS


def _beat(grid: Grid, bar: float) -> float:
    return (bar - 1) * grid.beats_per_bar


def _samples(grid: Grid, bar: float, rate: int) -> int:
    return int(round(grid.time_at(_beat(grid, bar)) * rate))


def _read(audio: np.ndarray, first: int, last: int) -> np.ndarray:
    """Frames `first` to `last` of audio, silence where that runs off either end."""
    out = np.zeros((max(0, last - first), audio.shape[1]), dtype=np.float32)
    lo, hi = max(0, first), min(len(audio), last)
    if hi > lo:
        out[lo - first:hi - first] = audio[lo:hi]
    return out


@dataclass
class Arrangement:
    """A mashup on `grid`: sources placed bar by bar onto named buses, and windows of
    gain on the buses, rendered in the order they were given."""

    grid: Grid
    rate: int
    sources: dict[str, Source]
    bars: float | None = None       # the mashup's length, from bar 1; to the last placement by default
    cache: str | None = None        # passed to stretch
    events: list = field(default_factory=list)

    def place(self, bus: str, source: str, stem: str, at: float, start: float, bars: float, *,
              gain_db: float = 0.0, fade_in_ms: float = FADE_IN_MS, fade_out_ms: float = FADE_OUT_MS,
              effect: Callable | None = None) -> Placement:
        """`bars` bars of a source's stem from its bar `start`, at mashup bar `at`.
        `effect` takes the cut audio and the rate and returns audio of the same length,
        before the fades and gain, as the builds filtered a stem they were layering."""
        if source not in self.sources:
            raise KeyError(f"no source {source!r}")
        if stem not in self.sources[source].stems:
            raise KeyError(f"{source!r} has no {stem!r} stem (has: {sorted(self.sources[source].stems)})")
        if bars <= 0:
            raise ValueError("a placement needs a length")
        placement = Placement(bus, source, stem, at, start, bars, gain_db, fade_in_ms, fade_out_ms, effect)
        self.events.append(placement)
        return placement

    def loop(self, bus: str, source: str, stem: str, at: float, start: float, bars: float, repeats: int,
             **options) -> list[Placement]:
        """The same bars placed `repeats` times back to back."""
        return [self.place(bus, source, stem, at + r * bars, start, bars, **options) for r in range(repeats)]

    def window(self, buses, start: float, end: float, gain_db: float, *, ramp_ms: float = RAMP_MS) -> Window:
        """A gain on one bus or several from mashup bar `start` to `end`, ramped in and out
        inside it. It changes what was placed on those buses before it, not after, so a
        hit placed after a gate plays through it, as build_v5 gated its 808 under the
        pre-chorus stomps."""
        window = Window((buses,) if isinstance(buses, str) else tuple(buses), start, end, gain_db, ramp_ms)
        self.events.append(window)
        return window

    @property
    def placements(self) -> list[Placement]:
        return [e for e in self.events if isinstance(e, Placement)]

    def at(self, bar: float) -> list[Placement]:
        """The placements sounding at a mashup bar."""
        return [p for p in self.placements if p.at <= bar < p.end]

    def length(self) -> int:
        """The mashup's length in samples."""
        last = self.bars + 1 if self.bars is not None else max((p.end for p in self.placements), default=1.0)
        return max(0, _samples(self.grid, last, self.rate))

    def cut(self, p: Placement) -> np.ndarray:
        """A placement's audio, exactly as long as its bars on the mashup grid, before
        its effect, fades and gain."""
        source = self.sources[p.source]
        audio = np.asarray(source.stems[p.stem], dtype=np.float32)
        audio = audio[:, None] if audio.ndim == 1 else audio
        # Ends rounded on each grid, not lengths, so placements back to back meet exactly
        d0, d1 = _samples(self.grid, p.at, self.rate), _samples(self.grid, p.end, self.rate)
        s0, s1 = _samples(source.grid, p.start, self.rate), _samples(source.grid, p.start + p.bars, self.rate)
        size = d1 - d0
        if abs((s1 - s0) - size) <= 1 and not source.semitones:
            # The same tempo here. Rounding each end can make the two spans a sample
            # apart, so the source is read as one offset from the mashup instead, which
            # also keeps placements cut back to back from the source back to back.
            offset = int(round((source.grid.time_at(_beat(source.grid, p.start))
                                - self.grid.time_at(_beat(self.grid, p.at))) * self.rate))
            return _read(audio, d0 + offset, d1 + offset)
        margin = int(round(MARGIN * self.rate))
        ratio = size / (s1 - s0)
        stretched = stretch.stretch(_read(audio, s0 - margin, s1 + margin), self.rate, ratio=ratio,
                                    semitones=source.semitones, formant=p.stem in source.formant,
                                    cache=self.cache)
        first = int(round(margin * ratio))
        out = stretched[first:first + size]
        if len(out) < size:
            out = np.concatenate([out, np.zeros((size - len(out), out.shape[1]), np.float32)])
        return out

    def render(self) -> dict[str, np.ndarray]:
        """Each bus as a (frames, channels) float32 array, the mashup's length, its first
        frame at the grid's time zero. Bus names are mixchain.chain's."""
        length = self.length()
        buses: dict[str, np.ndarray] = {}

        def bus(name: str, channels: int) -> np.ndarray:
            if name not in buses:
                buses[name] = np.zeros((length, max(2, channels)), np.float32)
            return buses[name]

        for event in self.events:
            if isinstance(event, Window):
                for name in event.buses:
                    if name in buses:
                        _apply_window(buses[name], self.grid, self.rate, event)
                continue
            p = event
            seg = self.cut(p)
            if p.effect is not None:
                seg = np.asarray(p.effect(seg, self.rate), dtype=np.float32)
                seg = seg[:, None] if seg.ndim == 1 else seg
            half = 500 * len(seg) / self.rate
            seg = dsp.fade(seg, self.rate, min(p.fade_in_ms, half), min(p.fade_out_ms, half))
            seg = dsp.db_gain(seg, p.gain_db)
            out = bus(p.bus, seg.shape[1])
            d0 = _samples(self.grid, p.at, self.rate)
            lo, hi = max(0, d0), min(length, d0 + len(seg))
            if hi > lo:
                out[lo:hi] += seg[lo - d0:hi - d0]
        return buses

    def curve(self, keyframes) -> np.ndarray:
        """A gain per sample from (mashup bar, dB) keyframes, the dB joined in straight
        lines and held flat past the ends, as build_v5's macro curve was. Pass it to
        mixchain.chain as `curve`."""
        keyframes = sorted(keyframes)
        if not keyframes:
            return np.ones(self.length(), np.float32)
        xs = [_samples(self.grid, bar, self.rate) for bar, _ in keyframes]
        db = np.interp(np.arange(self.length(), dtype=np.float64), xs, [d for _, d in keyframes])
        return (10 ** (db / 20)).astype(np.float32)


def _apply_window(audio: np.ndarray, grid: Grid, rate: int, w: Window) -> None:
    s0 = max(0, _samples(grid, w.start, rate))
    s1 = min(len(audio), _samples(grid, w.end, rate))
    if s1 <= s0:
        return
    g = 10.0 ** (w.gain_db / 20.0)
    env = np.full(s1 - s0, g, dtype=np.float32)
    r = min(int(w.ramp_ms * 0.001 * rate), (s1 - s0) // 2)
    if r > 1:
        up = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, r, dtype=np.float32)))
        env[:r] = 1.0 + (g - 1.0) * up
        env[-r:] = g + (1.0 - g) * up
    audio[s0:s1] *= env[:, None]
