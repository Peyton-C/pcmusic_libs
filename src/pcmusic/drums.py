"""Drum hits from audio, lane by lane, along a beat grid.

A drum stem is split into lanes by band, kick below 150 Hz and snare above 1.5 kHz, as
the Industry Baby grid fit split it (vroom_industry/ib_grid.py). A multitrack's own kick
or snare file is a better lane than either band and is passed in as one directly. Each
lane's hits are found where its envelope jumps, timed at the start of the jump, not the
peak, as qa.onset_near times them. The rebuilt NIP x No Comma typed its pre-chorus stomps
out by hand as bars (nocomma_nip/work/build_v5.py, pre1_hits) after reading a map of each
stem's level an eighth of a beat at a time (inspect_pre1.py); this is that map turned
into hits.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import signal

from . import dsp, qa
from .grid import Grid
from .midi import Note, Part

# Each default lane's band: the filter and its cutoff in Hz. Order 4, zero-phase, so a
# lane's hits line up with the stem's.
LANES = {"kick": ("lowpass", 150.0), "snare": ("highpass", 1500.0)}
# General MIDI drum notes, played on channel 10, which is 9 counted from 0
GM = {"kick": 36, "rim": 37, "snare": 38, "clap": 39, "hat": 42, "open_hat": 46, "tom": 45,
      "crash": 49, "ride": 51}
DRUM_CHANNEL = 9
# A hit is where the mean level over the next 20 ms is this many dB over the mean of the
# 40 ms before. Means, not the envelope's peak against its quietest: a held kick's low end
# ripples 7 to 9 dB under 150 Hz on Vroom Vroom's Kicks, and its body peaks well after the
# attack, so peak against quiet both found extra hits inside a kick and missed the kick.
RISE_DB = 6.0
BEFORE = 0.04
AFTER = 0.02
# A low lane loses the click on top of a kick, and starts 7 to 11 ms after it on Vroom
# Vroom's Kicks and Bass Kick. Timed on the unfiltered stem, a hit moves back at most this far.
EARLIER = 0.02
# A hit on a beat is found up to a couple of ms early, so a passage takes the hits from
# this long before its start to this long before its end
LEAD = 0.01
# Two hits of one lane are at least this far apart, so a flam reads as one hit, the
# one that jumps further
SPACING = 0.05


@dataclass
class Hit:
    lane: str
    beat: float         # song beat where the hit starts
    level: float        # dBFS at the hit's peak, on the 10 ms smoothed envelope
    velocity: int = 100


def split(drums, rate: int, lanes: dict | None = None) -> dict[str, np.ndarray]:
    """A drum stem split into lanes by band. `lanes` maps a name to a filter and its
    cutoff, ("lowpass", 150.0) or ("highpass", 1500.0) or ("bandpass", (low, high)), and
    defaults to LANES."""
    out = {}
    for name, (kind, cutoff) in (lanes or LANES).items():
        if kind == "bandpass":
            out[name] = dsp.bandpass(drums, rate, *cutoff)
        elif kind in ("lowpass", "highpass"):
            out[name] = getattr(dsp, kind)(drums, rate, cutoff)
        else:
            raise ValueError(f"unknown filter for lane {name}: {kind}")
    return out


def hits(audio, rate: int, grid: Grid, start: float | None = None, end: float | None = None, *,
         lane: str = "kick", threshold: float = -30.0, rise: float = RISE_DB,
         spacing: float = SPACING, timing=None) -> list[Hit]:
    """The hits in one lane's audio from beat `start` to `end`, the whole of it by default.

    A hit is where the level over the next 20 ms is `rise` dB over the 40 ms before,
    and it counts when its peak is within `threshold` dB of
    the loudest hit in the passage, which sets the velocity: the loudest is 127, and
    `threshold` under it 40, as transcribe.notes maps levels.

    `timing` is the unfiltered stem a band lane was split from. A hit is then timed on
    it, where the stem's own jump starts up to 20 ms before the lane's.
    """
    env, step = qa._onset_envelope(audio, rate)
    lo = 0 if start is None else max(0, int(grid.time_at(start) / step))
    hi = len(env) if end is None else min(len(env), int(np.ceil(grid.time_at(end) / step)))
    if hi - lo < 4:
        return []
    found = [(at, level) for at, level in _onsets(env, step, rise, spacing) if lo * step - spacing <= at < hi * step]
    if timing is not None and found:
        starts = np.array([at for at, _ in _onsets(qa._onset_envelope(timing, rate)[0], step, rise, spacing)])
        if len(starts):
            for n, (at, level) in enumerate(found):
                near = starts[(starts >= at - EARLIER) & (starts <= at + 0.002)]
                if len(near):
                    found[n] = (float(near.min()), level)
    if not found:
        return []
    top = max(level for _, level in found)
    out = []
    for at, level in found:
        if level < top + threshold:
            continue
        if (start is not None and at < grid.time_at(start) - LEAD) or (end is not None and at >= grid.time_at(end) - LEAD):
            continue
        beat = grid.beat_at(at)
        velocity = int(round(np.interp(level - top, [threshold, 0.0], [40, 127])))
        out.append(Hit(lane, beat, round(level, 2), velocity))
    return out


def _onsets(env: np.ndarray, step: float, rise: float, spacing: float) -> list[tuple[float, float]]:
    """(start in seconds, peak dBFS) of each jump in a smoothed envelope."""
    power = np.concatenate([[0.0], np.cumsum(env.astype(np.float64) ** 2)])
    n, back, ahead = len(env), round(BEFORE / step), round(AFTER / step)
    i = np.arange(n)
    before = (power[i] - power[np.maximum(0, i - back)]) / back
    after = (power[np.minimum(n, i + ahead)] - power[i]) / ahead
    novelty = 10 * np.log10(np.maximum(after, 1e-18) / np.maximum(before, 1e-18))
    # Padded, so a hit at the very start, which find_peaks never takes as a peak, counts
    padded = np.concatenate([[-np.inf], novelty])
    peaks, _ = signal.find_peaks(padded, height=rise, distance=max(1, round(spacing / step)))
    peaks = peaks - 1
    reach = round(spacing / step)
    out = []
    for p in peaks:
        quiet = float(env[max(0, p - back):p + 1].min())
        top = p + int(np.argmax(env[p:p + reach]))
        peak = float(env[top])
        # Back from the peak to 30% of the way up from the quiet, as qa.onset_near times a
        # hit, with the fifth of the smoothing window it loses added back
        threshold = quiet + qa.RISE * (peak - quiet)
        first = top
        while first > max(0, p - back) and env[first - 1] >= threshold:
            first -= 1
        out.append((first * step + (0.5 - qa.RISE) * qa.SMOOTH, 20 * np.log10(max(peak, 1e-9))))
    return out


def transcribe(lanes: dict, rate: int, grid: Grid, start: float | None = None, end: float | None = None,
               **options) -> list[Hit]:
    """Hits from every lane, as split returns them or a multitrack's files, in time order.
    `options` go to hits, and a dict keyed by lane gives a lane its own, as
    threshold={"snare": -18} keeps a snare lane above the hats under it. Pass the
    unfiltered stem as `timing` when the lanes are split from it."""
    out = []
    for name, audio in lanes.items():
        mine = {k: (v.get(name) if isinstance(v, dict) else v) for k, v in options.items()}
        out += hits(audio, rate, grid, start, end, lane=name, **{k: v for k, v in mine.items() if v is not None})
    return sorted(out, key=lambda h: (h.beat, h.lane))


def apart(hits, other, within: float = 0.03) -> list[Hit]:
    """The hits not within `within` beats of any of `other`'s. A bright or distorted kick
    sounds above 1.5 kHz too and shows in the snare lane: Vroom Vroom's kick is as loud
    there as its claps, and dropping the snare hits on a kick took the lane from 55% of
    its hits real to 91%, at the cost of the 9 of 167 claps and snares that land on one."""
    times = np.sort([h.beat for h in other])
    if not len(times):
        return list(hits)
    out = []
    for h in hits:
        i = np.searchsorted(times, h.beat)
        near = min(abs(times[j] - h.beat) for j in (i - 1, i) if 0 <= j < len(times))
        if near > within:
            out.append(h)
    return out


def offset(hit: Hit, step: float = 0.25) -> float:
    """How far a hit sits from the nearest `step` of a beat, in beats, late positive."""
    return hit.beat - round(hit.beat / step) * step


def feel(hits, step: float = 0.25, beats_per_bar: int = 4) -> dict[int, float]:
    """A groove: for each step of the bar, counted from 0 at the downbeat, the median
    offset in beats of the hits nearest it. Steps with no hits are left out."""
    per_bar = int(round(beats_per_bar / step))
    found: dict[int, list[float]] = {}
    for h in hits:
        position = int(round(h.beat / step)) % per_bar
        found.setdefault(position, []).append(offset(h, step))
    return {p: float(np.median(v)) for p, v in sorted(found.items())}


def quantize(hits, step: float = 0.25, groove: dict[int, float] | None = None,
             beats_per_bar: int = 4) -> list[Hit]:
    """Hits moved onto the nearest `step` of a beat, then by `groove`, as feel returns
    it, to play them with another part's timing. A step the groove leaves out lands
    on the grid."""
    per_bar = int(round(beats_per_bar / step))
    out = []
    for h in hits:
        index = int(round(h.beat / step))
        moved = (groove or {}).get(index % per_bar, 0.0)
        out.append(replace(h, beat=index * step + moved))
    return out


def shift(hits, beats: float) -> list[Hit]:
    """Hits moved by a number of beats, as from a source song's bar to a mashup's."""
    return [replace(h, beat=h.beat + beats) for h in hits]


def to_part(hits, name: str = "Drums", notes: dict | None = None, length: float = 0.25) -> Part:
    """A MIDI drum part on channel 10, each lane on its General MIDI note, or on `notes`
    keyed by lane. A lane with no note is left out. Each note lasts `length` beats."""
    notes = {**GM, **(notes or {})}
    part = Part(name, channel=DRUM_CHANNEL)
    part.notes = [Note(h.beat, length, notes[h.lane], h.velocity) for h in hits if h.lane in notes]
    return part
