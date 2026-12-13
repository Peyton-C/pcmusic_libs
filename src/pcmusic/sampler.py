"""One-shots cut from a song's stems, and hits or notes played with them along a grid.

The rebuilt NIP x No Comma played its pre-chorus stomps this way by hand
(nocomma_nip/work/build_v5.py): NIP's Kick 1 cut from bar 21 and its 808 from bar 5,
each placed on a hit and gated to the hit's length, with a 1 or 2 ms fade in and 28 to
45 ms out. harvest finds the cuts itself, from hits drums.hits found, and keeps the
ones nothing else plays under.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import dsp, qa, stretch
from .grid import Grid
from .midi import Note

# The build's fades on a one-shot: 1 ms in keeps the attack, 28 ms out ends it without a
# click wherever it is cut
FADE_IN_MS = 1.0
FADE_OUT_MS = 28.0
# A cut runs to the next hit, but no further than this
LONGEST = 0.5
# Velocity 127 plays a shot at the instrument's loudest and 40 this many dB under, as
# drums.hits and transcribe.notes map levels to velocity
RANGE_DB = 30.0
# Shots within this many dB of each other are one layer, and are played in turn
LAYER_DB = 1.5
# A hit stops the last one of its lane with a fade this short, as a drum machine chokes
CHOKE_MS = 5.0
# How far a pitched shot is shifted to play a note, in semitones, before it sounds unlike itself
MAX_SHIFT = 2.0
# The same when the shot is resampled, as a hardware sampler plays its keys. Elf on the Shelf
# played one Last Christmas bass note across 20 semitones this way (ElfWorkshop/sampler.py),
# which rubberband's 2 would have refused.
MAX_RESAMPLE = 24.0


@dataclass
class Shot:
    audio: np.ndarray       # (frames, channels) float32, faded
    rate: int
    level: float            # dBFS at the peak, on the 10 ms smoothed envelope
    pitch: float | None = None  # a MIDI note, fractional when the sound is off concert pitch
    at: float | None = None  # seconds into its source where it was cut


def _level(audio: np.ndarray, rate: int) -> float:
    env, _ = qa._onset_envelope(audio, rate)
    return round(20 * float(np.log10(max(env.max(initial=0.0), 1e-9))), 2)


def cut(audio, rate: int, at: float, length: float, *, fade_in_ms: float = FADE_IN_MS,
        fade_out_ms: float = FADE_OUT_MS, pitch: float | None = None) -> Shot:
    """A one-shot `length` seconds long from `at` seconds into the audio. Give `pitch`,
    a MIDI note, for a pitched sound such as an 808, to play notes with it. A sound
    recorded 38 cents flat of D2 is 37.62, and its notes then play in tune."""
    audio = np.asarray(audio, dtype=np.float32)
    audio = audio[:, None] if audio.ndim == 1 else audio
    first = int(round(at * rate))
    part = np.zeros((int(round(length * rate)), audio.shape[1]), dtype=np.float32)
    lo, hi = max(0, first), min(len(audio), first + len(part))
    if hi > lo:
        part[lo - first:hi - first] = audio[lo:hi]
    half = 500 * length
    part = dsp.fade(part, rate, min(fade_in_ms, half), min(fade_out_ms, half))
    return Shot(part, rate, _level(part, rate), pitch, at)


@dataclass
class Instrument:
    """Shots played as one sound. Velocity picks among them by level, and shots of one
    level take turns. Pitched shots play a note from the nearest pitch, shifted through
    rubberband at the shot's own length, or with `resample` by playing it faster or slower."""

    shots: list[Shot]
    max_shift: float | None = None  # MAX_SHIFT, or MAX_RESAMPLE with resample
    resample: bool = False
    _turn: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.max_shift is None:
            self.max_shift = MAX_RESAMPLE if self.resample else MAX_SHIFT

    def pick(self, velocity: int = 127, pitch: float | None = None) -> tuple[Shot, float, float]:
        """The shot for a velocity and pitch, the gain in dB to play it at, and the
        semitones to shift it."""
        if not self.shots:
            raise ValueError("an instrument needs at least one shot")
        shots = self.shots
        semitones = 0
        if pitch is not None and any(s.pitch is not None for s in shots):
            pitched = [s for s in shots if s.pitch is not None]
            nearest = min(abs(s.pitch - pitch) for s in pitched)
            if nearest > self.max_shift:
                raise ValueError(f"no shot within {self.max_shift} semitones of note {pitch}")
            shots = [s for s in pitched if abs(s.pitch - pitch) == nearest]
        top = max(s.level for s in self.shots)
        target = top + float(np.interp(velocity, [40, 127], [-RANGE_DB, 0.0]))
        closest = min(abs(s.level - target) for s in shots)
        layer = [s for s in shots if abs(s.level - target) <= closest + LAYER_DB]
        key = (pitch, tuple(id(s) for s in layer))
        turn = self._turn.get(key, 0)
        self._turn[key] = turn + 1
        shot = layer[turn % len(layer)]
        if pitch is not None and shot.pitch is not None:
            semitones = pitch - shot.pitch
        return shot, target - shot.level, semitones


def harvest(audio, rate: int, grid: Grid, hits, *, lane: str | None = None, others=(), gap: float = 0.01,
            longest: float = LONGEST, layers: int = 3, robins: int = 2, pitch: float | None = None,
            fade_in_ms: float = FADE_IN_MS, fade_out_ms: float = FADE_OUT_MS) -> Instrument:
    """An instrument cut from a stem at its hits, as drums.hits finds them.

    `lane` keeps one lane's hits. Each cut runs to the next hit of any lane, the other
    lanes' and `others`, up to `longest` seconds, and is clean when no other hit starts
    within `gap` seconds of it. Cut from the unfiltered stem or a multitrack's file, not a band lane, which
    has lost the rest of the sound.

    Clean hits are sorted by level into up to `layers` layers, and the longest `robins`
    of each are kept to play in turn. When no hit is clean, every hit is a candidate.
    """
    every = sorted(list(hits) + list(others), key=lambda h: h.beat)
    mine = [h for h in hits if lane is None or h.lane == lane]
    starts = np.array([grid.time_at(h.beat) for h in every])
    duration = len(audio) / rate
    candidates = []
    for h in mine:
        t = grid.time_at(h.beat)
        later = starts[starts > t + gap]
        end = min(t + longest, later[0] if len(later) else duration, duration)
        if end - t < 0.02:
            continue
        clean = np.count_nonzero(np.abs(starts - t) <= gap) <= 1
        candidates.append((clean, t, end - t, h))
    if not candidates:
        raise ValueError("no hits to cut")
    clean = [c for c in candidates if c[0]] or candidates
    clean.sort(key=lambda c: c[3].level)
    shots = []
    for group in np.array_split(np.arange(len(clean)), min(layers, len(clean))):
        chosen = sorted((clean[i] for i in group), key=lambda c: -c[2])[:robins]
        shots += [cut(audio, rate, t, length, fade_in_ms=fade_in_ms, fade_out_ms=fade_out_ms, pitch=pitch)
                  for _, t, length, _ in chosen]
    return Instrument(shots)


def _pan(audio: np.ndarray, pan: float) -> np.ndarray:
    """Turns the far side down and leaves the near one, so a stereo shot keeps its width
    and a panned hit is never louder than a centred one."""
    if not pan:
        return audio
    audio = np.repeat(audio, 2, axis=1) if audio.shape[1] == 1 else audio
    if audio.shape[1] != 2:
        raise ValueError(f"only mono and stereo shots pan, not {audio.shape[1]} channels")
    return audio * np.array([1 - max(0.0, pan), 1 + min(0.0, pan)], np.float32)


def play(instruments, events, grid: Grid, rate: int, *, start: float = 0.0, end: float | None = None,
         gains=None, pans=None, fade_out_ms: float = FADE_OUT_MS, choke: bool = True, cache: str | None = None) -> np.ndarray:
    """Hits or notes played with one-shots along a grid, as audio from beat `start` to
    `end`, or to where the last shot ends.

    `instruments` is one Instrument, or a dict of them keyed by lane for drums.Hit
    events. A hit plays its shot until the next hit of its lane, or to the shot's end
    with choke=False. A midi.Note picks a shot by its pitch and plays until the note
    ends. Either is cut off with a `fade_out_ms` fade, as the build gated its stomps.
    Shifted shots go through rubberband, with `cache` passed to stretch, unless their
    instrument resamples.

    `gains` in dB, on top of velocity, and `pans` from -1, left, to 1, right, hold one
    value an event, in the order of `events`.
    """
    events = list(events)
    gains = [0.0] * len(events) if gains is None else list(gains)
    pans = [0.0] * len(events) if pans is None else list(pans)
    if not len(events) == len(gains) == len(pans):
        raise ValueError("gains and pans need one value an event")
    if any(not -1 <= p <= 1 for p in pans):
        raise ValueError("a pan runs from -1 to 1")
    # A shot keeps its own decay. Vroom Vroom's kicks harvested from its summed drums and
    # played back on its 144 kicks gave 113 back to drums.hits, every one within 1 ms; the
    # rest are in rolls 0.2 s apart, where the song's kick dies away and the 0.5 s shot,
    # choked or not, is still loud when the next one lands.
    stops: dict = {}
    if choke:
        later: dict = {}
        for e in sorted((e for e in events if not isinstance(e, Note)), key=lambda e: -e.beat):
            stops[id(e)] = later.get(e.lane)
            later[e.lane] = e.beat
    shifted: dict = {}
    placed = []
    for e, extra, pan in zip(events, gains, pans):
        if isinstance(instruments, Instrument):
            inst = instruments
        else:
            key = getattr(e, "lane", None)
            if key not in instruments:
                continue
            inst = instruments[key]
        note = isinstance(e, Note)
        shot, gain, semitones = inst.pick(e.velocity, e.pitch if note else None)
        if shot.rate != rate:
            raise ValueError(f"a shot is at {shot.rate} Hz, not {rate}")
        sound = shot.audio
        if semitones:
            key = (id(shot), semitones, inst.resample)
            if key not in shifted:
                shifted[key] = (stretch.resample(sound, semitones) if inst.resample else
                                stretch.stretch(sound, rate, semitones=semitones, cache=cache))
            sound = shifted[key]
        stop = e.end if note else stops.get(id(e))
        if stop is not None:
            keep = int(round((grid.time_at(stop) - grid.time_at(e.start if note else e.beat)) * rate))
            if keep < len(sound):
                out_ms = fade_out_ms if note else CHOKE_MS
                sound = dsp.fade(sound[:keep], rate, 0.0, min(out_ms, 500 * keep / rate))
        sound = _pan(sound * np.float32(10 ** ((gain + extra) / 20)), pan)
        placed.append((grid.time_at(e.start if note else e.beat), sound))
    origin = grid.time_at(start)
    length = 0 if end is None else int(round((grid.time_at(end) - origin) * rate))
    placed = [(int(round((t - origin) * rate)), s) for t, s in placed if end is None or t < grid.time_at(end)]
    if placed:
        length = max(length, max(i + len(s) for i, s in placed)) if end is None else length
    channels = max([s.shape[1] for _, s in placed], default=2)
    out = np.zeros((max(0, length), channels), dtype=np.float32)
    for i, s in placed:
        lo, hi = max(0, i), min(len(out), i + len(s))
        if hi > lo:
            out[lo:hi] += s[lo - i:hi - i]
    return out
