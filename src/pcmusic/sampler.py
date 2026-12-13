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
from scipy import signal

from . import drums, dsp, harmony, levels, qa, stretch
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

# What a found shot's energy is split into: low, middle and high
LOW_HZ = 150.0
HIGH_HZ = 2500.0
# An onset is timed on an envelope smoothed over 10 ms, which is late for a cut: Last
# Christmas's kick clicks 6 ms before it. A cut walks back to the start of the attack, while
# the sound stays within this much of its peak, and no further than this
ATTACK_DB = 20.0
ATTACK = 0.02
# Two cuts whose octave bands differ by less than this, RMS, are the same sound again
ALIKE_DB = 4.0
# A found shot's pitch is read at harmony's rate, down to a bass guitar's low B
PITCH_MIN = 30.0
# Past this much clear of the other stems, more makes a cut no cleaner to the ear
CLEAR_DB = 30.0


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


@dataclass
class Found:
    """A place in a stem to cut a one-shot from."""

    at: float               # seconds, at the start of the attack
    length: float           # seconds to the next hit, or the longest asked for
    level: float            # dBFS at the peak, as a Shot's
    clear: float | None     # dB the stem is over the other stems while it sounds
    bands: tuple[float, float, float]   # dB of its energy that is low, middle and high
    pitch: float | None     # the MIDI note it holds, or None where it holds none


def _bands(part: np.ndarray, rate: int, edges) -> np.ndarray:
    """The share of a cut's energy between each two edges in Hz, in dB, no lower than -40."""
    power = (np.abs(np.fft.rfft(part, axis=0)) ** 2).sum(axis=1)
    index = np.searchsorted(np.fft.rfftfreq(len(part), 1 / rate), edges)
    shares = np.array([power[lo:hi].sum() for lo, hi in zip(index, index[1:])]) / max(power.sum(), 1e-20)
    return 10 * np.log10(np.maximum(shares, 1e-4))


def _attack(audio: np.ndarray, rate: int, at: float) -> float:
    """Where the sound an onset found starts, walked back a millisecond at a time."""
    size = max(1, round(0.001 * rate))
    first = int(round(at * rate))
    peak = float(np.abs(audio[first:first + 30 * size]).max(initial=0.0))
    floor = peak * 10 ** (-ATTACK_DB / 20)
    start = first
    while start - size >= max(0, first - ATTACK * rate) and np.abs(audio[start - size:start]).max() >= floor:
        start -= size
    # A millisecond of room for cut's fade in
    return max(0, start - size) / rate


def _held_pitch(part: np.ndarray, rate: int) -> float | None:
    """The note most of a cut holds. A kick falls through its pitches and a snare has none."""
    mono = signal.resample(part.mean(axis=1), max(2, round(len(part) * harmony.RATE / rate)))
    # Room for the tracker's last frames, which it reads only where a whole one fits
    track = harmony.pitch(np.pad(mono, (0, 2048)), harmony.RATE, fmin=PITCH_MIN, fmax=1000.0)
    held = track[np.isfinite(track)]
    # Noise reads as a steady pitch for a few frames by chance, so it must hold a fair part of the cut
    if len(held) < max(4, 0.15 * len(mono) / harmony.YIN_HOP):
        return None
    notes = 69 + 12 * np.log2(held / 440)
    near = np.abs(notes - np.median(notes)) < 0.5
    return round(float(np.median(notes[near])), 2) if near.mean() >= 0.7 else None


def find(audio, rate: int, grid: Grid, *, start: float | None = None, end: float | None = None, others=None,
         longest: float = LONGEST, shortest: float = 0.08, count: int | None = 12,
         alike: float = ALIKE_DB) -> list[Found]:
    """Where in a stem to cut one-shots, best first, from beat `start` to `end`.

    Every onset is a candidate, as long as the gap to the next one, up to `longest`
    seconds, and those under `shortest` are dropped. `others` is the song's other stems
    summed: a separated stem bleeds where they play, so a sparse intro cuts cleaner than
    a chorus. A cut ranks by its level, its length and how far clear of `others` it is,
    all in dB, so half the length costs as much as half the level.

    Up to `count` are returned, and one that sounds like a better one, within `alike` dB
    across its octaves, is left out: a song plays its kick two hundred times.
    """
    audio = np.asarray(audio, dtype=np.float32)
    audio = audio[:, None] if audio.ndim == 1 else audio
    # The onsets past the end too, since a cut there must stop at the first of them
    onsets = [_attack(audio, rate, grid.time_at(h.beat)) for h in drums.hits(audio, rate, grid, start, lane="")]
    stop = len(audio) / rate if end is None else grid.time_at(end) - drums.LEAD
    spans = [(t, min(longest, later - t)) for t, later in zip(onsets, onsets[1:] + [len(audio) / rate]) if t < stop]
    spans = [(t, length) for t, length in spans if length >= shortest]
    if not spans:
        return []
    clear = None
    if others is not None:
        edges = np.array([(t, t + length) for t, length in spans]).ravel()
        clear = (levels.spans_db(audio, rate, edges) - levels.spans_db(others, rate, edges))[::2]
    ranked = []
    for i, (t, length) in enumerate(spans):
        part = audio[int(round(t * rate)):int(round((t + length) * rate))]
        level = _level(part, rate)
        score = level + 20 * np.log10(length / longest) + (0.0 if clear is None else min(clear[i], CLEAR_DB))
        ranked.append((score, i, t, length, level, part))
    ranked.sort(key=lambda r: -r[0])
    octaves = np.r_[0.0, 62.5 * 2.0 ** np.arange(8), rate / 2 + 1]
    out, heard = [], []
    for _, i, t, length, level, part in ranked:
        if count is not None and len(out) >= count:
            break
        sound = _bands(part, rate, octaves)
        if any(np.sqrt(np.mean((sound - h) ** 2)) < alike for h in heard):
            continue
        heard.append(sound)
        low, mid, high = (round(float(v), 1) for v in _bands(part, rate, (0.0, LOW_HZ, HIGH_HZ, rate / 2 + 1)))
        out.append(Found(round(float(t), 4), round(float(length), 4), level,
                         None if clear is None else round(float(clear[i]), 1), (low, mid, high),
                         _held_pitch(part, rate)))
    return out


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
