"""Notes from audio, a grid step at a time, as Housewife's lead was transcribed.

Each step, a sixteenth by default, is read from one spectrum centred on it: a 93 ms Hann
window zero-padded eight times, each semitone's strongest bin within 0.45 of a semitone
of it. The strongest semitones are the step's notes, and a pitch held across steps is
one note until its level jumps again. To hear one part in a mix, subtract the same
music without it: Housewife's synth lead came out of its second chorus by subtracting
the first, 32 beats earlier, which has everything else and no lead.
"""
from __future__ import annotations

import numpy as np

from .grid import Grid
from .midi import Note

# The analysis window, 4096 samples at 44.1 kHz, and how far it is zero-padded
WINDOW = 0.093
PAD = 8
# Half a band either side of each semitone
BAND = 0.45
# A held pitch rising by this much from one step to the next is struck again. Housewife's
# lead swings 6 to 9 dB a beat under its sidechain pump while held, so less splits it.
REATTACK_DB = 9.0
# Harmonics 2 to 6 of a note found, in semitones above it, which are not notes of their own
_HARMONICS = (12, 19, 24, 28, 31)


def _spectrum(audio: np.ndarray, rate: int, centre: float, size: int, nfft: int, window: np.ndarray) -> np.ndarray:
    """The magnitude spectrum of a window centred on a time, each channel's averaged."""
    start = int(round(centre * rate)) - size // 2
    part = np.zeros((size, audio.shape[1]))
    lo, hi = max(0, start), min(len(audio), start + size)
    if hi > lo:
        part[lo - start:hi - start] = audio[lo:hi]
    return np.abs(np.fft.rfft(part * window[:, None], n=nfft, axis=0)).mean(axis=1)


def notes(audio, rate: int, grid: Grid, start: float, end: float, *, step: float = 0.25, low: int = 48,
          high: int = 96, voices: int = 1, before: float | None = None, reference=None,
          threshold: float = -30.0, tune: float = 0.0, reattack: float | None = REATTACK_DB,
          period: float | None = None) -> list[Note]:
    """The notes played from beat `start` to `end`, `step` beats at a time.

    `low` and `high` bound the MIDI notes looked for. Keep them to the part's own range:
    a wider one lets in harmonics and other parts. `voices` is how many notes a step may
    hold, 1 for a lead or a bass line. A step's semitone counts only within `threshold`
    dB of the loudest found in the passage, and its level sets the velocity.

    To take the rest of the music away, give `before`, how many beats earlier the same
    music plays without the part, or `reference`, audio on the same timeline holding it.
    `tune` is the recording's tuning in semitones, as harmony.tuning finds it.

    `period`, in beats, is how often the part repeats within the passage, as a four-bar
    hook played twice repeats every 16. Each step is then read from every repeat of it
    averaged, and every repeat gets the same notes. Housewife's lead read this way.

    A held pitch whose level jumps by `reattack` dB from one step to the next is struck
    again, and with None a held pitch is one note however it moves. Two notes of one
    pitch back to back at a steady level read as one. With one voice, a step whose
    pitch differs from the matching steps either side takes theirs: in a real mix one
    step in eight or so goes to a neighbour of the note held.
    """
    audio = np.asarray(audio, dtype=np.float64)
    audio = audio[:, None] if audio.ndim == 1 else audio
    if reference is not None:
        reference = np.asarray(reference, dtype=np.float64)
        reference = reference[:, None] if reference.ndim == 1 else reference
    size = int(round(WINDOW * rate))
    nfft = 1 << int(np.ceil(np.log2(size * PAD)))
    window = np.hanning(size)
    freqs = np.fft.rfftfreq(nfft, 1 / rate)
    pitches = np.arange(low, high + 1)
    centres = 440.0 * 2 ** ((pitches + tune - 69) / 12)
    edges = [(np.searchsorted(freqs, c * 2 ** (-BAND / 12)), np.searchsorted(freqs, c * 2 ** (BAND / 12), "right"))
             for c in centres]

    count = int(round((end - start) / step))
    levels = np.zeros((count, len(pitches)))
    for s in range(count):
        beat = start + (s + 0.5) * step
        spectrum = _spectrum(audio, rate, float(grid.time_at(beat)), size, nfft, window)
        if before is not None:
            spectrum = np.maximum(0, spectrum - _spectrum(audio, rate, float(grid.time_at(beat - before)),
                                                          size, nfft, window))
        elif reference is not None:
            spectrum = np.maximum(0, spectrum - _spectrum(reference, rate, float(grid.time_at(beat)),
                                                          size, nfft, window))
        levels[s] = [spectrum[a:b].max() if b > a else 0.0 for a, b in edges]

    if period:
        size_ = int(round(period / step))
        if size_ < 1 or count % size_:
            raise ValueError("the passage must hold a whole number of periods")
        levels = np.tile(levels.reshape(count // size_, size_, -1).mean(axis=0), (count // size_, 1))

    loudest = levels.max()
    if loudest <= 0:
        return []
    db = 20 * np.log10(np.maximum(levels, 1e-12) / loudest)
    chosen = np.zeros_like(levels, dtype=bool)
    for s in range(count):
        kept: list[int] = []
        for i in np.argsort(-levels[s]):
            if db[s, i] < threshold or len(kept) == voices:
                break
            # A peak, not the skirt of the semitone beside a louder one
            if (i > 0 and levels[s, i - 1] > levels[s, i]) or (i + 1 < len(pitches) and levels[s, i + 1] > levels[s, i]):
                continue
            if any(i - k in _HARMONICS for k in kept):
                continue
            kept.append(i)
        chosen[s, kept] = True

    if voices == 1:
        picked = [int(np.flatnonzero(row)[0]) if row.any() else None for row in chosen]
        for s in range(1, count - 1):
            before_, after = picked[s - 1], picked[s + 1]
            if before_ is not None and before_ == after and picked[s] not in (None, before_):
                chosen[s] = False
                chosen[s, before_] = True
                db[s, before_] = max(db[s - 1, before_], db[s + 1, before_])

    out: list[Note] = []
    for i, pitch in enumerate(pitches):
        s = 0
        while s < count:
            if not chosen[s, i]:
                s += 1
                continue
            first = s
            s += 1
            while s < count and chosen[s, i] and (reattack is None or db[s, i] - db[s - 1, i] < reattack):
                s += 1
            peak = db[first:s, i].max()
            velocity = int(round(np.interp(peak, [threshold, 0.0], [40, 127])))
            out.append(Note(start + first * step, (s - first) * step, int(pitch), velocity))
    out.sort(key=lambda n: (n.start, n.pitch))
    return out
