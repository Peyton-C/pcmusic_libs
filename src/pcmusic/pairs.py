"""Pairs of songs that could be mashed up: keys that sit together, tempos close enough to
meet, ranked.

From the mashup scripts match.py and match2.py: same or relative key, tempo within 2.2
BPM, or within 3.0 at half or double time, and the same artist never paired with itself.
Two things are new. A pair may be matched by shifting one song a few semitones, off by
default, and the score is in the open as its parts. The scripts scored a pair by its
folders, 10 a tier; this scores it by the source markers, whose ranks are about 10 a
class apart, so the weighing is near the scripts'.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import key as keys
from .catalog import Song, _fold, first_artist

# Points for how the keys sit, before any shift: the scripts' 18 and 6
SAME_KEY = 18.0
RELATIVE_KEY = 6.0
# Points off for each semitone a song is shifted. A shifted vocal is audibly processed,
# so one semitone costs as much as the gap between the same key and the relative
SHIFT = 6.0
# Points off for each BPM apart, after any halving or doubling, and once for half or double time
BPM = 2.0
HALF_TIME = 5.0


@dataclass
class Pair:
    a: Song
    b: Song
    relation: str          # same or relative, once b is shifted
    shift: int             # semitones to move b to sit with a
    factor: float          # b's tempo is compared at this multiple: 1, 0.5 or 2
    bpm_apart: float       # after the factor
    score: float

    def to_dict(self) -> dict:
        return {"a": self.a.key, "b": self.b.key, "a_title": self.a.title, "a_artist": self.a.artist,
                "b_title": self.b.title, "b_artist": self.b.artist,
                "a_key": self.a.tonality.name, "b_key": self.b.tonality.name,
                "a_bpm": self.a.bpm, "b_bpm": self.b.bpm, "relation": self.relation, "shift": self.shift,
                "factor": self.factor, "bpm_apart": round(self.bpm_apart, 2), "score": round(self.score, 1)}


def tempo_fit(a_bpm: float, b_bpm: float, *, tolerance: float = 2.2, half_double: float = 3.0
              ) -> tuple[float, float] | None:
    """The multiple b's tempo is compared at and how far apart the two then are in BPM,
    or None when they are too far apart. Straight time is tried first, then half and
    double, with their own looser tolerance."""
    apart = abs(a_bpm - b_bpm)
    if apart <= tolerance:
        return 1.0, apart
    if half_double:
        for factor in (2.0, 0.5):
            apart = abs(a_bpm - b_bpm * factor)
            if apart <= half_double:
                return factor, apart
    return None


def key_fit(a: keys.Key, b: keys.Key, *, max_shift: int = 0, relative: bool = True) -> tuple[str, int] | None:
    """How b sits with a, same or relative, and the semitones b moves to get there, or
    None beyond `max_shift`. With `relative` off, only the same key counts."""
    shift = keys.shift(b, a)
    if abs(shift) > max_shift:
        return None
    relation = "same" if a.minor == b.minor else "relative"
    if relation == "relative" and not relative:
        return None
    return relation, shift


def score(a: Song, b: Song, relation: str, shift: int, factor: float, apart: float) -> float:
    """Higher is better. Cleaner stems, keys that already agree and tempos that already
    meet each add to it."""
    points = -(a.best.source.rank + b.best.source.rank)
    points += (SAME_KEY if relation == "same" else RELATIVE_KEY) - SHIFT * abs(shift)
    points -= BPM * apart + (HALF_TIME if factor != 1.0 else 0.0)
    return points


def pairs(songs_a, songs_b=None, *, tolerance: float = 2.2, half_double: float = 3.0, max_shift: int = 0,
          relative: bool = True, same_artist: bool = False) -> list[Pair]:
    """Every pair of a song from `songs_a` and one from `songs_b`, or within `songs_a`
    alone, that fits, best first. A song with no tagged tempo or key is left out. Each
    pair appears once, whichever list each song came from."""
    within = songs_b is None
    songs_b = songs_a if within else songs_b
    usable = lambda s: s.bpm and s.tonality is not None
    left, right = [s for s in songs_a if usable(s)], [s for s in songs_b if usable(s)]
    artist = {s.key: _fold(first_artist(s.artist)) for s in (*left, *right)}
    seen, out = set(), []
    for a in left:
        for b in right:
            if a.key == b.key:
                continue
            if not same_artist and artist[a.key] == artist[b.key]:
                continue
            ident = frozenset((a.key, b.key))
            if ident in seen:
                continue
            tempo = tempo_fit(a.bpm, b.bpm, tolerance=tolerance, half_double=half_double)
            if tempo is None:
                continue
            fit = key_fit(a.tonality, b.tonality, max_shift=max_shift, relative=relative)
            if fit is None:
                continue
            seen.add(ident)
            relation, shift = fit
            factor, apart = tempo
            out.append(Pair(a, b, relation, shift, factor, apart, score(a, b, relation, shift, factor, apart)))
    out.sort(key=lambda p: -p.score)
    return out


def spread(found, *, per_song: int = 2) -> list[Pair]:
    """Pairs with each song in at most `per_song` of them, so a list shows variety rather
    than one song against everything in its key. Order is kept."""
    used: dict[str, int] = {}
    out = []
    for pair in found:
        if used.get(pair.a.key, 0) >= per_song or used.get(pair.b.key, 0) >= per_song:
            continue
        used[pair.a.key] = used.get(pair.a.key, 0) + 1
        used[pair.b.key] = used.get(pair.b.key, 0) + 1
        out.append(pair)
    return out
