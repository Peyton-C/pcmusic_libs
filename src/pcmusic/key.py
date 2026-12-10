"""Musical keys: reading them, naming them, and how two keys relate.

A key is a tonic pitch class, 0 for C up to 11 for B, and whether it is minor. Keys are
written as bejeweled writes them, Ab for A flat major and Abm for its minor, with every
black key spelled as a flat. Camelot numbers, 8B for C major and 8A for A minor, read
and write too.

The arithmetic is Crystalize's, made general.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
_LETTERS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_ACCIDENTALS = {"": 0, "#": 1, "♯": 1, "b": -1, "♭": -1}
_KEY = re.compile(r"([A-G])([#♯b♭]?)\s*(m|min|minor|maj|major)?", re.I)
_CAMELOT = re.compile(r"(1[0-2]|[1-9])\s*([AB])", re.I)


@dataclass(frozen=True)
class Key:
    pitch: int
    minor: bool = False

    def __post_init__(self):
        if isinstance(self.pitch, bool) or not isinstance(self.pitch, int) or not 0 <= self.pitch < 12:
            raise ValueError("a key's pitch is a pitch class from 0 (C) to 11 (B)")

    @property
    def name(self) -> str:
        return NAMES[self.pitch] + ("m" if self.minor else "")

    def __str__(self) -> str:
        return self.name

    @property
    def relative(self) -> "Key":
        """The key with the same notes in the other mode: Am for C, C for Am."""
        return Key((self.pitch + 3) % 12, False) if self.minor else Key((self.pitch - 3) % 12, True)

    @property
    def camelot(self) -> str:
        """The key's place on the Camelot wheel: 8B for C major, 8A for A minor."""
        major = self.relative.pitch if self.minor else self.pitch
        # Each step clockwise is a fifth up, seven semitones, and C major sits at 8
        return f"{(major * 7 % 12 + 7) % 12 + 1}{'A' if self.minor else 'B'}"


def parse_key(text: str) -> Key:
    """A key from Ab, Abm, F#m, "A minor", "C major" or a Camelot number such as 8A."""
    text = text.strip()
    if match := _CAMELOT.fullmatch(text):
        number, letter = int(match[1]), match[2].upper()
        # Seven is its own inverse mod 12, so this undoes the fifths in `camelot`
        major = Key((number - 8) * 7 % 12)
        return major.relative if letter == "A" else major
    if match := _KEY.fullmatch(text):
        letter, accidental, mode = match.groups()
        # The pattern ignores case, so "bb" and "BB" both arrive as letter b, accidental b
        pitch = (_LETTERS[letter.upper()] + _ACCIDENTALS[accidental.lower()]) % 12
        return Key(pitch, bool(mode) and mode.lower() in ("m", "min", "minor"))
    raise ValueError(f"not a key: {text!r}, write it as Ab for major, Abm for minor, or 8A")


def relation(a: Key, b: Key) -> str:
    """same, relative, fifth (a neighbour on the Camelot wheel) or clash."""
    if a == b:
        return "same"
    if a.relative == b:
        return "relative"
    (na, la), (nb, lb) = _wheel(a), _wheel(b)
    if la == lb and (na - nb) % 12 in (1, 11):
        return "fifth"
    return "clash"


def _wheel(key: Key) -> tuple[int, str]:
    return int(key.camelot[:-1]), key.camelot[-1]


def shift(source: Key, target: Key) -> int:
    """Semitones to move `source` so it shares its notes with `target`, from -6 to +5.

    Keys of different modes are matched through the relative, so Am needs no shift to
    sit over C, and A moves up 3, to C, to sit over Am. A tritone goes down.
    """
    a = source.relative.pitch if source.minor else source.pitch
    b = target.relative.pitch if target.minor else target.pitch
    semitones = (b - a) % 12
    return semitones - 12 if semitones >= 6 else semitones
