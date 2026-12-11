"""Notes, and standard MIDI files to hold them.

The writer is Housewife's gen_v3.py made general: format 1, 480 ticks a beat, one track
for the tempo map and one per part. Times are in song beats, counted as everywhere in
pcmusic: beat 0 is the first downbeat. A file starts at a chosen beat, so its tick 0 is
that beat, and its tempo map comes from a Grid, changes and all, so the file plays in
time with the recording it was taken from.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field, replace

from .grid import Grid
from .key import Key

PPQ = 480
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_LETTERS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


@dataclass(frozen=True)
class Note:
    start: float        # song beats
    length: float       # beats
    pitch: int          # MIDI note number, 60 is middle C
    velocity: int = 100

    @property
    def end(self) -> float:
        return self.start + self.length


@dataclass
class Part:
    """One track of notes, on one channel, with its General MIDI program. `controls` are
    (beat, controller, value) and `bends` (beat, value from -8192 to 8191), for
    expression and pitch bends as Housewife's lead used them."""

    name: str
    notes: list[Note] = field(default_factory=list)
    program: int | None = None
    channel: int = 0
    controls: list[tuple[float, int, int]] = field(default_factory=list)
    bends: list[tuple[float, int]] = field(default_factory=list)


def note_number(name: str) -> int:
    """C4 is 60, as most software and Housewife's scripts number it."""
    name = name.strip()
    letter, rest = name[0].upper(), name[1:]
    shift = 0
    while rest[:1] in ("#", "b"):
        shift += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    return (int(rest) + 1) * 12 + _LETTERS[letter] + shift


def note_name(number: int) -> str:
    return f"{NAMES[number % 12]}{number // 12 - 1}"


def transpose(notes, semitones: int) -> list[Note]:
    return [replace(n, pitch=n.pitch + semitones) for n in notes]


def snap_to_key(notes, key: Key) -> list[Note]:
    """Notes outside a key's scale moved to the nearest note in it, down where two are
    as near. Notes already in it stay."""
    from .harmony import scale
    allowed = scale(key)

    def nearest(pitch):
        for step in (0, -1, 1, -2, 2):
            if (pitch + step) % 12 in allowed:
                return pitch + step
        return pitch
    return [replace(n, pitch=nearest(n.pitch)) for n in notes]


def quantize(notes, step: float = 0.25) -> list[Note]:
    """Starts and ends moved to the nearest `step` of a beat, a sixteenth by default.
    A note never shrinks below one step."""
    out = []
    for n in notes:
        start = round(n.start / step) * step
        end = max(start + step, round(n.end / step) * step)
        out.append(replace(n, start=start, length=end - start))
    return out


# ---------------------------------------------------------------------- writing

def _vlq(n: int) -> bytes:
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def _chunk(events: list[tuple[int, int, bytes]], end: int | None = None) -> bytes:
    """A track chunk from (tick, order, bytes). Within a tick, lower order goes first, so a
    note ends before another starts on the same pitch."""
    buf, last = bytearray(), 0
    for tick, _, data in sorted(events, key=lambda e: (e[0], e[1])):
        buf += _vlq(tick - last) + data
        last = tick
    buf += _vlq(max(0, (end or last) - last)) + b"\xFF\x2F\x00"
    return b"MTrk" + struct.pack(">I", len(buf)) + bytes(buf)


def _text(kind: int, text: str) -> bytes:
    raw = text.encode("utf-8")
    return bytes([0xFF, kind]) + _vlq(len(raw)) + raw


def tempo_map(grid: Grid, start: float = 0.0, end: float | None = None) -> list[tuple[float, float]]:
    """(beat, BPM) wherever the grid's tempo moves, from `start`, the first at `start`."""
    out = []
    for beat, bpm in zip(grid.beats, grid.tempos):
        if end is not None and beat >= end:
            break
        if beat <= start:
            out = [(start, float(bpm))]
        else:
            out.append((float(beat), float(bpm)))
    return out or [(start, float(grid.tempos[0]))]


def write(path, parts: list[Part], tempo: Grid | float, *, start: float = 0.0, end: float | None = None,
          title: str | None = None, ppq: int = PPQ) -> None:
    """Parts as a format 1 MIDI file whose first tick is song beat `start`. `tempo` is a
    Grid, whose changes become tempo events, or one BPM. Notes before `start` are left
    out. `end`, in beats, places the end of every track, so a renderer plays on past the
    last note to let it ring."""
    grid = tempo if isinstance(tempo, Grid) else Grid(float(tempo), 0.0)

    def tick(beat):
        return max(0, int(round((beat - start) * ppq)))

    last = max([n.end for p in parts for n in p.notes] + [start])
    end_tick = tick(end) if end is not None else tick(last)
    head = [(0, 0, _text(0x03, title or "pcmusic")), (0, 0, b"\xFF\x58\x04\x04\x02\x18\x08")]
    for beat, bpm in tempo_map(grid, start, end if end is not None else last):
        head.append((tick(beat), 0, b"\xFF\x51\x03" + int(round(60_000_000 / bpm)).to_bytes(3, "big")))
    chunks = [_chunk(head, end_tick)]
    for part in parts:
        ch = part.channel
        if not 0 <= ch < 16:
            raise ValueError(f"{part.name}: MIDI channels run 0 to 15")
        events = [(0, 0, _text(0x03, part.name))]
        if part.program is not None:
            events.append((0, 1, bytes([0xC0 | ch, part.program])))
        for beat, number, value in part.controls:
            events.append((tick(beat), 2, bytes([0xB0 | ch, number, max(0, min(127, int(value)))])))
        for beat, value in part.bends:
            v = max(0, min(16383, int(value) + 8192))
            events.append((tick(beat), 2, bytes([0xE0 | ch, v & 0x7F, v >> 7])))
        for n in part.notes:
            if n.end <= start:
                continue
            if not 0 <= n.pitch < 128:
                raise ValueError(f"{part.name}: note {n.pitch} is outside MIDI's 0 to 127")
            on, off = tick(n.start), max(tick(n.start) + 1, tick(n.end))
            events.append((on, 3, bytes([0x90 | ch, n.pitch, max(1, min(127, int(n.velocity)))])))
            events.append((off, 1, bytes([0x80 | ch, n.pitch, 0])))
        chunks.append(_chunk(events, max(end_tick, max((e[0] for e in events), default=0))))
    with open(path, "wb") as f:
        f.write(b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), ppq) + b"".join(chunks))


# ---------------------------------------------------------------------- reading

@dataclass
class MidiFile:
    parts: list[Part]
    tempos: list[tuple[float, float]]   # (beat from the file's start, BPM)
    ppq: int

    def seconds(self, beat: float) -> float:
        """Seconds from the file's start to a beat of it, through its tempo map."""
        at, total, bpm = 0.0, 0.0, 120.0
        for change, tempo in self.tempos:
            if change >= beat:
                break
            total += (change - at) * 60 / bpm
            at, bpm = change, tempo
        return total + (beat - at) * 60 / bpm


def read(path) -> MidiFile:
    """A MIDI file's notes by track, with programs, controllers and bends, and its tempo
    map. Beats count from the file's first tick. Tracks with no notes are left out."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"MThd":
        raise ValueError(f"{path}: not a MIDI file")
    size, fmt, count, ppq = struct.unpack(">IHHH", data[4:14])
    if ppq & 0x8000:
        raise ValueError(f"{path}: SMPTE timing is not read")
    at, parts, tempos = 8 + size, [], []
    for _ in range(count):
        if data[at:at + 4] != b"MTrk":
            raise ValueError(f"{path}: a track chunk is missing")
        length = struct.unpack(">I", data[at + 4:at + 8])[0]
        part, tempo = _track(data[at + 8:at + 8 + length], ppq)
        tempos += tempo
        if part.notes:
            parts.append(part)
        at += 8 + length
    tempos.sort()
    return MidiFile(parts, tempos or [(0.0, 120.0)], ppq)


def _read_vlq(data: bytes, at: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[at]
        at += 1
        value = value << 7 | (byte & 0x7F)
        if not byte & 0x80:
            return value, at


def _track(data: bytes, ppq: int) -> tuple[Part, list[tuple[float, float]]]:
    part, tempos = Part(""), []
    sounding: dict[tuple[int, int], tuple[int, int]] = {}
    tick, at, status = 0, 0, 0
    while at < len(data):
        delta, at = _read_vlq(data, at)
        tick += delta
        if data[at] & 0x80:
            status = data[at]
            at += 1
        kind = status & 0xF0
        if status == 0xFF:
            meta, at = data[at], at + 1
            length, at = _read_vlq(data, at)
            body = data[at:at + length]
            at += length
            if meta == 0x03 and not part.name:
                part.name = body.decode("utf-8", "replace")
            elif meta == 0x51:
                tempos.append((tick / ppq, 60_000_000 / int.from_bytes(body, "big")))
            elif meta == 0x2F:
                break
            continue
        if status in (0xF0, 0xF7):
            length, at = _read_vlq(data, at)
            at += length
            continue
        size = 1 if kind in (0xC0, 0xD0) else 2
        a, b = data[at], data[at + 1] if size == 2 else 0
        at += size
        ch = status & 0x0F
        part.channel = ch
        if kind == 0x90 and b > 0:
            sounding[(ch, a)] = (tick, b)
        elif kind == 0x80 or (kind == 0x90 and b == 0):
            if (ch, a) in sounding:
                on, velocity = sounding.pop((ch, a))
                part.notes.append(Note(on / ppq, (tick - on) / ppq, a, velocity))
        elif kind == 0xC0:
            part.program = a
        elif kind == 0xB0:
            part.controls.append((tick / ppq, a, b))
        elif kind == 0xE0:
            part.bends.append((tick / ppq, (b << 7 | a) - 8192))
    part.notes.sort(key=lambda n: (n.start, n.pitch))
    return part, tempos
