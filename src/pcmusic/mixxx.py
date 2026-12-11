"""Mixxx's library: reading tracks, playlists and grids from its database, and writing a
beat grid and section cues to a track already in it.

Writing is bejeweled's. Mixxx takes a grid from a file's Serato tags only when it first
imports the file, and takes cues from a file only onto hotcues 1 to 8, the ones set by
hand. So the grid of a track already in the library, and every section cue, are written
to the database instead. Only the track's row and its hotcues change, and only while
Mixxx is closed, with the database copied aside before the first write.

Reading playlists is Rhinestone Heart's. Decoding the beats column joins the two: each
read part of what Mixxx stores.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import struct
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from .sections import SectionCue, is_section_label

# Section cues go on hotcues 9 to 32, so 1 to 8, the ones skins and controllers show,
# stay free for cues set by hand. Mixxx has 36. Hotcues count from 0 in the database.
FIRST_SECTION_CUE = 8
LAST_SECTION_CUE = 31
SECTION_CUES = LAST_SECTION_CUE - FIRST_SECTION_CUE + 1
# Mixxx's cue types (CueType in cueinfo.h)
HOTCUE = 1
FIRST_SOUND = 8
# Cue positions are in Mixxx's engine samples, two to a frame whatever the file holds
ENGINE_CHANNELS = 2
# How closely a track's grid must match one written before to count as that grid,
# allowing for Mixxx rounding beats to whole frames and Serato's 32-bit floats
SAME_GRID = 0.003
# How far apart, in seconds, a section cue and an old copy of it may sit
SAME_CUE = 0.5

# Where each kind of Mixxx build keeps its settings, newest first. The first is the Mac
# App Store sandbox, which macOS protects: reading it needs Full Disk Access.
LOCATIONS = (
    "~/Library/Containers/org.mixxx.mixxx/Data/Library/Application Support/Mixxx",
    "~/Library/Application Support/Mixxx",
    "~/.mixxx",
    "~/.local/share/mixxx",
    os.path.join(os.environ.get("LOCALAPPDATA", "~"), "Mixxx"),
)
_COLUMNS = {"beats", "beats_version", "beats_sub_version", "bpm", "bpm_lock", "samplerate"}
_CUE_COLUMNS = {"track_id", "type", "position", "hotcue", "label", "color"}


class MixxxError(RuntimeError):
    """The library cannot be read or written, and why."""


def find_database(explicit: str | None = None) -> str:
    """mixxxdb.sqlite: `explicit`, a file or the folder holding it, or else the first
    Mixxx's settings hold."""
    candidates = [explicit] if explicit else list(LOCATIONS)
    for candidate in candidates:
        path = os.path.abspath(os.path.expanduser(candidate))
        if os.path.isdir(path):
            path = os.path.join(path, "mixxxdb.sqlite")
        if os.path.isfile(path):
            return path
    if explicit:
        raise MixxxError(f"no Mixxx library at {explicit}")
    raise MixxxError("no Mixxx library found, pass the path to mixxxdb.sqlite or the folder holding it")


def is_running() -> bool:
    try:
        if os.name == "nt":
            listed = subprocess.run(["tasklist", "/FI", "IMAGENAME eq mixxx.exe", "/NH"],
                                    capture_output=True, text=True, timeout=20).stdout
            return "mixxx.exe" in listed.lower()
        return subprocess.run(["pgrep", "-ix", "mixxx"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


# ------------------------------------------------------------------------- beats

def _varint(n: int) -> bytes:
    out = b""
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out += bytes([byte | 0x80])
        else:
            return out + bytes([byte])


def _message(field: int, payload: bytes) -> bytes:
    return _varint(field << 3 | 2) + _varint(len(payload)) + payload


def _beat(frame: int) -> bytes:
    return _varint(1 << 3) + _varint(frame)


def beats_blob(grid, duration: float, rate: int) -> tuple[str, bytes]:
    """The beats column for a grid, and the version naming its format.

    A grid at one tempo is Mixxx's BeatGrid, a first beat and a BPM. One with tempo
    changes is a BeatMap, every beat listed, which Mixxx folds back into markers when it
    loads the track. Both are protobuf messages from Mixxx's beats.proto.
    """
    if len(grid.times) == 1:
        bpm = _message(1, _varint(1 << 3 | 1) + struct.pack("<d", grid.bpm))
        first = _message(2, _beat(round(grid.beat_zero * rate)))
        return "BeatGrid-2.0", bpm + first
    frames = [round(t * rate) for t in grid.beat_times(duration)]
    return "BeatMap-1.0", b"".join(_message(1, _beat(f)) for f in frames)


def _fields(data: bytes):
    """(field, wire type, value) for each field of a protobuf message: varints as ints,
    doubles and floats as floats, length-delimited fields as bytes."""
    at = 0
    while at < len(data):
        key, at = _read_varint(data, at)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, at = _read_varint(data, at)
        elif wire == 1:
            value = struct.unpack_from("<d", data, at)[0]
            at += 8
        elif wire == 2:
            size, at = _read_varint(data, at)
            value = bytes(data[at:at + size])
            at += size
        elif wire == 5:
            value = struct.unpack_from("<f", data, at)[0]
            at += 4
        else:
            raise ValueError(f"protobuf wire type {wire} is not in beats.proto")
        yield field, wire, value


def _read_varint(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return value, at


def _int32(value) -> int:
    """A protobuf int32: a negative one is sent as a 64-bit varint."""
    value = int(value)
    return value - (1 << 64) if value >= 1 << 63 else value


def _frame(beat: bytes) -> int | None:
    return next((_int32(v) for f, w, v in _fields(beat) if f == 1 and w == 0), None)


def read_grid(version: str | None, blob: bytes | None, rate: int | None) -> tuple[float, float] | None:
    """The tempo and first beat in seconds of a steady grid, or None for no grid or a
    BeatMap. The first beat is wherever Mixxx's analyser started, which need not be a
    downbeat: Flashing Lights' grid starts three beats before one."""
    if not blob or not rate:
        return None
    try:
        if version == "BeatGrid-2.0":
            fields = {f: v for f, _, v in _fields(blob)}
            bpm = next((v for f, w, v in _fields(fields.get(1, b"")) if f == 1 and w == 1), None)
            frame = _frame(fields.get(2, b"")) or 0
            return (bpm, frame / rate) if isinstance(bpm, float) and bpm > 0 else None
        if version == "BeatGrid-1.0" and len(blob) == 16:
            # BeatGridV1Data in beats.cpp: the tempo, then the first beat in frames
            bpm, frame = struct.unpack("<dd", blob)
            return (bpm, frame / rate) if bpm > 0 else None
    except (IndexError, ValueError, TypeError, struct.error):
        return None
    return None


def read_beats(version: str | None, blob: bytes | None, rate: int | None, duration: float):
    """Every beat time the beats column holds up to `duration`, or None for a format
    this cannot read."""
    steady = read_grid(version, blob, rate)
    if steady is not None:
        bpm, first = steady
        count = int((duration - first) * bpm / 60) + 1
        return first + np.arange(max(count, 1)) * 60 / bpm
    if version == "BeatMap-1.0" and blob and rate:
        try:
            frames = [_frame(v) for f, _, v in _fields(blob) if f == 1]
        except (IndexError, ValueError, struct.error):
            return None
        return np.array([f for f in frames if f is not None], dtype=float) / rate
    return None


def same_beats(these, those) -> bool:
    """Whether two lists of beat times are the same grid where both run.

    Both ways round, since every beat of a grid is also a beat of it doubled.
    """
    if these is None or those is None or len(these) < 2 or len(those) < 2:
        return False
    start, stop = max(these[0], those[0]), min(these[-1], those[-1])

    def within(a, b):
        inside = a[(a >= start - SAME_GRID) & (a <= stop + SAME_GRID)]
        if len(inside) < 2:
            return False
        at = np.clip(np.searchsorted(b, inside), 1, len(b) - 1)
        nearest = np.minimum(np.abs(inside - b[at - 1]), np.abs(inside - b[at]))
        return bool(nearest.max() < SAME_GRID)

    return within(these, those) and within(those, these)


# ---------------------------------------------------------------------- library

@dataclass(frozen=True)
class Track:
    id: int
    location: str
    title: str
    artist: str
    duration: float
    bpm: float
    missing: bool
    grid: tuple[float, float] | None   # (bpm, first beat), as read_grid gives it
    first_sound: float | None          # where Mixxx's analyser found the sound start


class Library:
    def __init__(self, database: str, *, backup_dir: str | None = None):
        """A library to read, and with `backup_dir`, where the database is copied before
        the first write, one to write too. A library to write is checked for the columns
        writing needs, and refused without them before anything else happens."""
        self.database = str(database)
        self.backup_dir = backup_dir
        if backup_dir is None:
            return
        try:
            db = sqlite3.connect(f"file:{self.database}?mode=ro", uri=True)
            try:
                columns = {row[1] for row in db.execute("PRAGMA table_info(library)")}
                cue_columns = {row[1] for row in db.execute("PRAGMA table_info(cues)")}
            finally:
                db.close()
        except sqlite3.Error as e:
            raise MixxxError(f"{self.database}: {e}") from e
        missing = (_COLUMNS - columns) | (_CUE_COLUMNS - cue_columns)
        if missing:
            raise MixxxError(f"{self.database} is not a Mixxx library pcmusic knows, it has no "
                             f"{', '.join(sorted(missing))}, so it has been left alone")

    # ---------------------------------------------------------------- reading

    def _query(self, sql: str, args=()) -> list[tuple]:
        try:
            with sqlite3.connect(f"file:{self.database}?mode=ro", uri=True, timeout=5) as db:
                return db.execute(sql, args).fetchall()
        except sqlite3.OperationalError as e:
            raise MixxxError(f"cannot read Mixxx's library at {self.database}: {e}. Reading it "
                             "needs Full Disk Access for the app doing the reading") from e

    def playlist(self, name: str) -> list[Track]:
        """A playlist's tracks in its own order, which is the order its view shows
        sorted by # ascending. Missing files are kept, since the view shows them too.
        History playlists are hidden in Mixxx and refused here."""
        rows = self._query(
            "SELECT l.id, t.location, l.title, l.artist, l.duration, l.bpm, t.fs_deleted, "
            "l.beats_version, l.beats, l.samplerate, s.position "
            "FROM Playlists p JOIN PlaylistTracks pt ON pt.playlist_id = p.id "
            "JOIN library l ON l.id = pt.track_id JOIN track_locations t ON t.id = l.location "
            "LEFT JOIN (SELECT track_id, MIN(position) AS position FROM cues "
            f"WHERE type = {FIRST_SOUND} AND position >= 0 GROUP BY track_id) s "
            "ON s.track_id = l.id "
            "WHERE p.name = ? AND p.hidden = 0 ORDER BY pt.position", (name,))
        if not rows and not self._query("SELECT 1 FROM Playlists WHERE name = ? AND hidden = 0", (name,)):
            raise MixxxError(f"Mixxx has no playlist named {name!r}")
        return [Track(id=r[0], location=r[1], title=r[2] or "", artist=r[3] or "", duration=r[4] or 0.0,
                      bpm=r[5] or 0.0, missing=bool(r[6]), grid=read_grid(r[7], r[8], r[9]),
                      first_sound=r[10] / ENGINE_CHANNELS / r[9] if r[10] is not None and r[9] else None)
                for r in rows]

    # ---------------------------------------------------------------- writing

    def check_closed(self) -> None:
        if is_running():
            raise MixxxError("Mixxx is open. Quit it first, it keeps tracks in memory and "
                             "would write its own over these.")

    def backup(self) -> str:
        """Keep the database as it was before pcmusic first wrote to it."""
        if self.backup_dir is None:
            raise MixxxError("this library was opened to read, give it a backup_dir to write")
        kept = os.path.join(self.backup_dir, "mixxxdb.sqlite")
        if not os.path.exists(kept):
            os.makedirs(self.backup_dir, exist_ok=True)
            shutil.copy2(self.database, kept)
        return kept

    @contextmanager
    def writing(self):
        self.check_closed()
        self.backup()
        db = sqlite3.connect(self.database, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")
        except sqlite3.OperationalError as e:
            raise MixxxError(f"{self.database}: {e}") from e
        finally:
            db.close()

    @staticmethod
    def find_track(db, path: str):
        """The track's row, or None when the file is not in the library."""
        for candidate in dict.fromkeys((os.path.abspath(path), os.path.realpath(path))):
            row = db.execute(
                "SELECT library.id, library.samplerate, library.bpm_lock, library.beats, "
                "library.beats_version FROM library JOIN track_locations "
                "ON library.location = track_locations.id WHERE track_locations.location = ? "
                "AND library.mixxx_deleted IS NOT 1", (candidate,)).fetchone()
            if row:
                return row
        return None

    def write(self, path: str, grid=None, duration: float = 0.0, cues: list[SectionCue] = (), *,
              ours=None, replace_grid: bool = False, replace_cues: bool = False) -> dict:
        """Give a track its grid and its section cues on hotcues 9 to 32.

        A locked BPM means a grid to keep, so a locked track keeps its grid unless
        `replace_grid`, or unless it is one of `ours`, the beat times of grids the caller
        wrote to the file, which Mixxx locked when it imported one. Hotcues 1 to 8 are
        never touched. Section cues written before are replaced, and any other cue on 9
        to 32 keeps all of them where they are unless `replace_cues`.
        """
        with self.writing() as db:
            found = self.find_track(db, path)
            if found is None:
                return {"in_library": False}
            track_id, rate, locked, beats, version = found
            done = {"in_library": True, "grid": False, "locked": False, "cues": 0,
                    "kept_cues": 0, "moved": 0}
            if (grid is not None or cues) and not rate:
                raise MixxxError(f"Mixxx has no sample rate for {path}, load it once first")
            if grid is not None:
                held = read_beats(version, beats, rate, duration)
                # A lock with no grid behind it protects nothing: Mixxx locks a track it
                # could not open on import, when the file's tags carry a lock
                if (locked and beats and not replace_grid
                        and not any(same_beats(held, o) for o in ours or ())):
                    done["locked"] = True
                else:
                    version, blob = beats_blob(grid, duration, rate)
                    db.execute("UPDATE library SET beats = ?, beats_version = ?, "
                               "beats_sub_version = '', bpm = ?, bpm_lock = 1 WHERE id = ?",
                               (blob, version, round(grid.bpm, 6), track_id))
                    done["grid"] = True
            if cues:
                existing = db.execute(
                    "SELECT id, label FROM cues WHERE track_id = ? AND type = ? AND hotcue >= ? "
                    "AND hotcue <= ?", (track_id, HOTCUE, FIRST_SECTION_CUE, LAST_SECTION_CUE)).fetchall()
                others = [i for i, label in existing if not is_section_label(label)]
                if others and not replace_cues:
                    done["kept_cues"] = len(others)
                    return done
                db.executemany("DELETE FROM cues WHERE id = ?", [(i,) for i, _ in existing])
                # Section cues on 1 to 8 came from tags an earlier bejeweled wrote. Only
                # the ones that are the same section in the same place are taken off.
                low = db.execute(
                    "SELECT id, label, position FROM cues WHERE track_id = ? AND type = ? "
                    "AND hotcue >= 0 AND hotcue < ?", (track_id, HOTCUE, FIRST_SECTION_CUE)).fetchall()
                moved = [i for i, label, position in low if any(
                    cue.label == label and abs(cue.start - position / ENGINE_CHANNELS / rate) < SAME_CUE
                    for cue in cues)]
                db.executemany("DELETE FROM cues WHERE id = ?", [(i,) for i in moved])
                done["moved"] = len(moved)
                for index, cue in enumerate(cues[:SECTION_CUES], FIRST_SECTION_CUE):
                    db.execute("INSERT INTO cues (track_id, type, position, length, hotcue, "
                               "label, color) VALUES (?, ?, ?, 0, ?, ?, ?)",
                               (track_id, HOTCUE, ENGINE_CHANNELS * round(cue.start * rate), index, cue.label,
                                int(cue.color.lstrip("#"), 16)))
                done["cues"] = min(len(cues), SECTION_CUES)
            return done
