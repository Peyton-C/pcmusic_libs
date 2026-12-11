"""A catalog of a stem collection: every stem file's tags, grouped into songs, each song's
copies ranked by how clean their stems are.

Which files are one song, and when a game's cut stands in for the album cut, are pink
diamond's rules (SongName.key and Library.sameCut in its Library and MCPServer), so a song
is the same song in both. The catalog the mashup scripts built, scout.py, matched titles
against a list of edition suffixes and ranked by folder; this reads the source marker
instead, so a file ranks the same wherever it sits.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import ffmpeg as ff
from .key import Key, parse_key
from .markers import AUDIO, UNMARKED, Source, split_title

SCHEMA = "pcmusic.catalog"
VERSION = 1

# Two copies within this many seconds are the same cut
SAME_CUT = 5.0
# Files are probed this many at a time, as pink diamond reads its library
WORKERS = 8

# Where a credit's first artist ends. Sources credit one recording differently: Just Dance
# is "Lady Gaga" in Rock Band and "Lady Gaga ft. Colby O'Donis" in Fortnite Festival.
_CREDIT_BREAKS = (",", "&", ";", "(", " ft ", " ft.", " feat ", " feat.", " featuring ", " f. ", " f/", " x ", " with ")


def _fold(text: str) -> str:
    """Lowercase, without accents, width or punctuation, with $ read as s (Ke$ha, A$AP)."""
    plain = unicodedata.normalize("NFKD", text).casefold().replace("$", "s")
    return "".join(c for c in plain if c.isalnum() and not unicodedata.combining(c))


def first_artist(artist: str) -> str:
    first = artist.lower()
    for mark in _CREDIT_BREAKS:
        if (at := first.find(mark)) >= 0:
            first = first[:at]
    return first


def split_note(title: str) -> tuple[str, Source | None, str | None]:
    """The title without its marker, the source the marker names, and the user's own note
    after it. bejeweled writes a suffix the user asked for after the marker, as
    `mark_title` does, and a note marks a copy to know about: Sexxx Dreams is
    "Sexxx Dreams (Official) BAD!!!", for stems that were never properly mastered."""
    name, source = split_title(title)
    if source is not None:
        return name, source, None
    trimmed = title.strip()
    close = trimmed.rfind(")")
    if close > 0 and "(" not in trimmed[close:]:
        name, source = split_title(trimmed[:close + 1])
        if source is not None:
            return name, source, trimmed[close + 1:].strip() or None
    return title, None, None


def song_key(title: str, artist: str) -> str:
    """What a song is called whichever file it is: its first artist and its title without
    the marker, folded. Files that share it are copies of one song.

    The rest of the title is kept whole, so a feature or a version in it parts two
    recordings: Cheap Thrills (feat. Sean Paul) on the game files is the remix, and All Too
    Well stays apart from its ten-minute version.
    """
    return _fold(first_artist(artist)) + "|" + _fold(split_note(title)[0])


def file_key(path) -> str:
    """Changes when the file at `path` does: its path, size and modification time."""
    stat = os.stat(path)
    return hashlib.sha256(f"{os.path.abspath(path)}|{stat.st_size}|{stat.st_mtime}".encode()).hexdigest()[:20]


@dataclass
class File:
    """One stem file and what its tags say."""

    path: str
    title: str
    artist: str = ""
    bpm: float | None = None
    key: Key | None = None
    genre: str | None = None
    year: str | None = None
    duration: float = 0.0
    file_key: str = ""

    @property
    def source(self) -> Source:
        """The marker in the title, or else in the file's name, as markers.source_of reads it."""
        file_name = os.path.basename(self.path)
        if not file_name.lower().endswith(".stem.mp4"):
            return AUDIO
        return split_note(self.title)[1] or split_note(file_name[:-len(".stem.mp4")])[1] or UNMARKED

    @property
    def name(self) -> str:
        """The title without its marker or note."""
        return split_note(self.title)[0]

    @property
    def note(self) -> str | None:
        """What the user wrote after the marker, if anything."""
        return split_note(self.title)[2]

    @property
    def song(self) -> str:
        return song_key(self.title, self.artist)

    def to_dict(self) -> dict:
        return {"path": self.path, "title": self.title, "artist": self.artist, "bpm": self.bpm,
                "key": self.key.name if self.key else None, "genre": self.genre, "year": self.year,
                "duration": self.duration, "file_key": self.file_key}

    @classmethod
    def from_dict(cls, fields: dict) -> "File":
        return cls(fields["path"], fields["title"], fields.get("artist") or "", fields.get("bpm"),
                   _key(fields.get("key")), fields.get("genre"), fields.get("year"),
                   fields.get("duration") or 0.0, fields.get("file_key") or "")


def _key(text) -> Key | None:
    try:
        return parse_key(text) if text else None
    except ValueError:
        return None


def _tags(info: dict) -> dict:
    """Tags from ffprobe output, as bejeweled reads them. Keys vary by container."""
    tags = {}
    for stream in info.get("streams", []):
        tags.update({k.lower(): v for k, v in (stream.get("tags") or {}).items()})
    tags.update({k.lower(): v for k, v in (info.get("format", {}).get("tags") or {}).items()})

    def first(*keys):
        return next((tags[k].strip() for k in keys if str(tags.get(k, "")).strip()), None)

    year = re.search(r"\d{4}", first("date", "year", "originaldate") or "")
    try:
        bpm = float(first("bpm", "tbpm", "tmpo") or 0) or None
    except ValueError:
        bpm = None
    return {"title": first("title"), "artist": first("artist", "album_artist"), "bpm": bpm,
            "key": first("initialkey", "tkey", "key"), "genre": first("genre"),
            "year": year.group(0) if year else None}


def read_file(path, *, ffmpeg: str | None = None) -> File:
    """A stem file's tags. An untagged file is named by its file name."""
    info = ff.probe(str(path), ffmpeg=ffmpeg)
    tags = _tags(info)
    name = os.path.basename(str(path))
    title = tags["title"] or (name[:-len(".stem.mp4")] if name.lower().endswith(".stem.mp4") else os.path.splitext(name)[0])
    duration = float(info.get("format", {}).get("duration") or 0.0)
    return File(str(path), title, tags["artist"] or "", tags["bpm"], _key(tags["key"]), tags["genre"],
                tags["year"], round(duration, 2), file_key(path))


def stem_files(folders) -> list[str]:
    """Every .stem.mp4 in the folders and their subfolders, in name order."""
    found = []
    for folder in [folders] if isinstance(folders, (str, os.PathLike)) else folders:
        for root, dirs, names in os.walk(folder):
            dirs.sort()
            found += [os.path.join(root, n) for n in sorted(names)
                      if n.lower().endswith(".stem.mp4") and not n.startswith("._")]
    return found


def scan(folders, *, cache=None, ffmpeg: str | None = None) -> list[File]:
    """Every stem file in the folders, with its tags.

    With `cache`, a JSON file, tags read before are kept there and read again only for a
    file that has changed since, so scanning a library a second time takes a moment.
    """
    paths = stem_files(folders)
    known = {}
    if cache and os.path.exists(cache):
        try:
            known = {f.path: f for f in read(cache)}
        except (ValueError, KeyError, json.JSONDecodeError):
            known = {}
    keys = {p: file_key(p) for p in paths}
    stale = [p for p in paths if p not in known or known[p].file_key != keys[p]]
    with ThreadPoolExecutor(WORKERS) as pool:
        fresh = dict(zip(stale, pool.map(lambda p: _read_or_none(p, ffmpeg), stale)))
    files = [fresh[p] if p in fresh else known[p] for p in paths]
    files = [f for f in files if f is not None]
    if cache:
        write(cache, files)
    return files


def _read_or_none(path, ffmpeg):
    try:
        return read_file(path, ffmpeg=ffmpeg)
    except ff.FFmpegError:
        return None


def write(path, files) -> None:
    """Files as the catalog JSON, which a scan reads back as its cache."""
    doc = {"schema": SCHEMA, "version": VERSION, "files": [f.to_dict() for f in files]}
    with open(path, "w", encoding="utf-8") as out:
        json.dump(doc, out, ensure_ascii=False, indent=1)
        out.write("\n")


def read(path) -> list[File]:
    with open(path, encoding="utf-8") as source:
        doc = json.load(source)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError("not a pcmusic catalog")
    if doc.get("version") != VERSION:
        raise ValueError(f"pcmusic catalog version {doc.get('version')}, this reads {VERSION}")
    return [File.from_dict(f) for f in doc["files"]]


@dataclass
class Song:
    """One song and every copy of it, cleanest first."""

    key: str
    copies: list[File] = field(default_factory=list)

    @property
    def best(self) -> File:
        """The cleanest copy, whatever its cut."""
        return self.copies[0]

    @property
    def album_length(self) -> float | None:
        """The longest cut that is not a game's, or None with only game cuts."""
        lengths = [c.duration for c in self.copies if not c.source.game_cut and c.duration > 0]
        return max(lengths) if lengths else None

    def is_album_cut(self, copy: File) -> bool:
        """Whether a copy is the album cut. A game shortens a song to fit it: Therefore I
        Am runs 80 s in Rock Band and 171 s in Fortnite Festival. A game's cut counts
        only within 5 s of the longest cut that is not a game's, and with no such cut
        to measure against, it counts."""
        album = self.album_length
        if not copy.source.game_cut or album is None:
            return True
        return copy.duration > 0 and abs(copy.duration - album) <= SAME_CUT

    @property
    def album_cut(self) -> File:
        """The cleanest copy that is the album cut."""
        return next(c for c in self.copies if self.is_album_cut(c))

    def _tag(self, name):
        return next((getattr(c, name) for c in self.copies if getattr(c, name)), None)

    @property
    def title(self) -> str:
        return self.best.name

    @property
    def artist(self) -> str:
        return self.best.artist

    @property
    def bpm(self) -> float | None:
        """The cleanest copy's tagged tempo, or the next that has one."""
        return self._tag("bpm")

    @property
    def tonality(self) -> Key | None:
        """The cleanest copy's tagged key, or the next that has one."""
        return self._tag("key")

    def to_dict(self) -> dict:
        return {"key": self.key, "title": self.title, "artist": self.artist, "bpm": self.bpm,
                "tonality": self.tonality.name if self.tonality else None,
                "best": self.best.path, "album_cut": self.album_cut.path,
                "copies": [{"path": c.path, "source": c.source.label, "rank": c.source.rank,
                            "duration": c.duration, "note": c.note} for c in self.copies]}


def songs(files) -> list[Song]:
    """Files grouped into songs, each song's copies cleanest first and, where two rank
    the same, longest first. Songs come in the order their first file did."""
    grouped: dict[str, Song] = {}
    for f in files:
        grouped.setdefault(f.song, Song(f.song)).copies.append(f)
    for song in grouped.values():
        song.copies.sort(key=lambda c: (c.source.rank, -c.duration))
    return list(grouped.values())
