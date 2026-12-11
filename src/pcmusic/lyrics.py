"""Timed lyrics: one model that every source and storage format converts through.

A source format, Apple's TTML first, is read into the model. A storage format is written
from it and, where it holds enough, read back. pcmusic's own JSON is the complete copy, so
a storage format that holds less, such as bejeweled's tag, is always written from the
model and never replaces it.

The TTML reader is taken from the tool that saves Apple Music's cached lyrics, and the
bejeweled tag from bejeweled's sections.py, both unchanged in what they read and write.
Lyrics are licensed text: tests use made-up lines, never a real song's.
"""
from __future__ import annotations

import json
import os
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace

from .markers import split_title

SCHEMA = "pcmusic.lyrics"
VERSION = 1

# How far lyrics' length may sit from a file's before they are taken for another edit.
# Music's own duration runs past the true length by tens of milliseconds.
DURATION_TOLERANCE = 1.0

# How finely lyrics are timed: to the word, to the line, or not at all
TIMINGS = ("word", "line", "none")


class LyricsError(ValueError):
    """Lyrics that cannot be read, or that do not fit the file."""


@dataclass
class Syllable:
    text: str
    begin: float | None
    end: float | None


@dataclass
class Word:
    text: str
    begin: float | None
    end: float | None
    # A background vocal, which can overlap the lead's words
    background: bool = False
    # A word sung over several timed spans, as "sun-" "lit". Empty for one span.
    syllables: list[Syllable] = field(default_factory=list)


@dataclass
class Line:
    text: str
    begin: float | None = None
    end: float | None = None
    # The id of the agent singing it
    agent: str | None = None
    # Empty unless the lyrics are timed to the word
    words: list[Word] = field(default_factory=list)


@dataclass
class Part:
    """A labelled stretch of the song, such as Verse or Chorus, timed to the singing."""
    part: str | None
    begin: float | None
    end: float | None


@dataclass
class Agent:
    """A singer, or a group singing together."""
    id: str | None
    type: str | None = None


@dataclass
class Lyrics:
    lines: list[Line] = field(default_factory=list)
    parts: list[Part] = field(default_factory=list)
    agents: list[Agent] = field(default_factory=list)
    timing: str | None = None
    language: str | None = None
    # The length of the recording the lyrics are timed to
    duration: float | None = None
    isrc: str | None = None
    title: str | None = None
    artist: str | None = None
    leading_silence: float | None = None
    # Seconds to add for another mix of the song, by name: Apple gives {"spatial": -0.195}
    # where its Atmos mix runs 195 ms off the stereo one. Not applied unless asked.
    offsets: dict[str, float] = field(default_factory=dict)

    def fits(self, duration: float, tolerance: float = DURATION_TOLERANCE) -> bool:
        """Whether the lyrics are timed to a recording of this length, or say nothing of it.
        A Festival cut or an extended mix runs seconds longer or shorter."""
        return self.duration is None or abs(self.duration - duration) <= tolerance

    def check(self, duration: float, tolerance: float = DURATION_TOLERANCE) -> "Lyrics":
        if not self.fits(duration, tolerance):
            raise LyricsError(f"the lyrics are timed to a {self.duration:.1f} s version of the song, "
                              f"and this recording runs {duration:.1f} s")
        return self

    def shifted(self, seconds: float) -> "Lyrics":
        """The lyrics with every time moved by seconds, as for a mix in `offsets`."""
        def move(t):
            return None if t is None else round(t + seconds, 3)

        def word(w):
            return replace(w, begin=move(w.begin), end=move(w.end),
                           syllables=[replace(s, begin=move(s.begin), end=move(s.end)) for s in w.syllables])
        return replace(self,
                       lines=[replace(line, begin=move(line.begin), end=move(line.end),
                                      words=[word(w) for w in line.words]) for line in self.lines],
                       parts=[replace(p, begin=move(p.begin), end=move(p.end)) for p in self.parts])

    def lines_between(self, start: float, end: float) -> list[Line]:
        """The timed lines sung at any point from start to end."""
        return [line for line in self.lines
                if line.begin is not None and line.begin < end and (line.end or line.begin) > start]

    def text_between(self, start: float, end: float) -> str:
        return "\n".join(line.text for line in self.lines_between(start, end))


def _t(seconds) -> float | None:
    return None if seconds is None else round(float(seconds), 3)


# ------------------------------------------------------------------ pcmusic's JSON

def to_dict(lyrics: Lyrics) -> dict:
    """The lyrics as pcmusic's lyrics JSON, the complete copy."""
    def word(w: Word) -> dict:
        out = {"text": w.text, "begin": _t(w.begin), "end": _t(w.end), "background": w.background}
        if w.syllables:
            out["syllables"] = [{"text": s.text, "begin": _t(s.begin), "end": _t(s.end)} for s in w.syllables]
        return out

    return {
        "schema": SCHEMA,
        "version": VERSION,
        "title": lyrics.title,
        "artist": lyrics.artist,
        "isrc": lyrics.isrc,
        "language": lyrics.language,
        "duration": _t(lyrics.duration),
        "timing": lyrics.timing,
        "leading_silence": _t(lyrics.leading_silence),
        "offsets": {name: _t(value) for name, value in lyrics.offsets.items()},
        "agents": [{"id": a.id, "type": a.type} for a in lyrics.agents],
        "parts": [{"part": p.part, "begin": _t(p.begin), "end": _t(p.end)} for p in lyrics.parts],
        "lines": [{"begin": _t(line.begin), "end": _t(line.end), "agent": line.agent, "text": line.text,
                   "words": [word(w) for w in line.words]} for line in lyrics.lines],
    }


def _word(w: dict) -> Word:
    return Word(w.get("text", ""), w.get("begin"), w.get("end"), bool(w.get("background")),
                [Syllable(s.get("text", ""), s.get("begin"), s.get("end")) for s in w.get("syllables") or []])


def _lines(lines: list[dict]) -> list[Line]:
    return [Line(line.get("text", ""), line.get("begin"), line.get("end"), line.get("agent"),
                 [_word(w) for w in line.get("words") or []]) for line in lines]


def _parts(parts: list[dict]) -> list[Part]:
    return [Part(p.get("part"), p.get("begin"), p.get("end")) for p in parts]


def _agents(agents: list[dict]) -> list[Agent]:
    return [Agent(a.get("id"), a.get("type")) for a in agents]


def from_dict(doc: dict) -> Lyrics:
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise LyricsError("not pcmusic lyrics")
    if doc.get("version") != VERSION:
        raise LyricsError(f"pcmusic lyrics version {doc.get('version')}, this reads {VERSION}")
    return Lyrics(_lines(doc.get("lines", [])), _parts(doc.get("parts", [])), _agents(doc.get("agents", [])),
                  doc.get("timing"), doc.get("language"), doc.get("duration"), doc.get("isrc"),
                  doc.get("title"), doc.get("artist"), doc.get("leading_silence"), dict(doc.get("offsets") or {}))


def write(path, lyrics: Lyrics) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(to_dict(lyrics), file, ensure_ascii=False)
        file.write("\n")


def read(path) -> Lyrics:
    with open(path, encoding="utf-8") as file:
        return from_dict(json.load(file))


# ---------------------------------------------------------------------- Apple TTML

TTML = "{http://www.w3.org/ns/ttml}"
TTM = "{http://www.w3.org/ns/ttml#metadata}"
ITUNES = "{http://music.apple.com/lyric-ttml-internal}"
XML = "{http://www.w3.org/XML/1998/namespace}"


def parse_time(value: str | None) -> float | None:
    """TTML clock times as Apple writes them, "S.mmm", "M:SS.mmm" or "H:MM:SS.mmm", in
    seconds. Rounded to the millisecond so 60 + 6.631 stays 66.631."""
    if value is None or not value.strip():
        return None
    seconds = 0.0
    try:
        for part in value.strip().removesuffix("s").split(":"):
            seconds = seconds * 60 + float(part)
    except ValueError:
        raise LyricsError(f"unreadable TTML time {value!r}") from None
    return round(seconds, 3)


def _local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


_GAP = object()


def _tokens(el: ET.Element, background: bool):
    """The timed spans under `el` in order, as (span, background), with _GAP wherever
    whitespace separates two of them. Spans with nothing between them are syllables of
    one word: "Mid" "night" is written <span>Mid</span><span>night</span>."""
    if el.text and any(c.isspace() for c in el.text):
        yield _GAP
    for child in el:
        role = child.get(f"{TTM}role")
        if _local(child.tag) != "span":
            pass
        elif role == "x-bg":
            # Background vocals: an adlib never shares a word with the lead
            yield _GAP
            yield from _tokens(child, True)
            yield _GAP
        elif role:
            pass  # translations and transliterations, which have no timing of their own
        elif child.get("begin") is not None:
            yield child, background
        else:
            yield from _tokens(child, background)
        if child.tail and any(c.isspace() for c in child.tail):
            yield _GAP


def _ttml_words(p: ET.Element) -> list[Word]:
    words: list[Word] = []
    joined = False
    for token in _tokens(p, False):
        if token is _GAP:
            joined = False
            continue
        span, background = token
        syllable = Syllable("".join(span.itertext()), parse_time(span.get("begin")), parse_time(span.get("end")))
        if joined and words and words[-1].background == background:
            words[-1].syllables.append(syllable)
        else:
            words.append(Word("", None, None, background, [syllable]))
        joined = True
    for word in words:
        word.text = "".join(s.text for s in word.syllables)
        word.begin, word.end = word.syllables[0].begin, word.syllables[-1].end
        if len(word.syllables) == 1:
            word.syllables = []
    return words


def from_ttml(ttml: str | bytes) -> Lyrics:
    """Apple's lyric TTML. Lines carry their words only when timed to the word, and
    background vocals (ttm:role="x-bg") are words of their own. Apple's offsets for other
    mixes are kept, not applied, and translations are left out."""
    try:
        root = ET.fromstring(ttml)
    except ET.ParseError as e:
        raise LyricsError(f"not TTML: {e}") from None
    if _local(root.tag) != "tt":
        raise LyricsError(f"not TTML: the root is <{_local(root.tag)}>")
    timing = (root.get(f"{ITUNES}timing") or "Word").lower()

    lyrics = Lyrics(timing=timing, language=root.get(f"{XML}lang"))
    for el in root.iter():
        name = _local(el.tag)
        if name == "iTunesMetadata" and el.get("leadingSilence"):
            lyrics.leading_silence = parse_time(el.get("leadingSilence"))
        elif name == "audio" and el.get("lyricOffset"):
            lyrics.offsets[el.get("role") or "default"] = parse_time(el.get("lyricOffset"))
        elif name == "agent":
            lyrics.agents.append(Agent(el.get(f"{XML}id"), el.get("type")))

    body = root.find(f"{TTML}body")
    if body is None:
        raise LyricsError("not TTML: no <body>")
    lyrics.duration = parse_time(body.get("dur"))
    for div in body.iter(f"{TTML}div"):
        part = div.get(f"{ITUNES}songPart")
        if part or div.get("begin"):
            lyrics.parts.append(Part(part, parse_time(div.get("begin")), parse_time(div.get("end"))))
        for p in div.iter(f"{TTML}p"):
            lyrics.lines.append(Line(" ".join("".join(p.itertext()).split()),
                                     parse_time(p.get("begin")), parse_time(p.get("end")),
                                     p.get(f"{TTM}agent") or div.get(f"{TTM}agent"),
                                     _ttml_words(p) if timing == "word" else []))
    return lyrics


# ------------------------------------------------------------------ saved lyrics JSON

def from_saved(saved: dict) -> Lyrics:
    """Apple's lyrics saved as parsed TTML JSON: "source" with the track's title, artist,
    ISRC and the TTML's own timing and offsets, then "agents", "sections" and "lines".
    This is what bejeweled reads from its lyrics folder."""
    source = saved.get("source", {})
    return Lyrics(_lines(saved.get("lines", [])), _parts(saved.get("sections", [])),
                  _agents(saved.get("agents", [])),
                  source["timing"].lower() if source.get("timing") else None, source.get("language"),
                  source.get("duration"), source.get("isrc"), source.get("title"), source.get("artist"),
                  source.get("leading_silence"), dict(source.get("lyric_offsets") or {}))


def read_saved(path, duration: float | None = None) -> Lyrics:
    """A saved lyrics file, refusing one timed to another edit of the song."""
    with open(path, encoding="utf-8") as file:
        lyrics = from_saved(json.load(file))
    if duration:
        try:
            lyrics.check(duration)
        except LyricsError as e:
            raise LyricsError(f"{os.path.basename(str(path))}: {e}") from None
    return lyrics


def _key(text: str | None) -> str:
    return unicodedata.normalize("NFC", text or "").casefold().strip()


def find_saved(folder, artist: str | None, title: str | None) -> str | None:
    """The saved lyrics file in folder for a song, matched on its artist and title. A
    source marker on the title, such as (RF AT), is ignored, since the lyrics are for the song."""
    if not folder or not os.path.isdir(folder) or not title:
        return None
    wanted = (_key(artist), _key(split_title(title)[0]))
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(folder, name)
        try:
            with open(path, encoding="utf-8") as file:
                source = json.load(file).get("source", {})
        except (OSError, ValueError, AttributeError):
            continue
        if (_key(source.get("artist")), _key(source.get("title"))) == wanted:
            return path
    return None


# ------------------------------------------------------------------- bejeweled's tag

BEJEWELED_VERSION = 1


def bejeweled_tag(lyrics: Lyrics) -> str:
    """bejeweled's lyrics tag, version 1: every line with its singer and every word in it,
    and Apple's song parts timed to the singing. It has no syllables, offsets or title, and
    keeps a song to a few tens of kB."""
    return json.dumps({
        "version": BEJEWELED_VERSION,
        # Apple's capitalisation, as bejeweled has always written it
        "timing": lyrics.timing.capitalize() if lyrics.timing else None,
        "language": lyrics.language,
        "duration": _t(lyrics.duration),
        "isrc": lyrics.isrc,
        "agents": [{"id": a.id, "type": a.type} for a in lyrics.agents],
        "parts": [{"part": p.part, "begin": _t(p.begin), "end": _t(p.end)} for p in lyrics.parts],
        "lines": [{
            "begin": _t(line.begin), "end": _t(line.end), "agent": line.agent, "text": line.text,
            "words": [{"text": w.text, "begin": _t(w.begin), "end": _t(w.end), "background": w.background}
                      for w in line.words],
        } for line in lyrics.lines],
    }, ensure_ascii=False, separators=(",", ":"))


def from_bejeweled_tag(text: str) -> Lyrics:
    try:
        tag = json.loads(text)
    except ValueError:
        raise LyricsError("not a bejeweled lyrics tag") from None
    if not isinstance(tag, dict) or tag.get("version") != BEJEWELED_VERSION:
        raise LyricsError(f"bejeweled lyrics tag version {tag.get('version') if isinstance(tag, dict) else None}, "
                          f"this reads {BEJEWELED_VERSION}")
    return Lyrics(_lines(tag.get("lines", [])), _parts(tag.get("parts", [])), _agents(tag.get("agents", [])),
                  tag["timing"].lower() if tag.get("timing") else None, tag.get("language"),
                  tag.get("duration"), tag.get("isrc"))

