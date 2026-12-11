"""Song sections from the parts lyrics label, made into labelled, coloured cues.

Apple labels the sung parts of a song, Verse, Chorus, Bridge and so on, and times them to
the word. That is better than any guess from the audio, but it only covers what is sung,
and only fits the exact edit Apple streams.

Taken from bejeweled's sections.py, cue for cue, with its sections tag.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import NamedTuple

from .lyrics import Lyrics

# Mixxx's default hotcue colours, so section cues look like ones set by hand
COLORS = {
    "Intro": "#0044FF", "Outro": "#0044FF",
    "Verse": "#32BE44",
    "PreChorus": "#F8D200", "PostChorus": "#F8D200",
    "Chorus": "#C50A08", "Refrain": "#C50A08", "Hook": "#C50A08",
    "Bridge": "#AF00CC",
    "Instrumental": "#42D4F4",
}
OTHER_COLOR = "#F2F2FF"

NAMES = {"PreChorus": "Pre-Chorus", "PostChorus": "Post-Chorus"}

# Which go first when a song has more sections than a format holds cues. Intro, chorus,
# bridge and outro are where a mix goes in or out, the build-ups around them are not.
_KEEP_ORDER = ("Intro", "Outro", "Chorus", "Refrain", "Hook", "Bridge", "Instrumental",
               "Verse", "PostChorus", "PreChorus")

_SECTION_LABEL = re.compile(
    r"(?:Intro|Outro|Verse|Pre-Chorus|Post-Chorus|Chorus|Refrain|Hook|Bridge|Instrumental"
    r"|Section|PreChorus|PostChorus)(?: \d+[a-z]?| [a-z])?")


@dataclass
class Section:
    part: str | None
    start: float

    @property
    def color(self) -> str:
        return COLORS.get(self.part, OTHER_COLOR)


class SectionCue(NamedTuple):
    label: str
    start: float
    color: str
    part: str | None


def is_section_label(label: str) -> bool:
    """Whether a cue's label is one given to a section here, so a cue made from sections."""
    return bool(_SECTION_LABEL.fullmatch(label or ""))


def sections_of(lyrics: Lyrics) -> list[Section]:
    """The lyrics' labelled parts as sections, leaving out any without a time."""
    return [Section(part.part, float(part.begin)) for part in lyrics.parts if part.begin is not None]


def to_cues(sections: list[Section], grid=None, duration: float | None = None,
            phrases: bool = False) -> list[SectionCue]:
    """A labelled, coloured cue for each section, in order, ready to number as hotcues.

    Apple splits a section into blocks of a few lines, Gnarly's first verse into four, so
    blocks in a row with one label are one section, and one cue. With `phrases` each block
    keeps its own cue, lettered within its section: Verse 1a, Verse 1b.

    Each start moves to the nearest bar line when there is a grid, since a sung part often
    begins on a pickup before the bar, and a cue is wanted on the one. A song that plays
    for more than a bar before anything is sung gets an Intro.
    """
    # (part, start, run): a run is the blocks in a row that share a label
    blocks: list[list] = []
    for section in sorted(sections, key=lambda s: s.start):
        if blocks and blocks[-1][0] == section.part:
            if not phrases:
                continue
            run = blocks[-1][2]
        else:
            run = len(blocks) and blocks[-1][2] + 1
        blocks.append([section.part, section.start, run])

    if grid is not None and blocks:
        bars = grid.bar_lines(duration if duration else max(b[1] for b in blocks) + 60)
        if len(bars):
            for block in blocks:
                block[1] = float(bars[abs(bars - block[1]).argmin()])
            # Two blocks can land on one bar line, the earlier is the one cut short
            deduped = []
            for block in blocks:
                if deduped and math.isclose(deduped[-1][1], block[1]):
                    deduped[-1] = block
                else:
                    deduped.append(block)
            blocks = deduped
            bar = 60 / grid.bpm * grid.beats_per_bar
            if blocks[0][0] != "Intro" and blocks[0][1] - bars[0] >= bar - 1e-3:
                blocks.insert(0, ["Intro", float(bars[0]), -1])

    runs: dict = {}
    for part, _, run in blocks:
        runs.setdefault(part, [])
        if run not in runs[part]:
            runs[part].append(run)
    sizes: dict = {}
    for _, _, run in blocks:
        sizes[run] = sizes.get(run, 0) + 1
    within: dict = {}
    cues = []
    for part, start, run in blocks:
        # A part Apple names that is not known here is a Section, so every label written is
        # one is_section_label recognises again
        label = NAMES.get(part) or (part if part in COLORS else "Section")
        if part and len(runs[part]) > 1:
            label = f"{label} {runs[part].index(run) + 1}"
        if sizes[run] > 1:
            within[run] = within.get(run, 0) + 1
            label = f"{label}{'' if label[-1].isdigit() else ' '}{chr(ord('a') + within[run] - 1)}"
        cues.append(SectionCue(label, start, COLORS.get(part, OTHER_COLOR), part))
    return cues


def fit_cues(cues: list[SectionCue], limit: int) -> tuple[list[SectionCue], list[str]]:
    """At most `limit` cues, dropping the least useful parts first, latest first. Return the
    cues kept and the labels left out."""
    kept = list(range(len(cues)))
    dropped = []

    def rank(i):
        part = cues[i].part
        return _KEEP_ORDER.index(part) if part in _KEEP_ORDER else len(_KEEP_ORDER)

    while len(kept) > limit:
        worst = max(kept, key=lambda i: (rank(i), i))
        kept.remove(worst)
        dropped.append(cues[worst].label)
    return [cues[i] for i in kept], dropped


# ------------------------------------------------------------------- bejeweled's tag

TAG_VERSION = 1


def _t(seconds) -> float | None:
    return None if seconds is None else round(float(seconds), 3)


def sections_tag(cues: list[SectionCue], duration: float | None, on_grid: bool) -> str:
    """bejeweled's sections tag, version 1: the cues as sections, each running to the next
    one's start and the last to the end of the file, so a reader has the whole song's
    layout without working the ends out itself."""
    ends = [cue.start for cue in cues[1:]] + [duration or None]
    return json.dumps({
        "version": TAG_VERSION,
        "on_grid": on_grid,
        "sections": [{"label": cue.label, "part": cue.part, "start": _t(cue.start),
                      "end": _t(end), "color": cue.color} for cue, end in zip(cues, ends)],
    }, ensure_ascii=False, separators=(",", ":"))


def from_sections_tag(text: str) -> list[SectionCue]:
    tag = json.loads(text)
    if not isinstance(tag, dict) or tag.get("version") != TAG_VERSION:
        raise ValueError(f"sections tag version {tag.get('version') if isinstance(tag, dict) else None}, "
                         f"this reads {TAG_VERSION}")
    return [SectionCue(s["label"], s["start"], s.get("color") or OTHER_COLOR, s.get("part"))
            for s in tag.get("sections", [])]
