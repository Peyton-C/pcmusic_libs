"""Source markers: where a stem file's stems came from, as the end of its title says.

bejeweled writes the markers, `(FN)`, `(RF)`, `(FN +RF)` and so on, and pink diamond
ranks files by them. The grammar and the ranking are in docs/markers.md. A marker is
parsed by its grammar rather than looked up in a list, because the set is open: Run
Away with Me carries `(RF IN SX)` for a saxophone model no other file has used.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

# Keep existing ranks stable. Both Stem Fission sizes share roformer's tier
# until we have a production comparison across inputs.
_RANK = {"RF": 0, "HY": 1, "DE": 2, "SFS": 0, "SFL": 0}
SEPARATORS = tuple(_RANK)
# Sources of real stems: official stems, Fortnite Festival, Rock Band
REAL = ("Official", "FN", "RB")
# Sources that are a game's own cut of the song, which can differ in length from the release
GAMES = ("FN", "RB")
_LETTERS = re.compile(r"[A-Z]{2}")


@dataclass(frozen=True)
class Source:
    """Where a file's stems came from. Lower rank is cleaner."""

    label: str
    rank: int
    game_cut: bool = False


# A file with no stems
AUDIO = Source("Audio", 120)
# A stem file that does not say where its stems came from. Last among stem files: the
# unmarked ones in the library were stemgen's, the worst separation of the lot.
UNMARKED = Source("Unmarked", 110)


def parse_marker(marker: str) -> Source | None:
    """The source a marker names, given without its brackets, or None if it is not one."""
    tokens = marker.split()
    if not tokens:
        return None
    first = tokens[0]
    if first.startswith("+") or first in REAL:
        # Real stems, alone or with separated parts grafted in: (FN), (FN +RF), and (+RF)
        # on official stems. A graft is only ever built on real stems, so it stays with
        # them, ahead of every separation.
        grafts = tokens if first.startswith("+") else tokens[1:]
        if not all(t.startswith("+") and t[1:] in SEPARATORS for t in grafts):
            return None
        # Grafted twice, the weaker separator decides: its part is the weak link
        grafted = max((_RANK[t[1:]] for t in grafts), default=None)
        if first == "FN":
            rank = 30 if grafted is None else 20 + grafted
        elif first == "RB":
            # Rock Band's files are real multitracks for most stems and a separation worse
            # than stemgen's for the rest, and nothing in the file says which, so they sit
            # below the best of the assembled separations.
            rank = 65 if grafted is None else 60 + grafted
        else:
            rank = 0 if grafted is None else 10 + grafted
        return Source(marker, rank, first in GAMES)
    if first not in SEPARATORS:
        return None
    # A separation: (RF), then SR or AT for a surround or Atmos input, then AC and IN
    # for an acapella or instrumental that helped, then any other two capitals.
    separator, rest = _RANK[first], tokens[1:]
    if not all(_LETTERS.fullmatch(t) for t in rest):
        return None
    helped = sum(t in ("AC", "IN") for t in rest)
    extra = any(t not in ("AC", "IN", "SR", "AT") for t in rest)
    if helped == 2:
        rank = 40 + 2 * separator - extra
    elif helped == 1:
        # One helper and a model of its own for a single stem is above Rock Band; one
        # helper alone is below it.
        rank = (50 if extra else 70) + 2 * separator
    else:
        rank = (80 if "AT" in rest else 90 if "SR" in rest else 100) + 2 * separator - extra
    return Source(marker, rank)


def split_title(title: str) -> tuple[str, Source | None]:
    """The title without the marker at its end, and the source the marker names. Only a
    bracket that parses as a marker comes off: "(feat. SZA)" and "(Taylor's Version)"
    are part of the title, and tell two recordings apart."""
    trimmed = title.strip()
    open_at = trimmed.rfind("(")
    if trimmed.endswith(")") and open_at >= 0:
        source = parse_marker(trimmed[open_at + 1:-1])
        if source is not None:
            return trimmed[:open_at].strip(), source
    return title, None


def source_of(title: str, path: str) -> Source:
    """The source of the file at `path`, tagged with `title`: the marker in the title,
    or else in the file's name."""
    name = os.path.basename(path)
    if not name.lower().endswith(".stem.mp4"):
        return AUDIO
    return split_title(title)[1] or split_title(name[:-len(".stem.mp4")])[1] or UNMARKED


def mark_title(title: str, marker: str | None, carry_from: str | None = None) -> str:
    """Add a marker to a title, joining the marker the stems already had.

    Festival's Work Work (FN) grafted by roformer becomes Work Work (FN +RF), not a
    title with two pairs of brackets. `carry_from` is the stems' own title when `title`
    was given apart from it, so their marker still follows the new name. A marker
    without brackets is the user's own suffix, and is appended as it is.
    """
    base, carried = split_title(carry_from if carry_from is not None else title)
    if carry_from is None and carried:
        title = base
    inner = carried.label.split() if carried else []
    if marker:
        wrapped = re.fullmatch(r"\((.*)\)", marker)
        if not wrapped:
            kept = f" ({' '.join(inner)})" if inner else ""
            return f"{title}{kept} {marker}"
        # A new separation replaces the old source. Joining two separator
        # codes would make the second look like a helper or break the grammar.
        parts = wrapped[1].split()
        if parts and parts[0] in SEPARATORS and parse_marker(wrapped[1]):
            inner = []
        # Letters the stems already carry are not repeated: HOT TO GO's demo (FN +RF)
        # extended again by roformer is still FN stems with roformer added
        inner += [part for part in parts if part not in inner]
    return f"{title} ({' '.join(inner)})" if inner else title
