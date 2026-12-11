import pytest

from pcmusic import catalog, pairs
from pcmusic.key import parse_key


def song(title, artist, bpm, key, marker="Official"):
    f = catalog.File(f"/music/{title} ({marker}).stem.mp4", f"{title} ({marker})", artist, bpm, parse_key(key) if key else None)
    return catalog.songs([f])[0]


@pytest.mark.parametrize("a, b, expected", [
    (124, 124, (1.0, 0)),
    (124, 122, (1.0, 2)),
    (124, 121.5, None),
    (140, 71, (2.0, 2)),
    (70, 141, (0.5, 0.5)),
    (140, 74, None),
])
def test_tempo_fit(a, b, expected):
    found = pairs.tempo_fit(a, b)
    assert found == (pytest.approx(expected) if expected else None)


def test_tempo_fit_without_half_time():
    assert pairs.tempo_fit(140, 70, half_double=0) is None


@pytest.mark.parametrize("a, b, max_shift, expected", [
    ("Dm", "Dm", 0, ("same", 0)),
    ("Dm", "F", 0, ("relative", 0)),
    ("Dm", "Em", 0, None),
    ("Dm", "Em", 2, ("same", -2)),
    ("C", "Bbm", 1, ("relative", -1)),
])
def test_key_fit(a, b, max_shift, expected):
    assert pairs.key_fit(parse_key(a), parse_key(b), max_shift=max_shift) == expected


def test_relative_can_be_left_out():
    assert pairs.key_fit(parse_key("Dm"), parse_key("F"), relative=False) is None


def test_pairs_rank_and_skip():
    songs = [song("One", "A", 124, "D"), song("Two", "B", 124, "D"), song("Three", "C", 123, "Bm"),
             song("Four", "A feat. D", 124, "D"), song("Five", "E", 62, "D", "RF"), song("Six", "F", 124, "Eb"),
             song("Seven", "G", None, "D"), song("Eight", "H", 124, None)]
    found = pairs.pairs(songs)
    titles = [(p.a.title, p.b.title) for p in found]
    # Same artist is skipped, and each pair is there once
    assert ("One", "Four") not in titles and ("Four", "One") not in titles
    assert len(set(map(frozenset, titles))) == len(titles)
    # Nothing without a tempo or key, nothing a semitone off
    assert not any({"Six", "Seven", "Eight"} & {a, b} for a, b in titles)
    # The same key at the same tempo from official stems comes first
    assert titles[0] in (("One", "Two"), ("Two", "Four"))
    by = {frozenset(t): p for t, p in zip(titles, found)}
    relative = by[frozenset(("One", "Three"))]
    assert (relative.relation, relative.shift, relative.bpm_apart) == ("relative", 0, 1)
    half = by[frozenset(("One", "Five"))]
    assert half.factor == 0.5 or half.factor == 2.0
    assert half.score < relative.score < found[0].score


def test_shift_widens_the_search():
    a, b = song("One", "A", 124, "D"), song("Two", "B", 124, "E")
    assert pairs.pairs([a, b]) == []
    found = pairs.pairs([a, b], max_shift=2)
    assert len(found) == 1 and abs(found[0].shift) == 2
    assert found[0].score == pytest.approx(18 - 12)


def test_two_lists():
    rock, pop = [song("One", "A", 124, "D"), song("Two", "B", 124, "D")], [song("Three", "C", 124, "D")]
    found = pairs.pairs(rock, pop)
    assert {(p.a.title, p.b.title) for p in found} == {("One", "Three"), ("Two", "Three")}
    assert found[0].to_dict()["b_key"] == "D"


def test_spread():
    songs = [song(t, t, 124, "D") for t in ("One", "Two", "Three", "Four")]
    found = pairs.pairs(songs)
    assert len(found) == 6
    spread = pairs.spread(found, per_song=1)
    assert len(spread) == 2
    assert {s for p in spread for s in (p.a.title, p.b.title)} == {"One", "Two", "Three", "Four"}
