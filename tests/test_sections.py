import json

from pcmusic import sections as sec
from pcmusic.grid import Grid
from pcmusic.lyrics import Lyrics, Part


def test_sections_merge_snap_to_bars_and_gain_an_intro():
    grid = Grid(120, 1.0)  # a bar every 2 s from 1 s
    parts = [sec.Section("Verse", 8.9), sec.Section("Verse", 15.2), sec.Section("PreChorus", 21.1),
             sec.Section("Chorus", 24.8), sec.Section("Verse", 33.0), sec.Section("Chorus", 41.0)]
    cues = sec.to_cues(parts, grid, 60)
    assert [(c.label, c.start) for c in cues] == [
        ("Intro", 1.0), ("Verse 1", 9.0), ("Pre-Chorus", 21.0), ("Chorus 1", 25.0),
        ("Verse 2", 33.0), ("Chorus 2", 41.0)]
    assert cues[3].color == sec.COLORS["Chorus"]


def test_phrases_keep_every_block_lettered_within_its_section():
    parts = [sec.Section(p, t) for p, t in [("Verse", 5.6), ("Verse", 12.8), ("Verse", 20.0),
                                            ("Refrain", 30.6), ("Chorus", 45.1), ("Chorus", 51.9),
                                            ("Verse", 73.2), ("Chorus", 105.7)]]
    assert [c.label for c in sec.to_cues(parts)] == [
        "Verse 1", "Refrain", "Chorus 1", "Verse 2", "Chorus 2"]
    labels = [c.label for c in sec.to_cues(parts, phrases=True)]
    assert labels == ["Verse 1a", "Verse 1b", "Verse 1c", "Refrain", "Chorus 1a", "Chorus 1b",
                      "Verse 2", "Chorus 2"]
    assert all(sec.is_section_label(label) for label in labels)


def test_past_the_limit_the_build_ups_go_first():
    cues = [sec.SectionCue(f"{p} {i}", i, "#000000", p) for i, p in enumerate(
        ["Intro", "Verse", "PreChorus", "Chorus", "Verse", "PreChorus", "Chorus", "Bridge",
         "Chorus", "Outro"])]
    kept, dropped = sec.fit_cues(cues, 8)
    assert len(kept) == 8 and dropped == ["PreChorus 5", "PreChorus 2"]
    assert [c.part for c in kept][-1] == "Outro"


def test_every_section_label_is_recognised_again():
    parts = [sec.Section(p, i * 10.0) for i, p in enumerate(
        ["Intro", "Verse", "PreChorus", "Chorus", "Verse", "Interlude", None, "Outro"])]
    labels = [c.label for c in sec.to_cues(parts)]
    assert "Section" in labels and all(sec.is_section_label(label) for label in labels)
    assert not sec.is_section_label("Drop") and not sec.is_section_label("my verse")


def test_lyrics_parts_become_the_sections_tag():
    lyrics = Lyrics(parts=[Part("Verse", 2.4, 6.0), Part("Chorus", 6.6, 9.0), Part(None, None, None)])
    cues = sec.to_cues(sec.sections_of(lyrics), Grid(120, 0.5), 10)
    tag = sec.sections_tag(cues, 10, True)
    assert json.loads(tag) == {"version": 1, "on_grid": True, "sections": [
        {"label": "Intro", "part": "Intro", "start": 0.5, "end": 2.5, "color": "#0044FF"},
        {"label": "Verse", "part": "Verse", "start": 2.5, "end": 6.5, "color": "#32BE44"},
        {"label": "Chorus", "part": "Chorus", "start": 6.5, "end": 10.0, "color": "#C50A08"}]}
    assert sec.from_sections_tag(tag) == cues
