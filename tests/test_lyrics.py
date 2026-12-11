"""Lyrics: the model, Apple's TTML, saved lyrics and bejeweled's tag.

Never put real lyrics or real TTML here: they are licensed text. These lines are made up."""
import json

import pytest

from pcmusic import lyrics as ly
from pcmusic.lyrics import Agent, Line, Lyrics, Part, Syllable, Word

WORD_TTML = """<tt xmlns="http://www.w3.org/ns/ttml" xmlns:ttm="http://www.w3.org/ns/ttml#metadata"
    xmlns:itunes="http://music.apple.com/lyric-ttml-internal" itunes:timing="Word" xml:lang="en">
 <head><metadata>
  <ttm:agent type="person" xml:id="v1"/><ttm:agent type="person" xml:id="v2"/>
  <ttm:agent type="group" xml:id="v1000"/>
  <iTunesMetadata xmlns="http://music.apple.com/lyric-ttml-internal" leadingSilence="0.250">
   <translations/><songwriters><songwriter>Nobody</songwriter></songwriters>
   <audio lyricOffset="-0.195" role="spatial"/>
  </iTunesMetadata>
 </metadata></head>
 <body dur="1:02:03.500">
  <div begin="0.250" end="1:05.000" itunes:songPart="Chorus">
   <p begin="0.250" end="7.500" itunes:key="L1" ttm:agent="v1"><span begin="0.250" end="0.700">Lamp,</span> <span begin="2.000" end="2.400">it's</span> <span begin="2.400" end="2.600">sun-</span><span begin="2.600" end="3.100">lit</span> <span ttm:role="x-bg"><span begin="5.000" end="5.500">(Lamp,</span> <span begin="5.500" end="6.000">lamp)</span></span></p>
  </div>
  <div begin="1:05.000" end="1:10.000" itunes:songPart="Verse" ttm:agent="v1000">
   <p begin="1:05.000" end="1:10.000" itunes:key="L2"><span begin="1:05.000" end="1:05.400">Wa</span><span begin="1:05.400" end="1:06.000">ter</span> <span begin="1:06.000" end="1:07.000">glass</span><span ttm:role="x-bg"><span begin="1:06.500" end="1:07.000">(ooh)</span></span></p>
  </div>
 </body>
</tt>"""

LINE_TTML = """<tt xmlns="http://www.w3.org/ns/ttml" xmlns:itunes="http://music.apple.com/lyric-ttml-internal"
    itunes:timing="Line" xml:lang="en"><body dur="10.000"><div begin="1.000" end="9.000">
 <p begin="1.000" end="4.000" itunes:key="L1">Lamp  on
   the desk</p><p begin="4.000" end="9.000" itunes:key="L2">Chair</p></div></body></tt>"""

NONE_TTML = """<tt xmlns="http://www.w3.org/ns/ttml" xmlns:itunes="http://music.apple.com/lyric-ttml-internal"
    itunes:timing="None" xml:lang="it"><body><div><p>Lamp</p><p>Chair</p></div></body></tt>"""


def test_times():
    assert ly.parse_time("5.193") == 5.193
    assert ly.parse_time("1:06.631") == 66.631
    assert ly.parse_time("1:02:03.500") == 3723.5
    assert ly.parse_time(None) is None
    with pytest.raises(ly.LyricsError):
        ly.parse_time("soon")


def test_word_timing():
    parsed = ly.from_ttml(WORD_TTML)
    assert (parsed.timing, parsed.language, parsed.leading_silence, parsed.duration, parsed.offsets) == \
        ("word", "en", 0.25, 3723.5, {"spatial": -0.195})
    assert parsed.agents == [Agent("v1", "person"), Agent("v2", "person"), Agent("v1000", "group")]
    assert parsed.parts == [Part("Chorus", 0.25, 65.0), Part("Verse", 65.0, 70.0)]

    first, second = parsed.lines
    assert (first.agent, first.begin, first.end) == ("v1", 0.25, 7.5)
    assert first.text == "Lamp, it's sun-lit (Lamp, lamp)"
    assert [(w.text, w.background) for w in first.words] == [
        ("Lamp,", False), ("it's", False), ("sun-lit", False), ("(Lamp,", True), ("lamp)", True)]
    assert first.words[0] == Word("Lamp,", 0.25, 0.7)
    sunlit = first.words[2]
    assert (sunlit.begin, sunlit.end) == (2.4, 3.1)
    assert sunlit.syllables == [Syllable("sun-", 2.4, 2.6), Syllable("lit", 2.6, 3.1)]
    assert first.words[1].syllables == []

    # The agent comes from the div; an adlib against the last word stays its own word
    assert second.agent == "v1000"
    assert [(w.text, w.background) for w in second.words] == [("Water", False), ("glass", False), ("(ooh)", True)]
    assert second.words[2].begin == 66.5


def test_line_and_no_timing():
    line = ly.from_ttml(LINE_TTML)
    assert line.timing == "line"
    assert [(l.begin, l.end, l.text) for l in line.lines] == [(1.0, 4.0, "Lamp on the desk"), (4.0, 9.0, "Chair")]
    assert all(l.words == [] for l in line.lines)

    plain = ly.from_ttml(NONE_TTML)
    assert plain.timing == "none" and plain.parts == []
    assert [(l.begin, l.text) for l in plain.lines] == [(None, "Lamp"), (None, "Chair")]


def test_not_ttml():
    for text in ("<html/>", "not xml", "<tt xmlns='http://www.w3.org/ns/ttml'/>"):
        with pytest.raises(ly.LyricsError):
            ly.from_ttml(text)


def test_the_json_keeps_everything(tmp_path):
    parsed = ly.from_ttml(WORD_TTML)
    parsed.title, parsed.artist, parsed.isrc = "Lamp", "Nobody", "XX0000000001"
    path = tmp_path / "lamp.lyrics.json"
    ly.write(path, parsed)
    assert ly.read(path) == parsed
    doc = json.loads(path.read_text())
    assert doc["schema"] == "pcmusic.lyrics" and doc["version"] == 1
    assert "syllables" in doc["lines"][0]["words"][2] and "syllables" not in doc["lines"][0]["words"][1]
    with pytest.raises(ly.LyricsError):
        ly.from_dict({**doc, "version": 2})
    with pytest.raises(ly.LyricsError):
        ly.from_dict({"version": 1})


def saved(tmp_path, name, artist, title, duration, ttml=WORD_TTML):
    """Lyrics saved as parsed TTML, the way bejeweled finds them in its lyrics folder."""
    parsed = ly.to_dict(ly.from_ttml(ttml))
    doc = {"source": {"title": title, "artist": artist, "isrc": None, "timing": "Word", "language": "en",
                      "leading_silence": 0.25, "duration": duration, "lyric_offsets": {"spatial": -0.195}},
           "agents": parsed["agents"], "sections": parsed["parts"],
           "lines": [{"key": f"L{i}", **line} for i, line in enumerate(parsed["lines"], 1)]}
    for line in doc["lines"]:
        for word in line["words"]:
            word["norm"] = word["text"].lower()
    path = tmp_path / name
    path.write_text(json.dumps(doc))
    return str(path)


def test_saved_lyrics_read_into_the_model(tmp_path):
    path = saved(tmp_path, "a.json", "Nobody", "Lamp", 3723.5)
    lyrics = ly.read_saved(path)
    expected = ly.from_ttml(WORD_TTML)
    expected.title, expected.artist = "Lamp", "Nobody"
    assert lyrics == expected


def test_saved_lyrics_are_found_by_artist_and_title_without_the_marker(tmp_path):
    path = saved(tmp_path, "Nobody - Lamp.json", "Nobody", "Lamp", 198)
    (tmp_path / "broken.json").write_text("[")
    assert ly.find_saved(tmp_path, "nobody", "Lamp (RF AT)") == path
    assert ly.find_saved(tmp_path, "Nobody", "Lamp (FN +RF)") == path
    assert ly.find_saved(tmp_path, "Someone Else", "Lamp") is None
    assert ly.find_saved(tmp_path / "missing", "Nobody", "Lamp") is None


def test_lyrics_for_another_edit_are_refused(tmp_path):
    path = saved(tmp_path, "a.json", "A", "B", 194.1)
    with pytest.raises(ly.LyricsError):
        ly.read_saved(path, 210.3)
    assert ly.read_saved(path, 194.15).fits(194.15)
    assert Lyrics().fits(30)


def test_the_bejeweled_tag_is_written_as_bejeweled_writes_it():
    lyrics = Lyrics(
        [Line("Lamp, chair", 2.4, 3.1, "v1", [Word("Lamp,", 2.4, 2.8), Word("chair", 2.8, 3.1, True)]),
         Line("Desk", 3.2, 4.0, "v1")],
        [Part("Verse", 2.4, 6.0), Part("Chorus", 6.6, 9.0)], [Agent("v1", "person")],
        "word", "en", 10.0, None, "Lamp", "Nobody", 0.25, {"spatial": -0.195})
    tag = ly.bejeweled_tag(lyrics)
    assert tag == (
        '{"version":1,"timing":"Word","language":"en","duration":10.0,"isrc":null,'
        '"agents":[{"id":"v1","type":"person"}],'
        '"parts":[{"part":"Verse","begin":2.4,"end":6.0},{"part":"Chorus","begin":6.6,"end":9.0}],'
        '"lines":[{"begin":2.4,"end":3.1,"agent":"v1","text":"Lamp, chair","words":['
        '{"text":"Lamp,","begin":2.4,"end":2.8,"background":false},'
        '{"text":"chair","begin":2.8,"end":3.1,"background":true}]},'
        '{"begin":3.2,"end":4.0,"agent":"v1","text":"Desk","words":[]}]}')
    back = ly.from_bejeweled_tag(tag)
    # The tag holds less: no title, artist, leading silence or offsets
    assert back == Lyrics(lyrics.lines, lyrics.parts, lyrics.agents, "word", "en", 10.0)
    with pytest.raises(ly.LyricsError):
        ly.from_bejeweled_tag('{"version":2}')


def test_shifting_moves_every_time():
    lyrics = ly.from_ttml(WORD_TTML)
    atmos = lyrics.shifted(lyrics.offsets["spatial"])
    assert atmos.lines[0].begin == 0.055 and atmos.parts[1].begin == 64.805
    assert atmos.lines[0].words[2].syllables[1].end == 2.905
    assert lyrics.lines[0].begin == 0.25


def test_lines_between():
    lyrics = ly.from_ttml(LINE_TTML)
    assert lyrics.text_between(0, 2) == "Lamp on the desk"
    assert lyrics.text_between(3.5, 5) == "Lamp on the desk\nChair"
    assert lyrics.text_between(9, 12) == ""
    assert ly.from_ttml(NONE_TTML).lines_between(0, 100) == []
