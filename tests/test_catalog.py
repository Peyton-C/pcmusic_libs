import json

import pytest

from pcmusic import catalog
from pcmusic.ffmpeg import run
from pcmusic.key import Key
from conftest import needs_ffmpeg


def copy(title, artist="Artist", duration=200.0, path=None, **kwargs):
    return catalog.File(path or f"/music/{title}.stem.mp4", title, artist, duration=duration, **kwargs)


@pytest.mark.parametrize("a, b", [
    (("Just Dance (FN)", "Lady Gaga ft. Colby O'Donis"), ("Just Dance (RB)", "Lady Gaga")),
    (("Tik Tok", "Ke$ha"), ("TiK ToK (RF)", "Kesha")),
    (("Déjà Vu", "Beyoncé feat. JAY-Z"), ("Deja Vu (Official)", "Beyonce")),
    (("Song", "A & B"), ("Song", "A, C")),
])
def test_same_song(a, b):
    assert catalog.song_key(*a) == catalog.song_key(*b)


@pytest.mark.parametrize("title, name, label, note", [
    ("Sexxx Dreams (Official) BAD!!!", "Sexxx Dreams", "Official", "BAD!!!"),
    ("Work Work (FN +RF)", "Work Work", "FN +RF", None),
    ("Song (feat. SZA) extended", "Song (feat. SZA) extended", None, None),
    ("Song (Taylor's Version)", "Song (Taylor's Version)", None, None),
])
def test_split_note(title, name, label, note):
    found, source, written = catalog.split_note(title)
    assert (found, source.label if source else None, written) == (name, label, note)


def test_a_note_keeps_the_copy_with_its_song():
    found = catalog.songs([copy("Song (Official) BAD!!!", path="/a.stem.mp4"), copy("Song (RF)", path="/b.stem.mp4")])
    assert len(found) == 1
    assert found[0].best.note == "BAD!!!" and found[0].best.source.label == "Official"
    assert found[0].to_dict()["copies"][0]["note"] == "BAD!!!"


@pytest.mark.parametrize("a, b", [
    (("Cheap Thrills (feat. Sean Paul) (FN)", "Sia"), ("Cheap Thrills (Official)", "Sia")),
    (("All Too Well (10 Minute Version) (Taylor's Version)", "Taylor Swift"), ("All Too Well (Taylor's Version)", "Taylor Swift")),
    (("Monster", "Lady Gaga"), ("Monster", "Slayyyter")),
])
def test_different_songs(a, b):
    assert catalog.song_key(*a) != catalog.song_key(*b)


def test_copies_rank_by_marker():
    files = [copy("Song (RF)", path="/a.stem.mp4"), copy("Song (Official)", path="/b.stem.mp4"), copy("Song (FN)", path="/c.stem.mp4"),
             copy("Other (RF)")]
    found = catalog.songs(files)
    assert [s.title for s in found] == ["Song", "Other"]
    assert [c.path for c in found[0].copies] == ["/b.stem.mp4", "/c.stem.mp4", "/a.stem.mp4"]
    assert found[0].best.source.label == "Official"


def test_a_short_game_cut_is_not_the_album_cut():
    song = catalog.songs([copy("Therefore I Am (RB)", duration=80, bpm=94), copy("Therefore I Am (RF)", duration=171)])[0]
    assert song.best.source.label == "RB"
    assert song.album_cut.source.label == "RF"
    assert not song.is_album_cut(song.best)


def test_a_game_cut_of_the_same_length_is_the_album_cut():
    song = catalog.songs([copy("Song (FN)", duration=203), copy("Song (RF)", duration=200)])[0]
    assert song.album_cut is song.best


def test_with_only_game_cuts_each_counts():
    song = catalog.songs([copy("Song (FN)", duration=171), copy("Song (RB)", duration=80)])[0]
    assert song.album_length is None and song.album_cut is song.best


def test_song_tags_fall_back_to_the_next_copy():
    song = catalog.songs([copy("Song (Official)"), copy("Song (RF)", bpm=120.0, key=Key(2, True))])[0]
    assert song.bpm == 120.0 and song.tonality == Key(2, True)
    assert song.to_dict()["tonality"] == "Dm"


def make(folder, name, **tags):
    path = folder / name
    meta = [arg for k, v in tags.items() for arg in ("-metadata", f"{k}={v}")]
    run(["-y", "-f", "lavfi", "-i", "sine=d=1", "-c:a", "aac", *meta, "-movflags", "use_metadata_tags", str(path)])
    return path


@needs_ffmpeg
def test_scan_and_cache(tmp_path, monkeypatch):
    (tmp_path / "Official").mkdir()
    (tmp_path / "Fortnite").mkdir()
    make(tmp_path / "Official", "a.stem.mp4", title="Song (Official)", artist="Artist", BPM="124.5", initialkey="Dm",
         date="2020-01-01", genre="Pop")
    make(tmp_path / "Fortnite", "b.stem.mp4", title="Song (FN)", artist="Artist feat. Guest", BPM="124", initialkey="7A")
    make(tmp_path / "Fortnite", "Untagged (FN).stem.mp4")
    make(tmp_path, "not a stem file.m4a", title="Skip")
    cache = tmp_path / "catalog.json"

    files = catalog.scan(tmp_path, cache=cache)
    assert [f.title for f in files] == ["Untagged (FN)", "Song (FN)", "Song (Official)"]
    official = files[2]
    assert (official.artist, official.bpm, official.key, official.year, official.genre) == ("Artist", 124.5, Key(2, True), "2020", "Pop")
    assert files[1].key == Key(2, True)
    assert official.duration == pytest.approx(1.0, abs=0.1)
    found = catalog.songs(files)
    assert len(found) == 2 and found[1].best is official

    doc = json.loads(cache.read_text())
    assert (doc["schema"], doc["version"], len(doc["files"])) == ("pcmusic.catalog", 1, 3)

    def fail(*args, **kwargs):
        raise AssertionError("probed again")
    monkeypatch.setattr(catalog.ff, "probe", fail)
    again = catalog.scan(tmp_path, cache=cache)
    assert [f.to_dict() for f in again] == [f.to_dict() for f in files]


def test_read_refuses_other_versions(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"schema": "pcmusic.catalog", "version": 2, "files": []}))
    with pytest.raises(ValueError, match="version 2"):
        catalog.read(path)
    path.write_text("{}")
    with pytest.raises(ValueError):
        catalog.read(path)
