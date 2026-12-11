"""Mixxx's library, from bejeweled's writing tests and Rhinestone Heart's reading tests."""
import sqlite3
import struct

import numpy as np
import pytest

from pcmusic import mixxx
from pcmusic import sections as sec
from pcmusic.grid import Grid

# Two grids as Mixxx 2.6 stored them, for pink diamond (RF AT) and Rhinestone Heart (RF)
PINK_DIAMOND = bytes.fromhex("0A09090000000000A06140120308C674")
RHINESTONE_HEART = bytes.fromhex("0A09090000000000C05B40120308E747")


# ------------------------------------------------------------------------- beats

def test_decodes_mixxx_beatgrids():
    assert mixxx.read_grid("BeatGrid-2.0", PINK_DIAMOND, 44100) == (141.0, pytest.approx(14918 / 44100))
    assert mixxx.read_grid("BeatGrid-2.0", RHINESTONE_HEART, 44100) == (111.0, pytest.approx(9191 / 44100))


def test_decodes_the_first_grid_version():
    assert mixxx.read_grid("BeatGrid-1.0", struct.pack("<dd", 128.0, 4410.0), 44100) == (128.0, 0.1)


def test_a_first_beat_before_the_file_starts():
    # protobuf int32 sends a negative as a 64-bit varint
    blob = mixxx._message(1, mixxx._varint(1 << 3 | 1) + struct.pack("<d", 120.0)) + mixxx._message(
        2, mixxx._varint(1 << 3) + mixxx._varint((1 << 64) - 2205))
    assert mixxx.read_grid("BeatGrid-2.0", blob, 44100) == (120.0, -0.05)


def test_no_grid_without_beats_or_for_beatmaps():
    assert mixxx.read_grid(None, None, 44100) is None
    assert mixxx.read_grid("BeatGrid-2.0", PINK_DIAMOND, 0) is None
    assert mixxx.read_grid("BeatMap-1.0", PINK_DIAMOND, 44100) is None


def test_a_steady_grid_is_a_mixxx_beatgrid():
    # The bytes Mixxx wrote itself for a 128 BPM track from frame 6241
    version, blob = mixxx.beats_blob(Grid(128.0, 6241 / 44100), 10, 44100)
    assert version == "BeatGrid-2.0"
    assert blob.hex().upper() == "0A09090000000000006040120308E130"
    assert mixxx.read_grid(version, blob, 44100) == (128.0, pytest.approx(6241 / 44100))


def test_a_grid_with_changes_is_a_mixxx_beatmap():
    grid = Grid(120, 0.5, 4, [{"time": 8.5, "bpm": 100}])
    version, blob = mixxx.beats_blob(grid, 12, 1000)
    assert version == "BeatMap-1.0"
    frames = np.round(mixxx.read_beats(version, blob, 1000, 12) * 1000).astype(int).tolist()
    # From the beat before beat zero, the first in the recording
    assert frames[:3] == [0, 500, 1000]
    assert 8500 in frames and frames[-1] - frames[-2] == 600


def test_a_steady_grid_reads_back_as_beats():
    beats = mixxx.read_beats("BeatGrid-2.0", PINK_DIAMOND, 44100, 10)
    assert beats[0] == pytest.approx(14918 / 44100) and np.allclose(np.diff(beats), 60 / 141)
    assert mixxx.read_beats("BeatGrid-9.0", PINK_DIAMOND, 44100, 10) is None


def test_grids_match_both_ways_round():
    slow = Grid(70.0, 0.5).beat_times(60)
    fast = Grid(140.0, 0.5).beat_times(60)
    assert mixxx.same_beats(slow, slow + 0.001)
    assert not mixxx.same_beats(slow, fast) and not mixxx.same_beats(fast, slow)
    assert not mixxx.same_beats(slow, slow + 0.02)


# ---------------------------------------------------------------------- reading

def _playlist_db(path):
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE Playlists (id INTEGER PRIMARY KEY, name TEXT, hidden INTEGER);
        CREATE TABLE PlaylistTracks (id INTEGER PRIMARY KEY, playlist_id INTEGER,
            track_id INTEGER, position INTEGER, pl_datetime_added);
        CREATE TABLE track_locations (id INTEGER PRIMARY KEY, location TEXT, fs_deleted INTEGER);
        CREATE TABLE library (id INTEGER PRIMARY KEY, title TEXT, artist TEXT, location INTEGER,
            duration FLOAT, bpm FLOAT, beats BLOB, beats_version TEXT, samplerate INTEGER);
        CREATE TABLE cues (id INTEGER PRIMARY KEY, track_id INTEGER, type INTEGER,
            position INTEGER, length INTEGER, hotcue INTEGER, label TEXT, color INTEGER);
        INSERT INTO Playlists VALUES (1, 'RH', 0), (2, '2026-10-26', 2);
        INSERT INTO track_locations VALUES (10, '/m/a.stem.mp4', 0), (11, '/m/b.stem.mp4', 1);
        INSERT INTO library VALUES (100, 'pink diamond', 'Charli xcx', 10, 124.0, 141.0, NULL, NULL, 44100);
        INSERT INTO library VALUES (101, 'Rhinestone Heart', 'Slayyyter', 11, 149.9, 111.0, NULL, NULL, 44100);
        INSERT INTO PlaylistTracks VALUES (1, 1, 101, 2, NULL), (2, 1, 100, 1, NULL);
    """)
    db.execute("UPDATE library SET beats = ?, beats_version = 'BeatGrid-2.0' WHERE id = 100", (PINK_DIAMOND,))
    # The sound starts one beat after the grid's first, with a main cue elsewhere that
    # is not read. Positions are engine samples, two to a frame
    db.execute("INSERT INTO cues (track_id, type, position) VALUES (100, 8, ?), (100, 2, 0)",
               (round((14918 + 44100 * 60 / 141) * 2),))
    db.commit()
    db.close()


def test_reads_a_playlist_in_its_own_order(tmp_path):
    path = tmp_path / "mixxxdb.sqlite"
    _playlist_db(path)
    rows = mixxx.Library(path).playlist("RH")
    assert [t.title for t in rows] == ["pink diamond", "Rhinestone Heart"]
    assert [t.missing for t in rows] == [False, True]
    assert rows[0].grid == (141.0, pytest.approx(14918 / 44100))
    assert rows[0].first_sound == pytest.approx((14918 + 44100 * 60 / 141) / 44100, abs=1e-4)
    assert rows[1].grid is None and rows[1].first_sound is None


def test_unknown_and_history_playlists_are_refused(tmp_path):
    path = tmp_path / "mixxxdb.sqlite"
    _playlist_db(path)
    with pytest.raises(mixxx.MixxxError, match="no playlist"):
        mixxx.Library(path).playlist("Nope")
    with pytest.raises(mixxx.MixxxError, match="no playlist"):
        mixxx.Library(path).playlist("2026-10-26")


def test_an_unreadable_database_says_why(tmp_path):
    with pytest.raises(mixxx.MixxxError, match="Full Disk Access"):
        mixxx.Library(tmp_path / "missing.sqlite").playlist("RH")


def test_find_database(tmp_path):
    (tmp_path / "mixxxdb.sqlite").write_bytes(b"")
    assert mixxx.find_database(str(tmp_path)) == str(tmp_path / "mixxxdb.sqlite")
    with pytest.raises(mixxx.MixxxError, match="no Mixxx library at"):
        mixxx.find_database(str(tmp_path / "nope"))


# ---------------------------------------------------------------------- writing

@pytest.fixture
def library(tmp_path, monkeypatch):
    db = sqlite3.connect(tmp_path / "mixxxdb.sqlite")
    db.executescript("""
        CREATE TABLE track_locations (id INTEGER PRIMARY KEY, location TEXT UNIQUE);
        CREATE TABLE library (id INTEGER PRIMARY KEY, location INTEGER, bpm FLOAT,
            beats BLOB, beats_version TEXT, beats_sub_version TEXT DEFAULT '',
            bpm_lock INTEGER DEFAULT 0, samplerate INTEGER, mixxx_deleted INTEGER);
        CREATE TABLE cues (id INTEGER PRIMARY KEY AUTOINCREMENT, track_id INTEGER NOT NULL,
            type INTEGER DEFAULT 0 NOT NULL, position INTEGER DEFAULT -1 NOT NULL,
            length INTEGER DEFAULT 0 NOT NULL, hotcue INTEGER DEFAULT -1 NOT NULL,
            label TEXT DEFAULT '' NOT NULL, color INTEGER DEFAULT 4294901760 NOT NULL);
    """)
    track = tmp_path / "song.stem.mp4"
    track.write_bytes(b"")
    db.execute("INSERT INTO track_locations VALUES (7, ?)", (str(track),))
    db.execute("INSERT INTO library (id, location, bpm, samplerate) VALUES (3, 7, 120, 44100)")
    db.commit()
    db.close()
    monkeypatch.setattr(mixxx, "is_running", lambda: False)
    return mixxx.Library(str(tmp_path / "mixxxdb.sqlite"), backup_dir=str(tmp_path / "backups")), str(track)


CUES = [sec.SectionCue("Intro", 0.5, "#0044FF", "Intro"), sec.SectionCue("Verse", 10, "#32BE44", "Verse")]


def _cues(lib):
    db = sqlite3.connect(lib.database)
    return db.execute("SELECT hotcue, label FROM cues ORDER BY hotcue").fetchall()


def test_section_cues_go_on_hotcue_9_and_up(library):
    lib, track = library
    done = lib.write(track, Grid(128.0, 0.5), 60, CUES)
    assert done["grid"] and done["cues"] == 2
    db = sqlite3.connect(lib.database)
    assert db.execute("SELECT bpm, bpm_lock, beats_version FROM library").fetchone() == (128.0, 1, "BeatGrid-2.0")
    assert db.execute("SELECT position, hotcue, label, color FROM cues ORDER BY hotcue").fetchall() == [
        (2 * 22050, 8, "Intro", 0x0044FF), (2 * 441000, 9, "Verse", 0x32BE44)]


def test_the_database_is_kept_before_the_first_write(library):
    lib, track = library
    lib.write(track, Grid(128.0, 0.5), 60)
    kept = sqlite3.connect(lib.backup())
    assert kept.execute("SELECT bpm, bpm_lock FROM library").fetchone() == (120.0, 0)


def test_hotcues_1_to_8_are_never_touched(library):
    lib, track = library
    db = sqlite3.connect(lib.database)
    db.execute("INSERT INTO cues (track_id, type, position, hotcue, label) VALUES (3, 1, 100, 0, 'mine')")
    db.commit()
    lib.write(track, None, 60, CUES, replace_cues=True)
    assert _cues(lib) == [(0, "mine"), (8, "Intro"), (9, "Verse")]


def test_section_cues_are_replaced_and_other_cues_on_9_up_kept(library):
    lib, track = library
    lib.write(track, None, 60, CUES)
    lib.write(track, None, 60, CUES[:1])
    assert _cues(lib) == [(8, "Intro")]
    db = sqlite3.connect(lib.database)
    db.execute("INSERT INTO cues (track_id, type, position, hotcue, label) VALUES (3, 1, 100, 20, 'drop')")
    db.commit()
    assert lib.write(track, None, 60, CUES)["kept_cues"] == 1
    assert _cues(lib) == [(8, "Intro"), (20, "drop")]
    lib.write(track, None, 60, CUES, replace_cues=True)
    assert _cues(lib) == [(8, "Intro"), (9, "Verse")]


def test_section_cues_an_earlier_version_put_on_1_to_8_come_off(library):
    lib, track = library
    db = sqlite3.connect(lib.database)
    db.executemany("INSERT INTO cues (track_id, type, position, hotcue, label) VALUES (3, 1, ?, ?, ?)",
                   [(2 * 22050, 0, "Intro"), (2 * 441000 + 50000, 1, "Verse"), (2 * 441000, 2, "Chorus")])
    db.commit()
    assert lib.write(track, None, 60, CUES)["moved"] == 1
    # The Verse is elsewhere and the Chorus is not one of these, so they are someone's
    assert _cues(lib) == [(1, "Verse"), (2, "Chorus"), (8, "Intro"), (9, "Verse")]


def test_a_locked_grid_is_kept_unless_the_caller_wrote_it(library):
    lib, track = library
    old = Grid(120.0, 0.5)
    lib.write(track, old, 60)
    new = Grid(121.0, 0.6)
    # Locked by the first write, and not recognised without the grid it came from
    assert lib.write(track, new, 60)["locked"]
    assert lib.write(track, new, 60, ours=[old.beat_times(60)])["grid"]
    db = sqlite3.connect(lib.database)
    assert db.execute("SELECT bpm FROM library").fetchone() == (121.0,)
    assert lib.write(track, old, 60, replace_grid=True)["grid"]


def test_a_lock_with_no_grid_gets_one(library):
    lib, track = library
    db = sqlite3.connect(lib.database)
    db.execute("UPDATE library SET bpm_lock = 1, bpm = 0")
    db.commit()
    assert lib.write(track, Grid(120.0, 0.5), 60)["grid"]


def test_a_file_not_in_the_library_is_left_to_the_tags(library, tmp_path):
    lib, _ = library
    other = tmp_path / "other.stem.mp4"
    other.write_bytes(b"")
    assert lib.write(str(other), Grid(120, 0), 60, CUES) == {"in_library": False}


def test_nothing_is_written_while_mixxx_is_open(library, monkeypatch):
    lib, track = library
    monkeypatch.setattr(mixxx, "is_running", lambda: True)
    with pytest.raises(mixxx.MixxxError):
        lib.write(track, Grid(120, 0), 60, CUES)


def test_a_library_opened_to_read_is_not_written(tmp_path):
    path = tmp_path / "mixxxdb.sqlite"
    _playlist_db(path)
    with pytest.raises(mixxx.MixxxError, match="backup_dir"):
        mixxx.Library(path).backup()


def test_a_library_without_the_columns_is_left_alone(tmp_path):
    path = tmp_path / "mixxxdb.sqlite"
    _playlist_db(path)
    with pytest.raises(mixxx.MixxxError, match="left alone"):
        mixxx.Library(path, backup_dir=str(tmp_path / "b"))
