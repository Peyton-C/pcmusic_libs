import pytest

from pcmusic import midi
from pcmusic.grid import Grid
from pcmusic.key import parse_key
from pcmusic.midi import Note, Part


@pytest.mark.parametrize("name, number", [("C4", 60), ("A4", 69), ("F#5", 78), ("Eb3", 51), ("C-1", 0), ("B#3", 60)])
def test_note_names(name, number):
    assert midi.note_number(name) == number


def test_note_name_back():
    assert [midi.note_name(n) for n in (60, 78, 51)] == ["C4", "F#5", "D#3"]


def test_round_trip(tmp_path):
    lead = Part("Lead", [Note(0, 0.96, 78, 108), Note(1, 2.46, 75, 102), Note(3.5, 0.48, 78, 110)], program=81,
                channel=2, controls=[(0, 11, 120), (2, 11, 64)], bends=[(0, 0), (1.5, -4096), (2, 8191)])
    bass = Part("Bass", [Note(b, 0.85, 40, 110) for b in range(4)], program=38, channel=3)
    path = tmp_path / "song.mid"
    midi.write(path, [lead, bass], 133.0, title="Test")
    back = midi.read(path)
    assert [p.name for p in back.parts] == ["Lead", "Bass"]
    assert back.parts[0].program == 81 and back.parts[0].channel == 2
    assert [(n.start, n.pitch, n.velocity) for n in back.parts[0].notes] == [(0, 78, 108), (1, 75, 102), (3.5, 78, 110)]
    assert [n.length for n in back.parts[0].notes] == pytest.approx([0.96, 2.46, 0.48], abs=1 / 480)
    assert back.parts[0].controls == [(0, 11, 120), (2, 11, 64)]
    assert back.parts[0].bends == [(0, 0), (1.5, -4096), (2, 8191)]
    assert back.tempos == [(0.0, pytest.approx(133.0, abs=0.01))]


def test_a_repeated_note_ends_before_the_next_starts(tmp_path):
    path = tmp_path / "repeat.mid"
    midi.write(path, [Part("p", [Note(0, 1, 60), Note(1, 1, 60)])], 120)
    assert [(n.start, n.length) for n in midi.read(path).parts[0].notes] == [(0, 1), (1, 1)]


def test_tempo_changes_follow_the_grid(tmp_path):
    grid = Grid(120, 0.5, 4, [{"time": 8.5, "bpm": 100, "bar": True}])
    path = tmp_path / "changes.mid"
    midi.write(path, [Part("p", [Note(0, 1, 60), Note(20, 1, 62)])], grid)
    back = midi.read(path)
    assert [round(b) for b, _ in back.tempos] == [0, 15, 16]
    assert back.tempos[0][1] == pytest.approx(120) and back.tempos[-1][1] == pytest.approx(100)
    # The file's beats play at the recording's times, less beat 0's
    for beat in (4, 16, 20):
        assert back.seconds(beat) == pytest.approx(grid.time_at(beat) - grid.time_at(0), abs=1e-3)


def test_a_file_starts_at_a_chosen_beat(tmp_path):
    path = tmp_path / "from.mid"
    midi.write(path, [Part("p", [Note(30, 1, 60), Note(31, 2, 62), Note(34, 2, 64)])], 120, start=32)
    back = midi.read(path).parts[0].notes
    # The note before is left out and the one across the start is cut
    assert [(n.start, n.length, n.pitch) for n in back] == [(0, 1, 62), (2, 2, 64)]


def test_end_places_the_end_of_the_tracks(tmp_path):
    path = tmp_path / "end.mid"
    midi.write(path, [Part("p", [Note(0, 1, 60)])], 120, end=8)
    data = path.read_bytes()
    assert data.count(b"\xFF\x2F\x00") == 2


def test_bad_notes_are_refused(tmp_path):
    with pytest.raises(ValueError):
        midi.write(tmp_path / "x.mid", [Part("p", [Note(0, 1, 128)])], 120)
    with pytest.raises(ValueError):
        midi.write(tmp_path / "x.mid", [Part("p", [Note(0, 1, 60)], channel=16)], 120)


def test_transpose_snap_and_quantize():
    notes = [Note(0.02, 0.9, 61), Note(1.1, 0.4, 66)]
    assert [n.pitch for n in midi.transpose(notes, -2)] == [59, 64]
    # In F minor, C# (Db) is in the scale and F# is not, so it moves down to F
    assert [n.pitch for n in midi.snap_to_key(notes, parse_key("Fm"))] == [61, 65]
    q = midi.quantize(notes)
    assert [(n.start, n.length) for n in q] == [(0.0, 1.0), (1.0, 0.5)]
    assert midi.quantize([Note(0.1, 0.05, 60)])[0].length == 0.25
