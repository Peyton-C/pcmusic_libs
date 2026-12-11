"""Serato's tags, ported from bejeweled's tests, with pcmusic's Grid."""
import pytest

from pcmusic import serato
from pcmusic.grid import Grid

# Tags written by Serato DJ into an MP4, from Mixxx's test data
# (src/test/serato/data/mp4). The grid is one marker, 115 BPM from 0.2549 s.
SERATO_BEATGRID = ("YXBwbGljYXRpb24vb2N0ZXQtc3RyZWFtAABTZXJhdG8gQmVhdEdyaWQAAQAAAAABPoJ8yULm\n"
                   "AABBf")


def test_a_beat_grid_serato_wrote_reads_back():
    markers, bpm = serato.read_beatgrid(SERATO_BEATGRID)
    assert bpm == 115.0
    assert markers[0][0] == pytest.approx(0.2549, abs=1e-4) and markers[0][1] is None


def test_a_beat_grid_is_written_as_serato_writes_it():
    markers, bpm = serato.read_beatgrid(SERATO_BEATGRID)
    ours = serato.beatgrid(markers, bpm)
    # All but the footer byte, which Serato fills at random, and the character after
    assert serato._unb64(ours.encode()[:-1])[:-1] == serato._unb64(SERATO_BEATGRID.encode()[:-1])[:-1]


def test_tempo_changes_are_markers_with_a_beat_count():
    tag = serato.beatgrid([(0.5, 64), (30.1, 1), (30.6, None)], 100.0)
    markers, bpm = serato.read_beatgrid(tag)
    assert [n for _, n in markers] == [64, 1, None] and bpm == 100.0


def test_markers_must_move_forward():
    with pytest.raises(ValueError):
        serato.beatgrid([(2.0, 4), (1.0, None)], 120)


def test_cues_and_the_lock_round_trip():
    cues = [serato.Cue(0, 1.234, "Verse 1", "#32BE44"), serato.Cue(1, 20, "Chorüs", "#C50A08")]
    back, locked = serato.read_markers2(serato.markers2(cues, True))
    assert back == cues and locked


def test_any_label_length_survives_the_chopped_base64():
    # Serato drops a character from the inner base64 when the last block is short,
    # so every length of entry data has to come back whole
    for n in range(1, 13):
        back, _ = serato.read_markers2(serato.markers2([serato.Cue(0, 1, "x" * n)]))
        assert back[0].label == "x" * n


def test_rewriting_keeps_entries_it_does_not_replace():
    existing = serato.markers2([serato.Cue(0, 1, "Mine")], False)
    entries = serato.entries_of(existing)
    entries.insert(0, (b"COLOR", b"\x00\xff\xff\xff"))
    entries.append((b"LOOP", b"\x00" * 20))
    body = b"\x01\x01" + b"".join(serato._entry(k, p) for k, p in entries) + b"\x00"
    outer = serato._MARKERS2_PREFIX + b"\x01\x01" + serato._b64(body, chop=True)
    existing = serato._b64(outer.ljust(470, b"\x00")).decode()

    locked_only = serato.markers2(None, True, existing=existing)
    assert serato.read_markers2(locked_only) == ([serato.Cue(0, 1, "Mine")], True)
    assert [k for k, _ in serato.entries_of(locked_only)] == [b"COLOR", b"CUE", b"LOOP", b"BPMLOCK"]

    replaced = serato.markers2([serato.Cue(0, 2, "Verse")], None, existing=existing)
    assert serato.read_markers2(replaced)[0] == [serato.Cue(0, 2, "Verse")]
    assert [k for k, _ in serato.entries_of(replaced)][0] == b"COLOR"


def test_only_eight_hotcues_fit():
    with pytest.raises(ValueError):
        serato.markers2([serato.Cue(8, 1)])


def test_a_grid_round_trips():
    steady = serato.read_grid(serato.grid_tag(Grid(124.0, 0.5)))
    assert steady.bpm == pytest.approx(124.0) and steady.beat_zero == pytest.approx(0.5)
    changing = Grid(120, 0.5, 4, [{"time": 30.5, "bpm": 100, "bar": True}])
    back = serato.read_grid(serato.grid_tag(changing))
    assert back.varies
    assert back.time_at(40) == pytest.approx(changing.time_at(40), abs=1e-5)
    assert back.time_at(80) == pytest.approx(changing.time_at(80), abs=1e-5)


def test_a_grid_from_before_the_recording_starts_on_its_first_bar_line_in_it():
    grid = Grid(120.0, -1.5)
    back = serato.read_grid(serato.grid_tag(grid))
    # Beat 4 of the old grid is at 0.5 s, its first bar line at or after zero
    assert back.beat_zero == pytest.approx(0.5) and back.bpm == pytest.approx(120.0)
