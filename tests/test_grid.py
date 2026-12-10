import json

import numpy as np
import pytest

from pcmusic.grid import Grid


def test_bars_count_from_1_with_the_pickup_as_bar_0():
    grid = Grid(120, 1.0)
    assert grid.bar_time(1) == 1.0 and grid.bar_at(1.0) == 1
    assert grid.bar_at(0.5) == 0 and grid.bar_time(0) == -1.0
    assert grid.bar_at(2.99) == 1 and grid.bar_at(3.0) == 2
    assert grid.bars_until(1.0) == 0 and grid.bars_until(1.01) == 1
    assert grid.bar_time(1.5) == 2.0


def test_tempo_changes_count_beats_on_at_the_new_tempo():
    grid = Grid(120, 1.0, 4, [{"time": 11.0, "bpm": 90}])
    # Twenty beats at 120 end at 11.0, so beat 20 opens the 90 BPM passage.
    assert grid.beat_at(10.5) == 19
    assert grid.time_at(20) == 11.0
    assert grid.time_at(23) == pytest.approx(13.0)
    assert grid.bar_time(6) == 11.0 and grid.bar_at(13.1) == 6
    assert grid.beat_at(grid.time_at(np.array([-1.5, 5.25, 19.5, 40]))) == pytest.approx([-1.5, 5.25, 19.5, 40])
    assert grid.offset(10.5, 2) == pytest.approx(11 + 2 / 3)
    assert grid.beats_between(10.5, 11 + 2 / 3) == pytest.approx(2)

    # A change between old beats takes the nearest one's number, and the beat before it
    # stretches to meet it rather than gaining a beat that never sounds.
    slower = Grid(135, 0, 4, [{"time": 20 * 60 / 135 + 0.5, "bpm": 120}])
    assert slower.time_at(20) == pytest.approx(20 * 60 / 135)
    assert slower.time_at(21) == pytest.approx(20 * 60 / 135 + 0.5)
    assert slower.time_at(22) == pytest.approx(20 * 60 / 135 + 1)

    # A change that starts a bar takes the nearest bar line, here three beats into bar 3.
    barred = Grid(120, 0, 4, [{"time": 5.5, "bpm": 100, "bar": True}])
    assert barred.beat_at(5.5) == 12 and barred.bar_at(5.5) == 4
    assert barred.time_at(10) == 5.0 and barred.time_at(13) == pytest.approx(6.1)

    plain = Grid(123.4, 0.37)
    assert plain.time_at(57) == 0.37 + 57 * 60 / 123.4


@pytest.mark.parametrize("changes", [
    [{"time": 0.9, "bpm": 100}], [{"time": 5, "bpm": 300}], [{"time": 5}],
    [{"time": 5, "bpm": 100, "bar": 1}], [{"time": 5, "bpm": 100}, {"time": 5.3, "bpm": 100}],
    [{"time": "5", "bpm": 100}], [{"time": 5, "bpm": True}], ["5"],
])
def test_bad_tempo_changes_are_refused(changes):
    with pytest.raises(ValueError):
        Grid(120, 1.0, 4, changes)


@pytest.mark.parametrize("bpm, beat_zero, beats_per_bar", [
    (0, 0, 4), (-120, 0, 4), (float("nan"), 0, 4), (True, 0, 4), (120, float("inf"), 4),
    (120, 0, 0), (120, 0, 3.5), (120, 0, True),
])
def test_bad_grids_are_refused(bpm, beat_zero, beats_per_bar):
    with pytest.raises(ValueError):
        Grid(bpm, beat_zero, beats_per_bar)


def test_numpy_numbers_are_accepted():
    grid = Grid(np.float64(120), np.float32(0.5), 4, [{"time": np.float64(10.5), "bpm": np.int64(90)}])
    assert grid.time_at(20) == 10.5


def test_grid_markers_must_move_forward_in_whole_beats():
    grid = Grid(120, 0, 4, markers=[[0.5, 0], [2.5, 4], [4.4, 8]])
    assert grid.varies
    assert grid.time_at(6) == pytest.approx(3.45) and grid.time_at(10) == pytest.approx(5.35)
    assert grid.beat_at(0) == pytest.approx(-1)
    for markers in ([[0.5, 0]], [[0.5, 0], [0.4, 4]], [[0.5, 0], [1, 0.5]], [[0.5, 0], [1, 2, 3]]):
        with pytest.raises(ValueError):
            Grid(120, 0, 4, markers=markers)


def test_beat_markers_count_the_beats_in_each_piece_and_read_back():
    grid = Grid(120, 1.0, 4, [{"time": 11.0, "bpm": 90}])
    markers = grid.beat_markers()
    assert markers == [(1.0, 19), (10.5, 1), (11.0, None)]
    back = Grid.from_beat_markers(markers, 90)
    assert back.bpm == 120 and back.beat_zero == 1.0 and back.varies
    beats = np.arange(-4, 60, 0.25)
    assert back.time_at(beats) == pytest.approx(grid.time_at(beats))

    steady = Grid.from_beat_markers([(0.2549, None)], 115)
    assert steady.bpm == 115 and steady.beat_markers() == [(0.2549, None)] and not steady.varies
    for bad in ([], [(0.5, 4)], [(0.5, None), (1.0, None)], [(2.0, 4), (1.0, None)]):
        with pytest.raises(ValueError):
            Grid.from_beat_markers(bad, 120)


def test_beat_times_and_bar_lines_start_at_zero():
    grid = Grid(120, 1.25)
    # Beat 0 is at 1.25, so the pickup's last two beats fall inside the recording.
    assert grid.beat_times(4.0) == pytest.approx([0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75])
    assert grid.bar_lines(4.0) == pytest.approx([1.25, 3.25])


def test_a_grid_reads_back_from_its_dict():
    for grid in (Grid(123.4, 0.37),
                 Grid(120, 1.0, 3, [{"time": 11.0, "bpm": 90, "bar": True}]),
                 Grid(120, 0, 4, markers=[[0.5, 0], [2.5, 4], [4.4, 8]]),
                 Grid.from_beat_markers([(0.5, 8), (4.5, 8), (8.3, None)], 126)):
        fields = json.loads(json.dumps(grid.to_dict()))
        again = Grid.from_dict(fields)
        assert (again.bpm, again.beat_zero, again.beats_per_bar, again.changes) == \
            (grid.bpm, grid.beat_zero, grid.beats_per_bar, grid.changes)
        assert again.varies == grid.varies
        beats = np.linspace(-6, 40, 93)
        assert again.time_at(beats) == pytest.approx(grid.time_at(beats))
    assert Grid(120, 0).to_dict()["markers"] is None
