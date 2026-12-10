import json
from pathlib import Path

import numpy as np
import pytest

from pcmusic.grid import Grid
from pcmusic.gridfit import (better, find_tempo_changes, fit, fit_grid, number_beats, off_grid,
                             rescale)

FIXTURES = sorted((Path(__file__).parent / "fixtures" / "grids").glob("*.json"))


# ------------------------------------------------------------------ real tracked beats

@pytest.mark.parametrize("path", FIXTURES, ids=[path.stem for path in FIXTURES])
def test_tracked_beats_give_the_saved_grid(path):
    fixture = json.loads(path.read_text())
    expected = fixture["expected"]
    found = fit(fixture["beats"], fixture["downbeats"], fixture["duration"])
    grid = found.grid.to_dict()
    assert grid["bpm"] == pytest.approx(expected["bpm"], abs=1e-9)
    assert grid["beat_zero"] == pytest.approx(expected["beat_zero"], abs=1e-9)
    assert grid["beats_per_bar"] == expected["beats_per_bar"]
    assert grid["tempo_changes"] == expected["tempo_changes"]
    assert grid["markers"] == expected["markers"]
    assert found.downbeat_found == expected["downbeat_found"]
    assert found.off_grid == expected["off_grid"]
    assert found.drift == expected["drift"]


def test_the_fixtures_cover_changes_drift_and_a_lost_pulse():
    expected = {path.stem: json.loads(path.read_text())["expected"] for path in FIXTURES}
    assert any(e["tempo_changes"] for e in expected.values())
    assert any(e["markers"] for e in expected.values())
    assert any(e["tempo_changes"] and e["markers"] for e in expected.values())
    assert any(not e["markers"] and e["off_grid"] for e in expected.values())


# ---------------------------------------------------------------------- one tempo

def tracked(bpm, count, start=0.3, downbeat_index=1, beats_per_bar=4):
    # Mimic beat_this: 20 ms frames, a few dropped beats and downbeats every bar.
    times = start + np.arange(count) * 60 / bpm
    beats = np.round(times / 0.02) * 0.02
    downbeats = beats[downbeat_index::beats_per_bar]
    return np.delete(beats, [index for index in (5, 17, 40) if index < count]), downbeats


def played(segments, start=0.5):
    """Beat times for (bpm, count) segments played one after another."""
    times, at = [], start
    for bpm, count in segments:
        for _ in range(count):
            times.append(at)
            at += 60 / bpm
    return np.array(times)


def jitter(beats, seed=1):
    """beat_this's 20 ms frames, and a little wander besides."""
    noise = np.random.default_rng(seed).normal(0, 0.004, len(beats))
    return np.round((beats + noise) / 0.02) * 0.02


def grid_error(grid, beats):
    return np.abs(beats - grid.time_at(np.round(grid.beat_at(beats))))


def test_grid_fit_recovers_tempo_and_downbeat_from_tracked_beats():
    beats, downbeats = tracked(171, 200)
    bpm, beat_zero, beats_per_bar, detected = fit_grid(beats, downbeats)
    assert bpm == pytest.approx(171, abs=0.05)
    assert beat_zero == pytest.approx(0.3 + 60 / 171, abs=0.01)
    assert (beats_per_bar, detected) == (4, True)
    assert off_grid(beats, Grid(bpm, beat_zero)) == []

    bpm, beat_zero, _, _ = fit_grid(*tracked(120, 64), bpm=120)
    assert (bpm, beat_zero) == (120, pytest.approx(0.8, abs=0.01))
    assert fit_grid(*tracked(100, 90, beats_per_bar=3))[2] == 3
    # A downbeat fitted just before the recording starts moves to the next bar.
    assert fit_grid(*tracked(120, 64, start=-0.02, downbeat_index=0))[1] == pytest.approx(1.98, abs=0.01)


def test_too_few_beats_is_no_grid():
    with pytest.raises(ValueError):
        fit_grid(np.arange(7) * 0.5, [])


def test_a_steady_song_keeps_one_tempo_from_its_first_downbeat():
    beats = played([(128, 256)], start=0.31)
    found = fit(beats, beats[1::4], 130)
    assert found.grid.bpm == pytest.approx(128, abs=0.01)
    assert found.grid.beat_zero == pytest.approx(beats[1], abs=0.005)
    assert found.grid.changes == [] and not found.grid.varies and found.downbeat_found
    assert found.grid.beat_markers() == [(pytest.approx(found.grid.beat_zero), None)]
    # beat_this wandering for a few beats, as it does on 3, is not drift
    wandering = jitter(played([(135, 450)]))
    wandering[200:205] -= np.array([0.02, 0.04, 0.04, 0.04, 0.02])
    assert not fit(wandering, wandering[::4], wandering[-1] + 1).grid.varies


def test_grid_fit_ignores_and_reports_a_passage_in_another_tempo():
    steady, downbeats = tracked(124, 120)
    drift = steady[-1] + np.cumsum(np.full(12, 60 / 110))
    beats = np.r_[steady, drift]
    bpm, beat_zero, _, _ = fit_grid(beats, downbeats)
    assert bpm == pytest.approx(124, abs=0.05)
    [(begin, end)] = off_grid(beats, Grid(bpm, beat_zero))
    assert drift[0] <= begin < end <= drift[-1] + 0.01


def test_grid_fit_outweighs_dense_stray_beats_by_time():
    steady, downbeats = tracked(87, 300)
    # A lost pulse: more beats than the steady part, in a third of the time.
    noise = steady[-1] + np.sort(np.random.default_rng(1).uniform(0.1, 100, 400))
    beats = np.r_[steady, noise]
    bpm, beat_zero, beats_per_bar, _ = fit_grid(beats, np.r_[downbeats, noise[::3]])
    assert (bpm, beats_per_bar) == (pytest.approx(87, abs=0.05), 4)
    assert off_grid(beats, Grid(bpm, beat_zero))[-1][1] == pytest.approx(noise[-1], abs=1)


def test_off_grid_ignores_double_time_but_reports_a_half_beat_shift():
    beats = 0.5 + np.arange(64) * 0.5
    double = np.sort(np.r_[beats, beats[20:40] + 0.25])
    assert off_grid(double, Grid(120, 0.5)) == []
    assert off_grid(beats, Grid(120, 0.75)) == [[0.5, 32.0]]


# ------------------------------------------------------------------- tempo changes

def test_a_passage_at_another_tempo_becomes_a_tempo_change():
    beats = played([(135, 320), (120, 96)])
    found = fit(beats, beats[::4], beats[-1] + 1)
    grid = found.grid
    assert grid.bpm == pytest.approx(135, abs=0.01)
    [change] = grid.changes
    assert change["bpm"] == pytest.approx(120, abs=0.05)
    assert change["time"] == pytest.approx(beats[320], abs=0.03)
    assert grid_error(grid, beats).max() < 0.02 and found.off_grid == []
    markers = grid.beat_markers()
    assert markers[-1][1] is None and all(n >= 1 for _, n in markers[:-1])


def test_a_slower_outro_is_found_at_its_bar_line():
    main = 0.3 + np.arange(200) * 60 / 135
    # Open the outro with tracked 16ths, as beat_this does in bad guy.
    steady = main[-1] + 0.5 + np.arange(48) * 0.5
    outro = np.sort(np.r_[steady, steady[2:6] + 0.25])
    beats = np.r_[main, outro]
    [change] = find_tempo_changes(beats, [], 135, 0.3, 4)
    assert change == {"time": pytest.approx(outro[0], abs=0.01), "bpm": pytest.approx(120, abs=0.1)}
    assert off_grid(beats, Grid(135, 0.3, 4, [change])) == []

    # With downbeats, the change moves to the outro's first bar line, here its third beat.
    downbeats = np.r_[main[::4], steady[2::4]]
    [change] = find_tempo_changes(beats, downbeats, 135, 0.3, 4)
    assert change == {"time": pytest.approx(steady[2], abs=0.01), "bpm": pytest.approx(120, abs=0.1), "bar": True}
    grid = Grid(135, 0.3, 4, [change])
    assert (grid.beat_at(downbeats) + 2) % 4 - 2 == pytest.approx(0, abs=0.05)

    noise = main[-1] + np.sort(np.random.default_rng(2).uniform(0.2, 60, 200))
    assert find_tempo_changes(np.r_[main, noise], [], 135, 0.3, 4) == []


def test_a_half_beat_jump_at_the_same_tempo_is_not_a_tempo_change():
    # Clarity's drops sit half a beat from its verses at the same 128 BPM.
    beats = np.r_[played([(128, 160)]), played([(128, 160)], start=0.5 + 160 * 60 / 128 + 30 / 128)]
    assert find_tempo_changes(beats, beats[::4], 128, 0.5, 4) == []


# ------------------------------------------------------------------------- drift

def test_a_slowing_outro_is_followed_to_its_end():
    # Good Luck, Babe!'s outro, 117 down to 81 over about 30 beats
    tempos = np.r_[np.full(360, 117), np.linspace(117, 81, 32)]
    beats = jitter(0.5 + np.r_[0, np.cumsum(60 / tempos[:-1])])
    found = fit(beats, beats[::4], beats[-1] + 1)
    grid = found.grid
    assert grid.varies and grid.bpm == pytest.approx(117, abs=0.2)
    assert np.median(grid_error(grid, beats)) < 0.010 and grid_error(grid, beats).max() < 0.040
    first, last = found.drift[-1]["bpm"]
    assert first > last and last < 90
    # Markers move forward, a beat or more apart, so Serato and Mixxx take them
    markers = grid.beat_markers()
    assert all(n >= 1 for _, n in markers[:-1])
    assert all(b[0] > a[0] for a, b in zip(markers, markers[1:]))


def test_a_drifting_band_is_followed():
    # A live band wandering between 116 and 118
    tempos = 117 + np.sin(np.arange(400) / 60)
    beats = jitter(0.5 + np.r_[0, np.cumsum(60 / tempos[:-1])])
    grid = fit(beats, beats[::4], beats[-1] + 1).grid
    assert grid.varies and np.median(grid_error(grid, beats)) < 0.010


def test_a_drifting_opening_starts_bar_1_at_its_first_downbeat():
    # drop dead opens at 130 BPM a little over half a beat behind the grid of its second
    # half, catches up between 60 and 103 s, then holds 130. The fitted grid only meets
    # the music once it has caught up.
    tempos = np.r_[np.full(128, 130), np.full(92, 130 * 92 / 91.4), np.full(260, 130)]
    beats = jitter(0.24 + np.r_[0, np.cumsum(60 / tempos[:-1])])
    assert fit_grid(beats, beats[::4])[1] > 90
    found = fit(beats, beats[::4], beats[-1] + 1)
    grid = found.grid
    assert grid.beat_zero == pytest.approx(beats[0], abs=0.02)
    assert grid.bar_at(beats[0] + 0.01) == 1
    assert found.off_grid == [] and np.median(grid_error(grid, beats)) < 0.010
    saved = Grid.from_dict(json.loads(json.dumps(grid.to_dict())))
    assert saved.time_at(np.array([0, 100, 400])) == pytest.approx(grid.time_at(np.array([0, 100, 400])))


def test_a_lost_pulse_is_not_followed():
    rng = np.random.default_rng(3)
    steady = played([(87, 300)])
    # Beats far too often and at random, as in Runaway's vocoder outro
    lost = np.sort(steady[-1] + rng.uniform(0.3, 60, 200))
    beats = np.r_[steady, lost]
    found = fit(beats, steady[::4], beats[-1] + 1)
    assert found.grid.bpm == pytest.approx(87, abs=0.05)
    assert np.isnan(number_beats(found.grid, beats)[300:]).mean() > 0.5
    # With no run of beats on the grid anywhere, nothing is numbered
    assert np.isnan(number_beats(found.grid, lost)).all()
    assert found.off_grid and found.off_grid[-1][1] > steady[-1]


def test_a_supplied_bpm_is_kept_without_changes_or_drift():
    beats = played([(135, 320), (120, 96)])
    found = fit(beats, beats[::4], beats[-1] + 1, bpm=135, automatic=False)
    assert found.grid.bpm == 135 and found.grid.changes == [] and not found.grid.varies
    assert found.off_grid


# ------------------------------------------------------------------- better, rescale

def test_the_grid_that_fits_its_beats_better_is_kept():
    steady = played([(70, 200)])
    clean = fit(steady, steady[::4], steady[-1] + 1)
    # The same song with a stretch where the tracker lost the pulse, as a voice can pull
    # it off a piano
    lost = steady.copy()
    lost[60:120] += np.random.default_rng(2).uniform(0.15, 0.35, 60) * 60 / 70
    rough = fit(np.sort(lost), steady[::4], steady[-1] + 1)
    assert rough.off_grid
    assert better(clean, rough) and not better(rough, clean)
    # A grid at another count is another reading of the song, never a better one
    fast = played([(140, 400)])
    assert not better(fit(fast, fast[::4], fast[-1] + 1), rough)


def test_doubling_puts_a_beat_halfway_and_keeps_the_downbeats():
    grid = Grid(70.0, 0.5, 4, [{"time": 30.5, "bpm": 75.0, "bar": True}])
    doubled = rescale(grid, 2, 60)
    assert doubled.bpm == pytest.approx(140, abs=0.01)
    assert doubled.time_at(0) == pytest.approx(grid.time_at(0))
    beats = grid.beat_times(60)
    assert np.abs(doubled.time_at(np.round(doubled.beat_at(beats))) - beats).max() < 0.001
    halfway = (beats[:-1] + beats[1:]) / 2
    assert np.abs(doubled.beat_at(halfway) - np.round(doubled.beat_at(halfway))).max() < 0.002
    assert set(np.round(doubled.beat_at(grid.bar_lines(60))).astype(int) % 4) == {0}
    halved = rescale(doubled, 0.5, 60)
    assert halved.bpm == pytest.approx(70)
    assert np.abs(halved.beat_times(60) - beats[:len(halved.beat_times(60))]).max() < 0.002
    with pytest.raises(ValueError):
        rescale(grid, 3, 60)

