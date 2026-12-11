import numpy as np
import pytest

from pcmusic import levels
from pcmusic.grid import Grid

RATE = 8_000


def burst(seconds, db, rate=RATE):
    """Noise at an RMS level in dB."""
    return np.random.default_rng(0).normal(0, 10 ** (db / 20), int(seconds * rate))


def test_rms_reads_its_level_and_floors_silence():
    assert levels.rms_db(burst(1, -12)) == pytest.approx(-12, abs=0.1)
    assert levels.rms_db(np.zeros(100)) == levels.FLOOR
    assert levels.rms_db(np.zeros(0)) == levels.FLOOR
    stereo = np.stack([burst(1, -12), burst(1, -12)], axis=1)
    assert levels.rms_db(stereo) == pytest.approx(-12, abs=0.1)


def test_the_energy_map_has_a_row_per_bar():
    # 120 BPM from 0.5 s: the pickup is bar 0, and bar 2 runs from 2.5 to 4.5 s
    grid = Grid(120, 0.5)
    drums = np.r_[np.zeros(int(2.5 * RATE)), burst(2, -10), np.zeros(int(3.5 * RATE))]
    vocals = np.r_[burst(8, -20)]
    table = levels.energy_map({"Drums": drums, "Vocals": vocals}, RATE, grid, 8.0)
    assert table["bars"] == [0, 1, 2, 3, 4]
    assert table["start"] == [-1.5, 0.5, 2.5, 4.5, 6.5]
    assert table["levels"]["Drums"][2] == pytest.approx(-10, abs=0.2)
    assert table["levels"]["Drums"][1] == table["levels"]["Drums"][3] == levels.FLOOR
    # The pickup bar is mostly before the recording, which counts as silence
    assert table["levels"]["Vocals"][0] < -20
    assert table["levels"]["Vocals"][1] == pytest.approx(-20, abs=0.2)


def test_grid_levels_step_along_the_grid():
    grid = Grid(120, 0.0)
    clicks = np.zeros(4 * RATE)
    for beat in range(8):
        start = int(beat * 0.5 * RATE)
        clicks[start:start + RATE // 40] = 0.5
    beats, db = levels.grid_levels(clicks, RATE, grid, 0, 4, 0.25)
    assert beats.tolist() == [i * 0.25 for i in range(16)]
    # The click is in the first sixteenth of every beat
    assert (db[::4] > db[1::4] + 40).all()


def test_vocal_activity_finds_the_singing_and_bridges_breaths():
    quiet = np.zeros(RATE)
    voice = np.r_[quiet, burst(2, -15), np.zeros(RATE // 4), burst(2, -18), quiet, quiet,
                  burst(1, -16), burst(0.1, -60), quiet, burst(0.1, -16), quiet]
    ranges = levels.vocal_activity(voice, RATE)
    # The breath between the first two phrases is bridged, the click at the end is too short
    assert len(ranges) == 2
    assert ranges[0][0] == pytest.approx(1.0, abs=0.1) and ranges[0][1] == pytest.approx(5.25, abs=0.1)
    assert ranges[1][0] == pytest.approx(7.25, abs=0.1) and ranges[1][1] == pytest.approx(8.25, abs=0.1)
    assert all(isinstance(t, float) for r in ranges for t in r)
    assert levels.vocal_activity(np.zeros(RATE), RATE) == []
