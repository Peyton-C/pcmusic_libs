import numpy as np
import pytest

from pcmusic import audio, qa
from pcmusic.grid import Grid
from conftest import needs_ffmpeg

RATE = 44_100
GRID = Grid(120, 1.0)
LATE = 0.012


def hits(seconds=20.0, beats=36, late=LATE, drop=()):
    """A noise burst on every beat from beat 0, `late` seconds after it, louder on downbeats,
    leaving out the bars in `drop`."""
    rng = np.random.default_rng(0)
    out = rng.standard_normal(int(seconds * RATE)) * 1e-4
    for beat in range(beats):
        if beat // 4 + 1 in drop and beat % 4 == 0:
            continue
        start, n = int((GRID.time_at(beat) + late) * RATE), int(0.08 * RATE)
        out[start:start + n] += rng.standard_normal(n) * np.exp(-np.arange(n) / RATE / 0.02) * (0.5 if beat % 4 == 0 else 0.25)
    return np.stack([out, out], axis=1).astype(np.float32)


def test_grid_lock_reads_the_start_of_each_hit():
    report = qa.grid_lock(hits(), RATE, GRID, 20.0)
    found = [b["offset_ms"] for b in report["bars"] if b["offset_ms"] is not None]
    assert len(found) == 9 and report["bars"][-1]["offset_ms"] is None
    assert report["median_ms"] == pytest.approx(LATE * 1000, abs=3)
    assert report["spread_ms"] < 2
    assert report["local_bpm"] == [{"bars": [1, 8], "bpm": 120.0}]


def test_grid_lock_does_not_drift():
    report = qa.grid_lock(hits(60.0, 116), RATE, GRID, 60.0)
    found = [b["offset_ms"] for b in report["bars"] if b["offset_ms"] is not None]
    assert max(found) - min(found) < 2


def test_grid_jumps_find_the_bar_that_leaves_its_neighbours():
    # A steady 52 ms everywhere is a section's own offset, not a flaw
    steady = {"bars": [{"bar": b, "offset_ms": 52.0} for b in range(1, 13)]}
    assert qa.grid_jumps(steady) == []
    lock = {"bars": [{"bar": b, "offset_ms": -93.0 if b == 6 else (None if b == 9 else 52.0)} for b in range(1, 13)]}
    assert qa.grid_jumps(lock) == [{"bar": 6, "offset_ms": -93.0, "around_ms": 52.0}]


def test_onset_needs_a_hit():
    env = np.full(1000, 0.01)
    assert qa.onset_near(env, 0.001, 0.5) is None


def test_weak_joins():
    joins = qa.weak_joins(hits(drop=(6,)), RATE, GRID, [4, 6])
    assert [j["bar"] for j in joins] == [4, 6]
    assert not joins[0]["weak"] and abs(joins[0]["difference"]) < 1
    assert joins[1]["weak"] and joins[1]["difference"] < -10


def test_dead_air():
    audio_ = np.r_[hits(), np.zeros((RATE, 2), np.float32)]
    gaps = qa.dead_air(audio_, RATE)
    assert gaps[0][0] == 0.0 and gaps[0][1] == pytest.approx(1.0, abs=0.02)
    assert gaps[-1][1] == pytest.approx(21.0, abs=0.01)
    assert all(isinstance(x, float) for gap in gaps for x in gap)
    assert qa.dead_air(hits()[:int(19 * RATE)], RATE, shortest=0.6) == gaps[:1]


def test_empty_beds():
    table = {"bars": [1, 2, 3, 4], "levels": {"Vocals": [-20.0, -20.0, -90.0, -20.0],
                                               "Drums": [-12.0, -70.0, -70.0, -45.0]}}
    assert qa.empty_beds(table) == [2]


def test_loudness_report():
    loud = hits() * 3
    report = qa.loudness_report(loud, RATE, {"Drums": loud * 0.5, "Other": loud * 0.5})
    assert report["master"]["integrated"] == pytest.approx(report["stem_sum"]["integrated"], abs=0.01)
    assert report["master"]["peak_over"] and report["stem_sum"]["peak_over"]
    assert not qa.loudness_report(hits() * 0.1, RATE)["master"]["peak_over"]


@needs_ffmpeg
def test_listening_chunks(tmp_path):
    source = tmp_path / "render.wav"
    audio.write(source, hits(), RATE)
    paths = qa.listening_chunks(source, tmp_path / "chunks", seconds=6)
    assert len(paths) == 3 and paths[0].endswith("render 01.m4a")
    lengths = [audio.streams(p)[0]["duration"] for p in paths]
    assert sum(lengths) == pytest.approx(20.0, abs=0.2)
    assert max(lengths) - min(lengths) < 0.1


@needs_ffmpeg
def test_clip(tmp_path):
    source = tmp_path / "render.wav"
    audio.write(source, hits(), RATE)
    out = qa.clip(source, tmp_path / "fix.m4a", 4.0, 7.5)
    assert audio.streams(out)[0]["duration"] == pytest.approx(3.5, abs=0.05)
