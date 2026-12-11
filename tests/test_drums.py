import numpy as np
import pytest

from pcmusic import drums
from pcmusic.grid import Grid

RATE = 44_100
GRID = Grid(120.0, 0.5)


def kick(level: float = 0.8, seconds: float = 0.6) -> np.ndarray:
    """A kick: a sine falling from 120 to 50 Hz with a short click on top."""
    t = np.arange(int(seconds * RATE)) / RATE
    freq = 50 + 70 * np.exp(-t / 0.03)
    body = np.sin(2 * np.pi * np.cumsum(freq) / RATE) * np.exp(-t / 0.12)
    click = np.random.default_rng(1).standard_normal(len(t)) * np.exp(-t / 0.002) * 0.3
    return level * (body + click)


def snare(level: float = 0.5, seconds: float = 0.25) -> np.ndarray:
    """A snare: noise above 2 kHz decaying over 60 ms."""
    from pcmusic import dsp
    t = np.arange(int(seconds * RATE)) / RATE
    noise = dsp.highpass(np.random.default_rng(2).standard_normal(len(t)).astype(np.float32), RATE, 2000)
    return level * noise * np.exp(-t / 0.06)


def stem(events, seconds: float = 5.0) -> np.ndarray:
    """A stereo drum stem with each (sound, beat) placed at its beat on GRID."""
    out = np.zeros(int(seconds * RATE))
    for sound, beat in events:
        i = int(round(GRID.time_at(beat) * RATE))
        out[i:i + len(sound)] += sound[:len(out) - i]
    return np.stack([out, out], axis=1).astype(np.float32)


def groove_stem():
    """Kicks on every beat of two bars, snares on beats 1 and 3 of each."""
    return stem([(kick(), b) for b in range(8)] + [(snare(), b) for b in (1, 3, 5, 7)])


def test_split_lanes():
    lanes = drums.split(groove_stem(), RATE)
    assert set(lanes) == {"kick", "snare"}
    custom = drums.split(groove_stem(), RATE, {"mid": ("bandpass", (300.0, 1200.0))})
    assert set(custom) == {"mid"}
    with pytest.raises(ValueError):
        drums.split(groove_stem(), RATE, {"x": ("notch", 100.0)})


def test_transcribe_finds_each_lane():
    audio = groove_stem()
    found = drums.transcribe(drums.split(audio, RATE), RATE, GRID, timing=audio)
    kicks = [h.beat for h in found if h.lane == "kick"]
    snares = {round(h.beat): h for h in found if h.lane == "snare"}
    assert np.allclose(kicks, range(8), atol=0.004)       # 2 ms at 120 BPM
    assert {1, 3, 5, 7} <= set(snares)
    assert all(abs(snares[b].beat - b) < 0.004 for b in (1, 3, 5, 7))
    # The click is above 1.5 kHz too, so the snare lane hears the kicks, but quieter
    quiet = [snares[b].velocity for b in (0, 2, 4, 6) if b in snares]
    assert all(v < snares[1].velocity for v in quiet)


def test_apart_drops_hits_on_another_lane():
    a = [drums.Hit("snare", b, -6.0) for b in (0.0, 1.0, 1.5, 3.01)]
    b = [drums.Hit("kick", b, -3.0) for b in (0.0, 1.5, 3.0)]
    assert [h.beat for h in drums.apart(a, b)] == [1.0]
    assert drums.apart(a, []) == a


def test_hit_timing_on_the_stem():
    audio = stem([(kick(), 0.0), (kick(), 1.0)])
    lane = drums.split(audio, RATE)["kick"]
    late = drums.hits(lane, RATE, GRID)
    timed = drums.hits(lane, RATE, GRID, timing=audio)
    assert all(abs(h.beat - round(h.beat)) < 0.004 for h in timed)
    assert all(t.beat <= l.beat for t, l in zip(timed, late))


def test_velocity_and_threshold():
    audio = stem([(kick(0.8), 0), (kick(0.8 * 10 ** (-12 / 20)), 1), (kick(0.8 * 10 ** (-40 / 20)), 2)])
    found = drums.hits(audio, RATE, GRID)
    assert [round(h.beat) for h in found] == [0, 1]
    assert found[0].velocity == 127
    assert found[1].velocity == pytest.approx(np.interp(-12, [-30, 0], [40, 127]), abs=3)
    assert found[0].level - found[1].level == pytest.approx(12, abs=0.5)
    assert len(drums.hits(audio, RATE, GRID, threshold=-6)) == 1


def test_start_and_end():
    audio = groove_stem()
    found = drums.hits(audio, RATE, GRID, 2.0, 5.0)
    assert [round(h.beat) for h in found] == [2, 3, 4]
    assert drums.hits(audio, RATE, GRID, 2.0, 2.001) == []


def test_spacing_merges_a_flam():
    # A grace note 12 dB down, 30 ms before the stroke
    audio = stem([(kick(0.8 * 10 ** (-12 / 20)), 0.0), (kick(), 0.06)])
    assert len(drums.hits(audio, RATE, GRID)) == 1
    assert len(drums.hits(audio, RATE, GRID, spacing=0.02)) == 2


def test_silence():
    assert drums.hits(np.zeros((RATE, 2), np.float32), RATE, GRID) == []


def test_feel_and_quantize():
    # Offbeat sixteenths 0.05 beats late, as a swing
    played = [drums.Hit("hat", b + (0.05 if (b * 4) % 2 else 0.0), -10.0) for b in np.arange(0, 8, 0.25)]
    groove = drums.feel(played)
    assert groove[1] == pytest.approx(0.05) and groove[0] == pytest.approx(0.0)
    assert drums.offset(played[1]) == pytest.approx(0.05)
    straight = drums.quantize(played)
    assert [h.beat for h in straight] == list(np.arange(0, 8, 0.25))
    swung = drums.quantize(straight, groove=groove)
    assert np.allclose([h.beat for h in swung], [h.beat for h in played])


def test_shift_and_part():
    hits = [drums.Hit("kick", 0.0, -3.0, 120), drums.Hit("snare", 1.0, -6.0, 90), drums.Hit("cowbell", 2.0, -6.0)]
    moved = drums.shift(hits, 64)
    assert [h.beat for h in moved] == [64.0, 65.0, 66.0]
    part = drums.to_part(moved)
    assert part.channel == 9
    assert [(n.start, n.pitch, n.velocity) for n in part.notes] == [(64.0, 36, 120), (65.0, 38, 90)]
    assert [n.pitch for n in drums.to_part(hits, notes={"cowbell": 56}).notes] == [36, 38, 56]
