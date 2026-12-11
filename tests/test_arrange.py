import shutil

import numpy as np
import pytest

from pcmusic import drums, mixchain
from pcmusic.arrange import Arrangement, Source
from pcmusic.grid import Grid

RATE = 8_000
needs_rubberband = pytest.mark.skipif(not shutil.which("rubberband") or not shutil.which("ffmpeg"),
                                      reason="needs rubberband")


def ramp(seconds: float) -> np.ndarray:
    """Stereo audio whose every frame is its own index, so a cut can be read back."""
    n = np.arange(int(seconds * RATE), dtype=np.float32)
    return np.stack([n, -n], axis=1)


def song(seconds: float = 20.0, bpm: float = 120.0, beat_zero: float = 0.5) -> Source:
    return Source({"Drums": ramp(seconds), "Vocals": ramp(seconds)}, Grid(bpm, beat_zero))


def mashup(**sources) -> Arrangement:
    return Arrangement(Grid(120.0, 0.0), RATE, sources or {"a": song()})


def test_place_cuts_the_bars_asked_for():
    arr = mashup()
    arr.place("Drums", "a", "Drums", 2, 3, 1, fade_in_ms=0, fade_out_ms=0)
    out = arr.render()["Drums"]
    assert len(out) == 2 * 2 * RATE                      # to the end of bar 2, 2 s a bar
    first = int(2.0 * RATE)                              # mashup bar 2
    source_bar3 = int((0.5 + 4.0) * RATE)                # source bar 3, after its 0.5 s lead in
    assert not out[:first].any()
    assert np.array_equal(out[first:, 0], np.arange(source_bar3, source_bar3 + 2 * RATE, dtype=np.float32))
    assert np.array_equal(out[first:, 1], -out[first:, 0])


def test_fades_and_gain():
    arr = mashup()
    arr.place("Drums", "a", "Drums", 1, 1, 1, gain_db=-6.0, fade_in_ms=10, fade_out_ms=20)
    out = arr.render()["Drums"][:, 0]
    plain = np.arange(int(0.5 * RATE), int(2.5 * RATE), dtype=np.float32) * 10 ** (-6 / 20)
    assert out[0] == 0 and out[-1] == 0
    middle = slice(int(0.01 * RATE), -int(0.02 * RATE))
    assert np.allclose(out[middle], plain[middle], rtol=1e-5)
    # A fade longer than half the placement is held to half
    short = mashup()
    short.place("Drums", "a", "Drums", 1, 1, 0.01, fade_in_ms=500, fade_out_ms=500)
    assert short.render()["Drums"][:, 0].max() > 0


def test_back_to_back_meets_exactly():
    arr = Arrangement(Grid(97.0, 0.0), RATE, {"a": Source({"Drums": ramp(20)}, Grid(97.0, 0.3))})
    for bar in (1, 1.37, 2.5):
        arr.place("Drums", "a", "Drums", bar + 1, bar, {1: 0.37, 1.37: 1.13, 2.5: 1.0}[bar], fade_in_ms=0, fade_out_ms=0)
    out = arr.render()["Drums"][:, 0]
    start = int(round(60 / 97 * 4 * RATE))
    end = int(round(60 / 97 * 4 * 3.5 * RATE))
    steps = np.diff(out[start:end])
    assert np.all(steps == 1.0)


def test_off_the_ends_is_silence():
    arr = mashup()
    arr.place("Drums", "a", "Drums", 1, 0, 1, fade_in_ms=0, fade_out_ms=0)   # the bar before the song's bar 1
    out = arr.render()["Drums"][:, 0]
    lead = int(1.5 * RATE)                                                    # 2 s back from 0.5 s
    assert not out[:lead].any() and out[lead + 1] == 1


def test_window_changes_only_what_came_before():
    arr = mashup()
    arr.place("Drums", "a", "Drums", 1, 1, 2, fade_in_ms=0, fade_out_ms=0)
    arr.place("Vocals", "a", "Vocals", 1, 1, 2, fade_in_ms=0, fade_out_ms=0)
    arr.window(["Drums", "Vocals", "Bass"], 1.5, 2.5, -60.0, ramp_ms=50)
    arr.place("Drums", "a", "Drums", 2, 5, 0.25, fade_in_ms=0, fade_out_ms=0)
    buses = arr.render()
    assert "Bass" not in buses
    plain = np.arange(int(0.5 * RATE), int(4.5 * RATE), dtype=np.float32)
    vocal = buses["Vocals"][:, 0]
    s0, s1 = int(1.0 * RATE), int(3.0 * RATE)
    assert np.array_equal(vocal[:s0], plain[:s0])
    assert np.allclose(vocal[s0 + 400:s1 - 400], plain[s0 + 400:s1 - 400] * 1e-3, rtol=1e-4)
    assert np.array_equal(vocal[s1:], plain[s1:])
    # The ramp runs inside the window
    assert plain[s0 + 100] * 1e-3 < vocal[s0 + 100] < plain[s0 + 100]
    # The hit placed after the gate plays through it
    hit = buses["Drums"][int(2.0 * RATE):int(2.5 * RATE), 0] - vocal[int(2.0 * RATE):int(2.5 * RATE)]
    assert np.allclose(hit, np.arange(int(8.5 * RATE), int(9.0 * RATE)), rtol=1e-6)


def test_loop_at_and_length():
    arr = mashup()
    looped = arr.loop("Drums", "a", "Drums", 3, 1, 2, 3)
    assert [p.at for p in looped] == [3, 5, 7]
    assert [p.end for p in arr.at(6.5)] == [7]
    assert arr.at(9) == []
    assert arr.length() == 16 * RATE
    arr.bars = 10
    assert arr.length() == 20 * RATE


def test_curve_is_straight_in_db():
    arr = mashup()
    arr.bars = 4
    gain = arr.curve([(2, 0.0), (3, -12.0)])
    assert gain[0] == 1.0 and gain[-1] == pytest.approx(10 ** (-12 / 20))
    assert gain[int(3.0 * RATE)] == pytest.approx(10 ** (-6 / 20), rel=1e-4)
    assert np.all(arr.curve([]) == 1.0)


def test_effect_and_errors():
    arr = mashup()
    arr.place("Drums", "a", "Drums", 1, 1, 1, fade_in_ms=0, fade_out_ms=0, effect=lambda x, rate: x * 0 + 1)
    assert np.all(arr.render()["Drums"] == 1)
    with pytest.raises(KeyError):
        arr.place("Drums", "b", "Drums", 1, 1, 1)
    with pytest.raises(KeyError):
        arr.place("Drums", "a", "Bass", 1, 1, 1)
    with pytest.raises(ValueError):
        arr.place("Drums", "a", "Drums", 1, 1, 0)


def test_buses_go_to_the_mix_chain():
    rate = 44_100
    noise = (np.random.default_rng(0).standard_normal((10 * rate, 2)) * 0.1).astype(np.float32)
    arr = Arrangement(Grid(120.0, 0.0), rate, {"a": Source({"Drums": noise, "Vocals": noise}, Grid(120.0, 0.0))})
    arr.place("Drums", "a", "Drums", 1, 1, 2)
    arr.place("Vocals", "a", "Vocals", 2, 1, 1)
    stems = mixchain.chain(arr.render(), rate, curve=arr.curve([(1, -3.0)]))
    assert set(stems) == set(mixchain.STEMS) and len(stems["Drums"]) == arr.length()


@needs_rubberband
def test_another_tempo_is_stretched_onto_the_grid():
    rate = 22_050
    clicks = np.zeros((int(20 * rate), 2), np.float32)
    source_grid = Grid(100.0, 0.25)
    for beat in range(28):
        i = int(round(source_grid.time_at(beat) * rate))
        clicks[i:i + 200] += (np.hanning(400)[200:] * np.sin(np.arange(200) * 0.5))[:, None]
    arr = Arrangement(Grid(128.0, 0.0), rate, {"a": Source({"Drums": clicks}, source_grid)})
    arr.place("Drums", "a", "Drums", 2, 3, 4, fade_in_ms=0)
    out = arr.render()["Drums"]
    assert len(out) == int(round(60 / 128 * 4 * 5 * rate))
    found = [h.beat for h in drums.hits(out, rate, Grid(128.0, 0.0))]
    assert len(found) == 16
    assert np.allclose(found, np.arange(4, 20), atol=0.02)
