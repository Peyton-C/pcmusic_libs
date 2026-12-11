import numpy as np
import pytest

from pcmusic import dsp, mixchain

RATE = 44_100
SECONDS = 3


def noise(seed, level=0.1, low=None, high=None):
    out = np.random.default_rng(seed).standard_normal((SECONDS * RATE, 2)).astype(np.float32) * level
    if low and high:
        out = dsp.bandpass(out, RATE, low, high)
    return out


def rms(audio):
    return float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2)))


def buses():
    t = np.arange(SECONDS * RATE) / RATE
    kick = np.zeros(SECONDS * RATE, np.float32)
    for beat in np.arange(0, SECONDS, 0.5):
        start = int(beat * RATE)
        n = min(len(kick) - start, int(0.15 * RATE))
        kick[start:start + n] = 0.8 * np.sin(2 * np.pi * 55 * np.arange(n) / RATE) * np.exp(-np.arange(n) / RATE / 0.05)
    vocal = noise(3, 0.2, 300, 6_000)
    vocal[:RATE] = 0
    return {"Drums": np.stack([kick, kick], axis=1), "Bass": np.stack([0.3 * np.sin(2 * np.pi * 55 * t)] * 2, axis=1).astype(np.float32),
            "Other": noise(2, 0.1, 200, 8_000), "Vocals": vocal}


def test_four_stems_out():
    stems = mixchain.chain(buses(), RATE)
    assert tuple(stems) == mixchain.STEMS
    assert all(a.shape == (SECONDS * RATE, 2) and a.dtype == np.float32 for a in stems.values())


def test_stems_sum_to_the_premaster():
    stems = mixchain.chain(buses(), RATE)
    assert np.array_equal(mixchain.premaster(stems), np.sum(list(stems.values()), axis=0).astype(np.float32))


def test_missing_buses_are_silent():
    stems = mixchain.chain({"Other": noise(1)}, RATE)
    assert np.all(stems["Drums"] == 0) and np.all(stems["Bass"] == 0)
    assert rms(stems["Other"]) > 0


def test_sends_fold_into_their_stems():
    throws = noise(5, 0.2, 300, 3_000)
    dry = mixchain.chain({"Vocals": buses()["Vocals"]}, RATE)
    wet = mixchain.chain({"Vocals": buses()["Vocals"], "Vocal Throws": throws}, RATE)
    assert rms(wet["Vocals"] - dry["Vocals"]) > 0.01
    assert np.array_equal(wet["Other"], dry["Other"])


def test_drum_throws_ring_in_the_drums():
    hits = buses()["Drums"]
    dry = mixchain.chain({"Drums": hits}, RATE)
    wet = mixchain.chain({"Drums": hits, "Drum Throws": hits}, RATE)
    assert rms(wet["Drums"] - dry["Drums"]) > 0.001
    for stem in ("Bass", "Other", "Vocals"):
        assert np.array_equal(wet[stem], dry[stem])


def test_vocal_makeup():
    vocal = {"Vocals": buses()["Vocals"]}
    plain = mixchain.chain(vocal, RATE, mixchain.Settings(room_db=-90))
    made_up = mixchain.chain(vocal, RATE, mixchain.Settings(room_db=-90, vocal_makeup=3.0))
    assert 20 * np.log10(rms(made_up["Vocals"]) / rms(plain["Vocals"])) == pytest.approx(3.0, abs=0.05)


def test_bass_ducks_under_the_kick():
    b = buses()
    plain = mixchain.chain(b, RATE, mixchain.Settings(duck_db=0))["Bass"]
    ducked = mixchain.chain(b, RATE)["Bass"]
    on, off = slice(int(1.0 * RATE), int(1.02 * RATE)), slice(int(1.35 * RATE), int(1.45 * RATE))
    assert rms(ducked[on]) < 0.8 * rms(plain[on])
    assert rms(ducked[off]) == pytest.approx(rms(plain[off]), rel=0.05)


def test_other_makes_room_for_the_vocal():
    b = buses()
    plain = mixchain.chain(b, RATE, mixchain.Settings(pocket_db=0, pocket_side_db=0))["Other"]
    pocket = mixchain.chain(b, RATE)["Other"]
    band = lambda a: dsp.bandpass(dsp.mid_side(a)[0], RATE, 1_500, 3_500)
    sung, silent = slice(2 * RATE, 3 * RATE), slice(RATE // 4, 3 * RATE // 4)
    assert rms(band(pocket)[sung]) < 0.75 * rms(band(plain)[sung])
    assert rms(band(pocket)[silent]) == pytest.approx(rms(band(plain)[silent]), rel=0.05)


def test_section_curve():
    b = buses()
    curve = np.full(SECONDS * RATE, 0.5, np.float32)
    full, half = mixchain.chain(b, RATE), mixchain.chain(b, RATE, curve=curve)
    assert np.allclose(half["Drums"], full["Drums"] * 0.5, atol=1e-6)
    # The vocal follows the curve less, at 0.5 ** 0.6
    assert rms(half["Vocals"]) / rms(full["Vocals"]) == pytest.approx(0.5 ** 0.6, rel=0.01)


def test_seeded():
    b = buses()
    assert np.array_equal(mixchain.chain(b, RATE)["Vocals"], mixchain.chain(b, RATE)["Vocals"])
