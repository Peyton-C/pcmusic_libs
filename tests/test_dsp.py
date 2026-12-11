import numpy as np
import pytest

from pcmusic import dsp

RATE = 44_100


def sine(freq, seconds=1.0, level=0.5):
    t = np.arange(int(seconds * RATE)) / RATE
    return (level * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def rms(audio):
    return float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2)))


def db(ratio):
    return 20 * np.log10(ratio)


def test_filters_pass_and_stop():
    low, high = sine(60), sine(5_000)
    assert rms(dsp.highpass(low, RATE, 500)) < 0.01 * rms(low)
    assert rms(dsp.highpass(high, RATE, 500)) == pytest.approx(rms(high), rel=0.01)
    assert rms(dsp.lowpass(high, RATE, 500)) < 0.01 * rms(high)
    assert rms(dsp.bandpass(sine(1_000), RATE, 500, 2_000)) == pytest.approx(rms(sine(1_000)), rel=0.02)


def test_filters_are_zero_phase():
    tone = sine(1_000)
    out = dsp.lowpass(tone, RATE, 8_000)
    assert np.max(np.abs(out[2000:-2000] - tone[2000:-2000])) < 0.01


def test_filters_keep_channels_apart():
    stereo = np.stack([sine(1_000), np.zeros(RATE, np.float32)], axis=1)
    out = dsp.highpass(stereo, RATE, 100)
    assert out.shape == stereo.shape and np.all(out[:, 1] == 0)


@pytest.mark.parametrize("gain", [6.0, -4.0])
def test_bell_sets_its_gain_at_its_centre(gain):
    tone = sine(2_000, 2.0)
    out = dsp.bell(tone, RATE, 2_000, gain, q=1.0)
    assert db(rms(out[RATE:]) / rms(tone[RATE:])) == pytest.approx(gain, abs=0.1)
    far = sine(100, 2.0)
    assert db(rms(dsp.bell(far, RATE, 2_000, gain)[RATE:]) / rms(far[RATE:])) == pytest.approx(0, abs=0.2)


def test_shelves():
    high, low = sine(15_000, 2.0), sine(50, 2.0)
    assert db(rms(dsp.shelf(high, RATE, 3_000, 6.0)[RATE:]) / rms(high[RATE:])) == pytest.approx(6, abs=0.3)
    assert db(rms(dsp.shelf(low, RATE, 3_000, 6.0)[RATE:]) / rms(low[RATE:])) == pytest.approx(0, abs=0.3)
    assert db(rms(dsp.shelf(low, RATE, 200, -6.0, high=False)[RATE:]) / rms(low[RATE:])) == pytest.approx(-6, abs=0.3)


def test_sweep_closes_down():
    noise = np.random.default_rng(0).standard_normal(4 * RATE).astype(np.float32) * 0.1
    out = dsp.sweep(noise, RATE, 18_000, 200)
    assert rms(out[:RATE // 2]) > 3 * rms(out[-RATE // 2:])
    assert out.shape == noise.shape


def test_db_gain_and_fade():
    tone = sine(440)
    assert rms(dsp.db_gain(tone, -6)) / rms(tone) == pytest.approx(10 ** (-6 / 20))
    faded = dsp.fade(np.ones(RATE, np.float32), RATE, 10, 20)
    assert faded[0] == 0 and faded[-1] == 0 and faded[RATE // 2] == 1
    assert faded[int(0.010 * RATE)] == 1 and 0 < faded[int(0.005 * RATE)] < 1


def test_curve_holds_and_ramps():
    out = dsp.curve(100, [(20, 1.0), (60, 0.0)])
    assert np.all(out[:21] == 1) and np.all(out[60:] == 0)
    assert out[40] == pytest.approx(0.5, abs=0.01)
    assert np.all(np.diff(out[20:61]) <= 0)
    assert np.all(dsp.curve(10, []) == 1)


def test_compressor_reduces_over_threshold_only():
    quiet, loud = sine(1_000, 1.0, 0.05), sine(1_000, 1.0, 0.9)
    assert rms(dsp.compress(quiet, RATE, -18, 4)) == pytest.approx(rms(quiet), rel=0.01)
    out = dsp.compress(loud, RATE, -18, 4, knee_db=0)
    # Peak -0.9 dB is 17.1 over, so 4:1 takes 12.8 dB off
    assert db(rms(out[RATE // 2:]) / rms(loud[RATE // 2:])) == pytest.approx(-12.8, abs=0.3)


def test_compressor_on_rms():
    loud = sine(1_000, 1.0, 0.9)
    out = dsp.compress(loud, RATE, -18, 4, knee_db=0, detection="rms")
    # RMS is 3 dB under the peak, -3.9 dB, so 14.1 over takes 10.6 dB off
    assert db(rms(out[RATE // 2:]) / rms(loud[RATE // 2:])) == pytest.approx(-10.6, abs=0.3)
    with pytest.raises(ValueError):
        dsp.compress(loud, RATE, detection="lufs")


def test_compressor_makeup():
    quiet = sine(1_000, 1.0, 0.05)
    out = dsp.compress(quiet, RATE, -18, 4, makeup_db=2.0, detection="rms")
    assert db(rms(out) / rms(quiet)) == pytest.approx(2.0, abs=0.05)


def test_compressor_keyed():
    music, key = sine(500, 1.0, 0.1), sine(3_000, 1.0, 0.9)
    out = dsp.compress(music, RATE, -18, 4, knee_db=0, key=key)
    assert db(rms(out[RATE // 2:]) / rms(music[RATE // 2:])) == pytest.approx(-12.8, abs=0.3)


def test_envelope_rises_and_falls():
    burst = np.r_[np.zeros(RATE // 2), sine(1_000, 0.5, 0.8)].astype(np.float32)
    burst = np.r_[burst, np.zeros(RATE // 2, np.float32)]
    env = dsp.envelope(burst, RATE)
    assert env[RATE // 4] < 0.01 and env[RATE - 100] == pytest.approx(0.8, rel=0.05)
    assert env[RATE + RATE // 20] < env[RATE - 100]


def test_soft_clip():
    x = np.linspace(-2, 2, 1001, dtype=np.float32)
    out = dsp.soft_clip(x)
    under = np.abs(x) <= 0.9
    assert np.all(out[under] == x[under])
    assert np.max(np.abs(out)) <= 0.95 and abs(out[550]) < 0.95
    assert np.all(np.diff(out) >= 0)


def test_saturate_is_gentle_when_quiet():
    quiet = sine(440, 0.1, 0.01)
    assert np.allclose(dsp.saturate(quiet, 6), quiet, atol=1e-5)
    assert np.max(np.abs(dsp.saturate(sine(440, 0.1, 5.0)))) <= 1.0


def test_mid_side_round_trip_and_width():
    rng = np.random.default_rng(1)
    stereo = rng.standard_normal((1000, 2)).astype(np.float32)
    assert np.allclose(dsp.left_right(*dsp.mid_side(stereo)), stereo, atol=1e-6)
    mono = np.repeat(rng.standard_normal((1000, 1)), 2, axis=1).astype(np.float32)
    assert np.allclose(dsp.width(mono, 1.0, 2.0), mono, atol=1e-6)
    narrowed = dsp.width(stereo, 1.0, 0.0)
    assert np.allclose(narrowed[:, 0], narrowed[:, 1])


def test_impulse_is_seeded_with_unit_energy():
    a = dsp.impulse(RATE, *dsp.ROOM, seed=3)
    assert np.allclose(a, dsp.impulse(RATE, *dsp.ROOM, seed=3))
    assert not np.allclose(a, dsp.impulse(RATE, *dsp.ROOM, seed=4))
    assert np.allclose((a.astype(np.float64) ** 2).sum(axis=0), 1, rtol=1e-4)
    assert len(a) == int(dsp.ROOM[0] * RATE)


def test_reverb_is_wet_and_trails():
    click = np.zeros((RATE, 2), np.float32)
    click[1000] = 1
    wet = dsp.reverb(click, RATE, dsp.HALL)
    assert wet.shape == click.shape
    assert np.max(np.abs(wet[:1000])) < 1e-6
    assert rms(wet[1000 + RATE // 4:1000 + RATE // 2]) > 0
    assert dsp.reverb(click[:, 0], RATE).ndim == 1
