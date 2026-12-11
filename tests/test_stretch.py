import shutil

import numpy as np
import pytest

from pcmusic import stretch
from conftest import needs_ffmpeg

RATE = 44_100

needs_rubberband = pytest.mark.skipif(not shutil.which("rubberband"), reason="needs rubberband")
pytestmark = [needs_ffmpeg, needs_rubberband]


def clicks(seconds=4.0, every=0.5):
    out = np.zeros((int(seconds * RATE), 2), np.float32)
    for i in range(int(seconds / every)):
        start = int(i * every * RATE)
        out[start:start + 200] = 0.8 * np.exp(-np.arange(200) / 40)[:, None]
    return out


def tone(freq, seconds=2.0):
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def peak_freq(audio):
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    return np.argmax(spectrum) * RATE / len(audio)


@pytest.mark.parametrize("ratio", [0.8, 1.25])
def test_stretch_length_and_timing(ratio):
    source = clicks()
    out = stretch.stretch(source, RATE, ratio=ratio)
    assert out.shape == (round(len(source) * ratio), 2)
    # Each click lands at its stretched time
    env = np.abs(out[:, 0])
    for i in range(1, 7):
        at = int(i * 0.5 * ratio * RATE)
        found = at - 400 + int(np.argmax(env[at - 400:at + 400]))
        assert abs(found - at) / RATE < 0.005


def test_pitch_shift():
    out = stretch.stretch(tone(440), RATE, semitones=2)
    assert out.ndim == 1
    assert peak_freq(out[RATE // 2:-RATE // 2]) == pytest.approx(440 * 2 ** (2 / 12), rel=0.01)


def test_level_is_kept():
    source = tone(440) * 1.6
    out = stretch.stretch(source, RATE, ratio=1.1)
    mid = slice(RATE // 2, -RATE // 2)
    assert np.sqrt(np.mean(out[mid] ** 2)) == pytest.approx(np.sqrt(np.mean(source[mid] ** 2)), rel=0.05)


def test_unity_skips_rubberband():
    source = tone(440, 0.1)
    out = stretch.stretch(source, RATE, rubberband="/nonexistent")
    assert np.array_equal(out, source) and out is not source


def test_cache(tmp_path, monkeypatch):
    source = tone(440, 0.5)
    first = stretch.stretch(source, RATE, ratio=1.2, cache=str(tmp_path))
    assert len(list(tmp_path.glob("*.npy"))) == 1

    def fail(*args, **kwargs):
        raise AssertionError("rubberband ran again")
    monkeypatch.setattr(stretch.subprocess, "run", fail)
    assert np.array_equal(stretch.stretch(source, RATE, ratio=1.2, cache=str(tmp_path)), first)


def test_to_tempo():
    out = stretch.to_tempo(clicks(1.0), RATE, 120, 100)
    assert len(out) == round(RATE * 1.2)


def test_bad_ratio():
    with pytest.raises(ValueError):
        stretch.stretch(tone(440, 0.1), RATE, ratio=0)
