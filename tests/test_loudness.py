import math
import re
import subprocess

import numpy as np
import pytest

from pcmusic import audio, loudness

from conftest import needs_ffmpeg

RATE = 48_000


def sine(freq, seconds, dbfs, rate=RATE, phase=0.0):
    t = np.arange(int(seconds * rate)) / rate
    wave = 10 ** (dbfs / 20) * np.sin(2 * np.pi * freq * t + phase)
    return np.stack([wave, wave], axis=1)


def test_a_1k_sine_reads_its_level():
    # EBU Tech 3341's first case: a stereo 1 kHz sine at -23 dBFS reads -23 LUFS
    tone = sine(1000, 20, -23)
    assert loudness.integrated(tone, RATE) == pytest.approx(-23, abs=0.1)
    assert loudness.momentary(tone, RATE)[50] == pytest.approx(-23, abs=0.1)
    assert loudness.short_term(tone, RATE)[50] == pytest.approx(-23, abs=0.1)
    assert loudness.integrated(sine(1000, 20, -23, rate=44_100), 44_100) == pytest.approx(-23, abs=0.1)


def test_the_gates_leave_out_silence_and_quiet_passages():
    # A stretch 30 dB down falls under the relative gate and leaves the level alone
    tone = np.r_[sine(1000, 10, -20), np.zeros((RATE * 10, 2)), sine(1000, 10, -50)]
    assert loudness.integrated(tone, RATE) == pytest.approx(-20, abs=0.1)
    assert loudness.integrated(np.zeros((RATE, 2)), RATE) == -math.inf


def test_loudness_range_is_the_spread_of_short_term_loudness():
    # EBU Tech 3342: 20 s at -20 dBFS, then 20 s at -30, is a range of 10 LU
    tone = np.r_[sine(1000, 20, -20), sine(1000, 20, -30)]
    assert loudness.loudness_range(tone, RATE) == pytest.approx(10, abs=1)
    assert loudness.loudness_range(sine(1000, 20, -20), RATE) == pytest.approx(0, abs=0.1)


def test_true_peak_finds_the_peak_between_samples():
    # A quarter of the sample rate, a quarter cycle out, lands every sample 3 dB under the peak
    tone = sine(RATE / 4, 1, 0, phase=np.pi / 4)
    assert loudness.sample_peak(tone) == pytest.approx(-3.01, abs=0.01)
    assert loudness.true_peak(tone, RATE) == pytest.approx(0, abs=0.2)


def test_gain_stops_a_boost_at_the_ceiling():
    quiet = loudness.Loudness(-20.0, 8.0, -4.0, -4.5)
    assert quiet.gain() == pytest.approx(4.0)
    assert quiet.gain(-14) == pytest.approx(4.0)
    assert loudness.Loudness(-8.0, 5.0, 0.5, 0.3).gain() == pytest.approx(-8.0)
    assert loudness.Loudness(-math.inf, 0, -math.inf, -math.inf).gain() == 0.0
    assert loudness.Loudness(-math.inf, 0, -math.inf, -math.inf).to_dict()["integrated"] is None


@needs_ffmpeg
def test_it_reads_as_ffmpeg_does(tmp_path):
    rng = np.random.default_rng(1)
    # Noise that swells and falls, with a quiet stretch, at 44.1 kHz
    rate = 44_100
    envelope = np.repeat(rng.uniform(0.02, 0.5, 30), rate)
    noise = rng.normal(0, 1, (len(envelope), 2)) * envelope[:, None] * 0.3
    path = tmp_path / "noise.wav"
    audio.write(path, noise, rate)
    # FFmpeg prints its summary to stderr, which ffmpeg.run keeps only on failure
    done = subprocess.run([audio.ff.find_ffmpeg(), "-nostats", "-hide_banner", "-i", str(path), "-af",
                           "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    summary = done.stderr[done.stderr.rindex("Summary"):]
    want_i = float(re.search(r"I:\s+(-?[\d.]+) LUFS", summary).group(1))
    want_lra = float(re.search(r"LRA:\s+(-?[\d.]+) LU", summary).group(1))
    want_tp = float(re.search(r"True peak:\s+Peak:\s+(-?[\d.]+) dBFS", summary).group(1))
    measured = loudness.measure(noise, rate)
    assert measured.integrated == pytest.approx(want_i, abs=0.1)
    assert measured.range == pytest.approx(want_lra, abs=0.2)
    assert measured.true_peak == pytest.approx(want_tp, abs=0.2)
