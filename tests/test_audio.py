import numpy as np
import pytest

from conftest import RATE, needs_ffmpeg, tone
from pcmusic import audio
from pcmusic.ffmpeg import FFmpegError

pytestmark = needs_ffmpeg


def test_float_wav_round_trips_exactly(tmp_path):
    original = tone(440).astype(np.float32)
    path = audio.write(tmp_path / "a.wav", original, RATE)
    back = audio.read(path, rate=RATE)
    assert back.dtype == np.float32 and back.shape == original.shape
    assert np.array_equal(back, original)
    back[0, 0] = 1.0  # writable


def test_a_master_is_24_bit(tmp_path):
    path = audio.write(tmp_path / "m.wav", tone(440), RATE, codec="pcm_s24le")
    assert np.abs(audio.read(path, rate=RATE) - tone(440)).max() < 1e-6
    [stream] = audio.streams(path)
    assert stream == {"rate": RATE, "channels": 2, "duration": pytest.approx(1.0)}


def test_mono_is_one_column_and_resampling_keeps_the_length(tmp_path):
    path = audio.write(tmp_path / "mono.wav", tone(440)[:, 0], RATE)
    assert audio.streams(path)[0]["channels"] == 1
    mono = audio.read(path, rate=RATE, channels=1)
    assert mono.shape == (RATE, 1)
    # Mono read as stereo comes back duplicated
    stereo = audio.read(path, rate=RATE)
    assert np.array_equal(stereo[:, 0], stereo[:, 1])
    assert abs(len(audio.read(path, rate=22_050)) - 22_050) <= 32


def test_other_containers_take_their_own_codec(tmp_path):
    path = audio.write(tmp_path / "listen.m4a", tone(440), RATE, args=["-b:a", "192k"])
    assert len(audio.read(path, rate=RATE)) >= RATE


def test_failures_carry_ffmpegs_words(tmp_path):
    with pytest.raises(FFmpegError, match="No such file"):
        audio.read(tmp_path / "missing.wav")
    with pytest.raises(ValueError):
        audio.write(tmp_path / "bad.wav", np.zeros((2, 2, 2)), RATE)
