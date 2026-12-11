import numpy as np
import pytest

from pcmusic import loudness, master
from conftest import needs_ffmpeg

RATE = 44_100
SECONDS = 12

pytestmark = needs_ffmpeg


def song():
    """Drums, bass and pads, loud enough that the limiter works."""
    rng = np.random.default_rng(0)
    t = np.arange(SECONDS * RATE) / RATE
    drums = np.zeros(SECONDS * RATE)
    for beat in np.arange(0, SECONDS, 0.5):
        start, n = int(beat * RATE), int(0.12 * RATE)
        drums[start:start + n] += 0.7 * np.sin(2 * np.pi * 60 * t[:n]) * np.exp(-t[:n] / 0.04)
    drums += np.where((t % 0.25) < 0.02, rng.standard_normal(len(t)) * 0.15, 0)
    bass = 0.2 * np.sin(2 * np.pi * 55 * t)
    pads = 0.05 * sum(np.sin(2 * np.pi * f * t + i) for i, f in enumerate((220, 277, 330)))
    stems = {"Drums": drums, "Bass": bass, "Other": pads, "Vocals": 0.08 * np.sin(2 * np.pi * 440 * t) * (t % 2 < 1)}
    return {name: np.stack([a, a * 0.95], axis=1).astype(np.float32) for name, a in stems.items()}


def test_filters():
    chain = master.filters(master.Settings(), 48_000)
    assert chain.startswith("acompressor=threshold=-12.0dB:ratio=1.7")
    assert "aresample=176400,alimiter" in chain and chain.endswith("aresample=48000")


@pytest.mark.parametrize("target", [-10.2, -8.7])
def test_master_meets_its_target_under_the_ceiling(target):
    mix = np.sum(list(song().values()), axis=0)
    out, measured = master.master(mix, RATE, target=target)
    assert out.shape == mix.shape
    assert measured.integrated == pytest.approx(target, abs=0.1)
    assert measured.true_peak <= -1.0 + 0.05
    assert loudness.measure(out, RATE).integrated == pytest.approx(measured.integrated, abs=0.01)


def test_master_without_a_target_only_runs_the_chain():
    mix = np.sum(list(song().values()), axis=0) * 0.3
    out, measured = master.master(mix, RATE)
    assert measured.true_peak <= -1.0 + 0.05
    assert out.shape == mix.shape


def test_locked_stems_sum_to_the_master():
    stems = song()
    out, _ = master.master(np.sum(list(stems.values()), axis=0), RATE, target=-9.5)
    locked, report = master.lock_stems(stems, out, RATE)
    assert set(locked) == set(stems)
    assert report["remaining_lag"] == 0
    assert abs(report["difference"]) <= 0.1
    assert report["nominal_db"] > 0


def test_lock_stems_finds_a_lag():
    stems = song()
    mix = np.sum(list(stems.values()), axis=0)
    late = np.zeros_like(mix)
    late[220:] = mix[:-220]
    locked, report = master.lock_stems(stems, late, RATE)
    assert report["lag_samples"] == 220 and report["remaining_lag"] == 0
    assert report["nominal_db"] == pytest.approx(0, abs=0.05)
