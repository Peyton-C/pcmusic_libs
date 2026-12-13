import shutil

import numpy as np
import pytest

from pcmusic import drums, sampler
from pcmusic.grid import Grid
from pcmusic.midi import Note
from test_drums import GRID, RATE, kick, snare, stem


def test_cut():
    audio = stem([(kick(), 1.0)])
    at = GRID.time_at(1.0)
    shot = sampler.cut(audio, RATE, at, 0.2)
    assert shot.audio.shape == (int(0.2 * RATE), 2)
    assert shot.at == at and shot.rate == RATE and shot.pitch is None
    assert shot.audio[0, 0] == 0.0 and abs(shot.audio[-1, 0]) < 1e-6
    assert -8 < shot.level < 0
    # Past the end is silence, and a mono source comes back with one channel
    tail = sampler.cut(audio[:, 0], RATE, len(audio) / RATE - 0.05, 0.2)
    assert tail.audio.shape == (int(0.2 * RATE), 1)
    assert not tail.audio[int(0.05 * RATE) + 1:].any()


def test_harvest_keeps_clean_hits():
    # Kicks on every beat, louder on even beats, and a snare on beat 3 only
    levels = [0.8 if b % 2 == 0 else 0.3 for b in range(8)]
    audio = stem([(kick(l), b) for b, l in enumerate(levels)] + [(snare(), 3)])
    lanes = drums.split(audio, RATE)
    kicks = drums.hits(lanes["kick"], RATE, GRID, lane="kick", timing=audio)
    snares = [drums.Hit("snare", 3.0, -6.0)]
    inst = sampler.harvest(audio, RATE, GRID, kicks, others=snares, layers=2, robins=2)
    assert len(inst.shots) == 4
    beats = sorted(round(GRID.beat_at(s.at)) for s in inst.shots)
    assert 3 not in beats
    loud = [s.level for s in inst.shots]
    assert max(loud) - min(loud) == pytest.approx(20 * np.log10(0.8 / 0.3), abs=1.0)
    # Each cut runs to the next hit, a beat, and no further than `longest`
    assert all(len(s.audio) <= int(0.5 * RATE) + 1 for s in inst.shots)
    short = sampler.harvest(audio, RATE, GRID, kicks, others=snares, longest=0.1)
    assert all(len(s.audio) == int(round(0.1 * RATE)) for s in short.shots)
    with pytest.raises(ValueError):
        sampler.harvest(audio, RATE, GRID, [])


def _shot(level_db: float, pitch=None) -> sampler.Shot:
    audio = np.full((100, 2), 10 ** (level_db / 20), np.float32)
    return sampler.Shot(audio, RATE, level_db, pitch)


def test_pick_by_velocity_in_turn():
    loud_a, loud_b, soft = _shot(-3.0), _shot(-3.5), _shot(-20.0)
    inst = sampler.Instrument([loud_a, soft, loud_b])
    picks = [inst.pick(127)[0] for _ in range(4)]
    assert picks == [loud_a, loud_b, loud_a, loud_b]
    shot, gain, shift = inst.pick(int(np.interp(-17, [-30, 0], [40, 127])))
    assert shot is soft and shift == 0
    assert shot.level + gain == pytest.approx(-3.0 - 17, abs=0.5)
    with pytest.raises(ValueError):
        sampler.Instrument([]).pick()


def test_pick_by_pitch():
    c, e = _shot(-6.0, 36), _shot(-6.0, 40)
    inst = sampler.Instrument([c, e])
    assert inst.pick(127, 37)[0] is c and inst.pick(127, 37)[2] == 1
    assert inst.pick(127, 39)[0] is e and inst.pick(127, 39)[2] == -1
    with pytest.raises(ValueError):
        inst.pick(127, 44)


def test_play_hits_on_another_grid():
    shot = sampler.cut(stem([(kick(), 0.0)]), RATE, GRID.time_at(0.0), 0.3)
    other = Grid(140.0, 0.0)
    hits = [drums.Hit("kick", b, -6.0, 127 if b % 2 == 0 else 70) for b in (4.0, 5.0, 6.0, 7.5)]
    hits.append(drums.Hit("cowbell", 5.5, -6.0))
    out = sampler.play({"kick": sampler.Instrument([shot])}, hits, other, RATE, start=4.0)
    assert out.shape[1] == 2
    assert len(out) == int(round((other.time_at(7.5) - other.time_at(4.0)) * RATE)) + len(shot.audio)
    found = drums.hits(out, RATE, Grid(140.0, 0.0))
    assert np.allclose([h.beat for h in found], [0.0, 1.0, 2.0, 3.5], atol=0.01)
    assert found[0].level - found[1].level == pytest.approx(30 - np.interp(70, [40, 127], [0, 30]), abs=1.0)
    bounded = sampler.play(sampler.Instrument([shot]), hits[:4], other, RATE, start=4.0, end=6.0)
    assert len(bounded) == int(round(60 / 140 * 2 * RATE))


def test_play_notes_gated():
    long = sampler.cut(stem([(kick(seconds=1.0), 0.0)]), RATE, GRID.time_at(0.0), 1.0, pitch=36)
    out = sampler.play(sampler.Instrument([long]), [Note(0.0, 0.5, 36)], GRID, RATE)
    assert len(out) == int(round(0.25 * RATE))
    with pytest.raises(ValueError):
        sampler.play(sampler.Instrument([long]), [Note(0.0, 0.5, 36)], GRID, 48_000)


@pytest.mark.skipif(not shutil.which("rubberband") or not shutil.which("ffmpeg"), reason="needs rubberband")
def test_play_shifts_pitch():
    t = np.arange(int(0.4 * RATE)) / RATE
    tone = (0.5 * np.sin(2 * np.pi * 110.0 * t) * np.exp(-t / 0.2)).astype(np.float32)
    shot = sampler.cut(tone, RATE, 0.0, 0.4, pitch=45)   # A2
    out = sampler.play(sampler.Instrument([shot]), [Note(0.0, 0.8, 47)], GRID, RATE)[:, 0]
    spectrum = np.abs(np.fft.rfft(out * np.hanning(len(out)), n=1 << 16))
    peak = np.fft.rfftfreq(1 << 16, 1 / RATE)[np.argmax(spectrum)]
    assert peak == pytest.approx(110.0 * 2 ** (2 / 12), rel=0.02)


def test_choke():
    shot = sampler.cut(stem([(kick(), 0.0)]), RATE, GRID.time_at(0.0), 0.3)
    hits = [drums.Hit("kick", 0.0, -6.0, 127), drums.Hit("kick", 0.25, -6.0, 127)]
    choked = sampler.play(sampler.Instrument([shot]), hits, GRID, RATE)
    ringing = sampler.play(sampler.Instrument([shot]), hits, GRID, RATE, choke=False)
    second = int(round(0.125 * RATE))
    assert np.allclose(choked[second:], shot.audio[:len(choked) - second], atol=1e-6)
    assert not np.allclose(ringing[second:], shot.audio[:len(ringing) - second], atol=1e-3)


def _peak_hz(audio) -> float:
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio)), n=1 << 17))
    return np.fft.rfftfreq(1 << 17, 1 / RATE)[np.argmax(spectrum)]


def test_resample_plays_a_wide_range():
    t = np.arange(int(0.4 * RATE)) / RATE
    tone = (0.5 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)
    shot = sampler.cut(tone, RATE, 0.0, 0.4, pitch=45)
    inst = sampler.Instrument([shot], resample=True)
    for pitch in (40, 59):
        out = sampler.play(inst, [Note(0.0, 4.0, pitch)], GRID, RATE)[:, 0]
        assert _peak_hz(out) == pytest.approx(110.0 * 2 ** ((pitch - 45) / 12), rel=0.01)
        # Higher is shorter, as on a hardware sampler
        assert len(out) == pytest.approx(len(tone) / 2 ** ((pitch - 45) / 12), abs=1)
    with pytest.raises(ValueError):
        sampler.play(inst, [Note(0.0, 1.0, 45 + 25)], GRID, RATE)
    # A shot between notes is tuned by its fractional pitch
    flat = sampler.Instrument([sampler.cut(tone, RATE, 0.0, 0.4, pitch=44.5)], resample=True)
    out = sampler.play(flat, [Note(0.0, 4.0, 45)], GRID, RATE)[:, 0]
    assert _peak_hz(out) == pytest.approx(110.0 * 2 ** (0.5 / 12), rel=0.005)


def test_gains_and_pans():
    shot = sampler.cut(stem([(kick(), 0.0)]), RATE, GRID.time_at(0.0), 0.2)
    inst = sampler.Instrument([shot])
    hits = [drums.Hit("kick", b, -6.0, 127) for b in (0.0, 1.0, 2.0)]
    out = sampler.play(inst, hits, GRID, RATE, gains=[0, -6, 0], pans=[0, 0, -1])
    parts = [out[int(round(GRID.time_at(b) * RATE)) - int(round(GRID.time_at(0) * RATE)):][:len(shot.audio)]
             for b in (0.0, 1.0, 2.0)]
    assert np.allclose(parts[1], parts[0] * 10 ** (-6 / 20), atol=1e-6)
    assert np.allclose(parts[2][:, 0], parts[0][:, 0], atol=1e-6) and not parts[2][:, 1].any()
    # A mono shot comes out stereo once it is panned
    mono = sampler.Instrument([sampler.cut(stem([(kick(), 0.0)])[:, 0], RATE, GRID.time_at(0.0), 0.2)])
    assert sampler.play(mono, hits[:1], GRID, RATE, pans=[0.5]).shape[1] == 2
    with pytest.raises(ValueError):
        sampler.play(inst, hits, GRID, RATE, pans=[0])
    with pytest.raises(ValueError):
        sampler.play(inst, hits[:1], GRID, RATE, pans=[2])


def test_find_one_of_each_sound():
    # Four kicks and three snares, the second kick the loudest
    audio = stem([(kick(0.8 if b == 2 else 0.5), b) for b in (0, 2, 4, 6)] + [(snare(), b) for b in (1, 3, 5)])
    found = sampler.find(audio, RATE, GRID)
    assert len(found) == 2
    low = max(found, key=lambda f: f.bands[0])
    high = max(found, key=lambda f: f.bands[2])
    assert low is not high
    # At the attack or a hair before it, never after, where it would lose the click
    assert 0 <= GRID.time_at(2) - low.at <= 0.004
    assert low.length == pytest.approx(0.5, abs=0.005) and low.clear is None
    assert min(abs(GRID.time_at(b) - high.at) for b in (1, 3, 5)) <= 0.004
    assert len(sampler.find(audio, RATE, GRID, alike=0, count=None)) == 7
    assert all(GRID.time_at(4) - 0.01 <= f.at < GRID.time_at(6) for f in sampler.find(audio, RATE, GRID, start=4, end=6))
    assert sampler.find(np.zeros((RATE, 2), np.float32), RATE, GRID) == []


def test_find_prefers_the_cut_nothing_plays_over():
    audio = stem([(kick(), b) for b in (0, 2, 4)])
    others = np.zeros_like(audio)
    others[:int(GRID.time_at(3.5) * RATE)] = 0.2
    best = sampler.find(audio, RATE, GRID, others=others)[0]
    assert best.at == pytest.approx(GRID.time_at(4), abs=0.004) and best.clear > 60


def test_find_reads_a_held_pitch():
    t = np.arange(int(0.45 * RATE)) / RATE
    tone = 0.5 * np.sin(2 * np.pi * 440 * 2 ** ((37.6 - 69) / 12) * t) * np.exp(-t / 0.5)
    assert sampler.find(stem([(tone, 0)]), RATE, GRID)[0].pitch == pytest.approx(37.6, abs=0.1)
    assert sampler.find(stem([(snare(), 0)]), RATE, GRID)[0].pitch is None
