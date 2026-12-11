import numpy as np
import pytest

from pcmusic import harmony
from pcmusic.key import parse_key

RATE = harmony.RATE


def note(midi, seconds, cents=0.0):
    """A tone with a few harmonics, as an instrument has."""
    t = np.arange(int(seconds * RATE)) / RATE
    f = 440 * 2 ** ((midi - 69 + cents / 100) / 12)
    return sum(0.5 / k * np.sin(2 * np.pi * k * f * t) for k in (1, 2, 3))


def chord(midis, seconds, cents=0.0):
    return sum(note(m, seconds, cents) for m in midis) / len(midis)


def test_tuning_reads_how_far_from_a440():
    assert harmony.tuning(chord([57, 61, 64], 4)) == pytest.approx(0, abs=0.03)
    assert harmony.tuning(chord([57, 61, 64], 4, cents=30)) == pytest.approx(0.3, abs=0.03)


def test_chroma_folds_a_chord_onto_its_notes():
    profile = harmony.chroma(chord([57, 61, 64], 4)).sum(axis=0)
    assert set(np.argsort(profile)[-3:]) == {9, 1, 4}
    # Thirty cents sharp is still A major once tuned
    sharp = harmony.chroma(chord([57, 61, 64], 4, cents=30)).sum(axis=0)
    assert set(np.argsort(sharp)[-3:]) == {9, 1, 4}


def progression(tonic, minor):
    third = 3 if minor else 4
    sixth = 8 if minor else 9
    # i iv v i, or I IV V I, with the bass under each
    chords = [[0, third, 7], [5, sixth, 12], [7, 11 if not minor else 10, 14], [0, third, 7]]
    return np.concatenate([chord([tonic + 48] + [tonic + 60 + n for n in c], 2) for c in chords] * 3)


@pytest.mark.parametrize("name", ["C", "Am", "Eb", "F#m", "Bb", "Gm"])
def test_a_progression_gives_its_key(name):
    key = parse_key(name)
    found = harmony.detect_key(progression(key.pitch, key.minor))
    assert found.key == key
    assert found.ranking[0] == (found.key, found.score) and found.margin > 0
    assert found.profile.shape == (12,)


def test_silence_has_no_key():
    with pytest.raises(ValueError):
        harmony.detect_key(np.zeros(RATE * 2))


def test_pitch_follows_a_voice_and_skips_silence():
    melody = np.concatenate([note(57, 1), np.zeros(RATE // 2), note(64, 1)])
    f = harmony.pitch(melody)
    hop = harmony.YIN_HOP / RATE
    assert np.nanmedian(f[: int(0.9 / hop)]) == pytest.approx(220, rel=0.005)
    assert np.isnan(f[int(1.15 / hop):int(1.4 / hop)]).all()
    assert np.nanmedian(f[int(1.6 / hop):]) == pytest.approx(329.63, rel=0.005)
    assert harmony.pitch(np.zeros(100)).size == 0


def test_in_scale_finds_the_shift_that_puts_a_part_in_key():
    # A melody on C major's notes is wholly in C, and two semitones up is wholly in D
    notes = [60, 62, 64, 65, 67, 69, 71]
    classes = harmony.pitch_classes(harmony.pitch(np.concatenate([note(n, 0.5) for n in notes])))
    assert harmony.in_scale(classes, parse_key("C"))[0] == pytest.approx(1, abs=0.02)
    table = harmony.in_scale(classes, parse_key("D"))
    assert max(table, key=table.get) == 2 and table[2] == pytest.approx(1, abs=0.02)
    assert harmony.scale(parse_key("Am")) == harmony.scale(parse_key("C"))
