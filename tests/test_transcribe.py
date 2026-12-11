import numpy as np
import pytest

from pcmusic import transcribe
from pcmusic.grid import Grid
from pcmusic.midi import Note

RATE = 44_100
GRID = Grid(133.0, 0.5)
LEAD = [Note(0, 1, 78, 108), Note(1, 2.5, 75, 102), Note(3.5, 0.5, 78, 110), Note(4, 2.25, 75, 102),
        Note(6.25, 0.5, 80, 112), Note(6.75, 1.25, 75, 100)]
PAD = [Note(0, 8, 52, 90), Note(0, 8, 59, 90), Note(0, 8, 64, 90)]


def synth(notes, seconds, level=0.2, decay=None):
    """Saw-like tones, seven harmonics, with short fades, dying away over `decay` seconds
    when given, as a plucked note does."""
    out = np.zeros(int(seconds * RATE))
    for n in notes:
        a, b = int(GRID.time_at(n.start) * RATE), int(GRID.time_at(n.end) * RATE)
        t = np.arange(b - a) / RATE
        f = 440 * 2 ** ((n.pitch - 69) / 12)
        tone = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 8))
        fade = np.minimum(1, t / 0.005) * np.minimum(1, (b - a - np.arange(b - a)) / RATE / 0.01)
        if decay:
            fade = fade * np.exp(-t / decay)
        out[a:b] += level * tone * fade * n.velocity / 127
    return out


def shifted(notes, beats):
    return [Note(n.start + beats, n.length, n.pitch, n.velocity) for n in notes]


@pytest.fixture(scope="module")
def chorus():
    """Eight bars of pad, the lead joining for the second four, as Housewife's choruses go."""
    seconds = GRID.time_at(40) + 1
    bed = synth(shifted(PAD, 0) + shifted(PAD, 16), seconds, 0.2)
    return np.stack([bed + synth(shifted(LEAD, 16), seconds)] * 2, axis=1), np.stack([bed] * 2, axis=1)


def found(notes, at=16):
    return [(n.start - at, n.length, n.pitch) for n in notes]


def test_a_lead_is_read_note_for_note(chorus):
    mix, _ = chorus
    notes = transcribe.notes(mix, RATE, GRID, 16, 24, low=70, high=84)
    assert found(notes) == [(0, 1, 78), (1, 2.5, 75), (3.5, 0.5, 78), (4, 2.25, 75), (6.25, 0.5, 80), (6.75, 1.25, 75)]
    assert all(40 <= n.velocity <= 127 for n in notes)


def test_a_repeat_without_the_part_takes_the_rest_away(chorus):
    mix, bed = chorus
    # Over the pad's own range, the pad drowns the lead, until the repeat before is subtracted
    wide = dict(low=48, high=84)
    plain = transcribe.notes(mix, RATE, GRID, 16, 24, **wide)
    assert {n.pitch for n in plain} & {52, 59, 64}
    for kwargs in ({"before": 16}, {"reference": bed}):
        assert found(transcribe.notes(mix, RATE, GRID, 16, 24, **wide, **kwargs))[:2] == [(0, 1, 78), (1, 2.5, 75)]


def test_chords_with_more_voices(chorus):
    _, bed = chorus
    notes = transcribe.notes(bed, RATE, GRID, 0, 8, low=48, high=72, voices=3)
    assert [(n.start, n.length, n.pitch) for n in notes] == [(0, 8, 52), (0, 8, 59), (0, 8, 64)]


def test_a_struck_again_note_is_two_notes():
    seconds = GRID.time_at(8) + 1
    # A pluck dying away, struck again a beat later
    hits = synth([Note(0, 1, 69), Note(1, 1, 69)], seconds, decay=0.12)
    notes = transcribe.notes(np.stack([hits] * 2, axis=1), RATE, GRID, 0, 2, low=60, high=80, threshold=-24)
    assert [n.start for n in notes] == [0, 1]
    # A gap of a step parts two notes whatever their level
    gapped = synth([Note(0, 0.5, 69), Note(1, 1, 69)], seconds)
    notes = transcribe.notes(np.stack([gapped] * 2, axis=1), RATE, GRID, 0, 2, low=60, high=80)
    assert [(n.start, n.length) for n in notes] == [(0, 0.5), (1, 1)]


def test_silence_is_no_notes():
    assert transcribe.notes(np.zeros((RATE * 4, 2)), RATE, GRID, 0, 4) == []


def test_a_repeated_hook_is_read_from_every_repeat():
    """Each repeat gets the notes read from all of them averaged."""
    seconds = GRID.time_at(24) + 1
    rng = np.random.default_rng(3)
    hook = synth(LEAD + shifted(LEAD, 8), seconds)
    noisy = hook + rng.standard_normal(len(hook)) * 0.08
    notes = transcribe.notes(np.stack([noisy] * 2, axis=1), RATE, GRID, 0, 16, low=70, high=84, period=8)
    first = [(n.start, n.length, n.pitch) for n in notes if n.start < 8]
    assert first == [(0, 1, 78), (1, 2.5, 75), (3.5, 0.5, 78), (4, 2.25, 75), (6.25, 0.5, 80), (6.75, 1.25, 75)]
    assert [(n.start - 8, n.length, n.pitch) for n in notes if n.start >= 8] == first
    with pytest.raises(ValueError):
        transcribe.notes(np.stack([noisy] * 2, axis=1), RATE, GRID, 0, 12, period=8)


def test_a_blip_between_matching_steps_is_smoothed():
    seconds = GRID.time_at(8) + 1
    # A held note with one sixteenth of a louder neighbour in the middle
    held = synth([Note(0, 4, 75)], seconds) + synth([Note(2, 0.25, 76)], seconds, level=0.4)
    notes = transcribe.notes(np.stack([held] * 2, axis=1), RATE, GRID, 0, 4, low=70, high=84, reattack=None)
    assert [(n.start, n.length, n.pitch) for n in notes] == [(0, 4, 75)]
