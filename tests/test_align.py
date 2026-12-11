import numpy as np
import pytest

from pcmusic import align

RATE = 44100
SECONDS = 40
OFFSET = 5000
SWAPPED = (20.0, 20.4)
PART_GAIN = 1.25


def _word(rng, pitch, length):
    """A burst with a few harmonics and a little noise, shaped like a sung word."""
    t = np.arange(length) / RATE
    tone = sum(np.sin(2 * np.pi * pitch * n * t) / n for n in range(1, 6))
    return (0.2 * tone + 0.01 * rng.standard_normal(length)) * np.hanning(length)


def _vocal(swap: bool):
    """Forty seconds of words, one every half second, optionally with one swapped."""
    rng = np.random.default_rng(7)
    out = np.zeros(SECONDS * RATE)
    for index in range(SECONDS * 2):
        start, length = int(index * 0.5 * RATE), int(0.4 * RATE)
        pitch = 180 + 40 * (index * 7 % 11)
        word = _word(rng, pitch, length)
        if swap and SWAPPED[0] <= index * 0.5 < SWAPPED[1]:
            word = _word(rng, 1900, length)
        out[start:start + length] = word
    return np.stack([out, out], axis=1).astype(np.float32)


@pytest.fixture(scope="module")
def clean():
    return _vocal(swap=False)


@pytest.fixture(scope="module")
def donor():
    """The other version: one word different, quieter, and starting later."""
    late = np.zeros((OFFSET, 2), dtype=np.float32)
    return np.concatenate([late, _vocal(swap=True) * 0.8])


def _backing():
    """Forty seconds with nobody singing: a bass note, a kick on the beat and noise that
    never repeats, so there is only one offset it lines up at."""
    rng = np.random.default_rng(3)
    t = np.arange(SECONDS * RATE) / RATE
    beat = np.exp(-((t % 0.5) * 12))
    out = 0.15 * np.sin(2 * np.pi * 50 * t) * beat + 0.05 * rng.standard_normal(len(t)) * beat
    return np.stack([out, out], axis=1).astype(np.float32)


@pytest.fixture(scope="module")
def backing():
    return _backing()


def test_the_offset_is_found_to_the_sample(clean, donor):
    assert align.find_offset(clean, donor, RATE) == OFFSET
    assert align.find_offset(clean[:, 0], donor[:, 0], RATE) == OFFSET


def test_a_version_that_starts_early_has_a_negative_offset(clean, donor):
    assert align.find_offset(donor, clean, RATE) == -OFFSET


def test_a_different_recording_is_refused(clean):
    other = np.random.default_rng(1).standard_normal(clean.shape).astype(np.float32) * 0.1
    with pytest.raises(ValueError, match="do not line up"):
        align.find_offset(clean, other, RATE)


def test_a_version_at_another_speed_is_refused(clean):
    stretched = np.interp(np.arange(0, len(clean), 1.0005), np.arange(len(clean)), clean[:, 0])
    stretched = np.stack([stretched, stretched], axis=1).astype(np.float32)
    with pytest.raises(ValueError, match="drift apart|do not line up"):
        align.find_offset(clean, stretched, RATE)


def test_placing_lines_a_version_up(clean, donor):
    placed = align.place(donor, OFFSET, len(clean))
    assert placed.shape == clean.shape
    assert np.abs(placed[: int(SWAPPED[0] * RATE)] - clean[: int(SWAPPED[0] * RATE)] * 0.8).max() < 1e-6
    early = align.place(clean[:, 0], -100, 1000)
    assert (early[:100] == 0).all() and (early[100:] == clean[:900, 0]).all()


def test_an_extended_edit_lines_up_at_two_offsets():
    # Low noise that never repeats, since the words and kicks above repeat every few seconds
    noise = np.random.default_rng(5).standard_normal(SECONDS * RATE)
    song = np.convolve(noise, np.ones(32) / 32, "same").astype(np.float32)[:, None].repeat(2, axis=1)
    # The first 20 s, then the same 20 s again a second later, as a repeated section
    half = 20 * RATE
    extended = np.concatenate([song[:half], np.zeros((RATE, 2), np.float32), song[:half]])
    assert align.candidate_offsets(song, extended, RATE) == [0, half + RATE]
    assert align.candidate_offsets(song[: RATE], extended, RATE) == []


def test_start_at_puts_a_moment_on_a_sample():
    audio = np.arange(1000, dtype=np.float32)
    trimmed = align.start_at(audio, 100, 2.0)
    assert trimmed[0] == 200 and len(trimmed) == 800
    padded = align.start_at(audio, 100, 0.5, lead=1.0)
    assert (padded[:50] == 0).all() and padded[100] == 50 and len(padded) == 1050


def test_the_gain_a_part_sits_at_is_found(clean, backing):
    song = clean + backing
    assert align.fit_gain(song, backing * PART_GAIN) == pytest.approx(1 / PART_GAIN, rel=0.01)


def test_parts_out_of_line_are_still_brought_to_their_level(clean, backing):
    song = clean + backing
    # The same parts from a transfer that sits a little out of line with the mix
    instrumental, acapella = backing * PART_GAIN, np.roll(clean, 30, axis=0) * PART_GAIN
    assert abs(align.fit_gain(song, acapella)) < 0.5 / PART_GAIN
    levels = align.fit_levels(song, {"instrumental": instrumental, "acapella": acapella}, RATE)
    assert levels == pytest.approx({"instrumental": 1 / PART_GAIN, "acapella": 1 / PART_GAIN}, rel=0.05)
    alone = align.fit_levels(song, {"acapella": acapella}, RATE)
    assert alone["acapella"] == pytest.approx(1 / PART_GAIN, rel=0.05)
