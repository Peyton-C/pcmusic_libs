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


def _broadband_pair(seconds: float = 20.0, rate: int = 16_000, seed: int = 11):
    """Stereo backing + vocal pair with rich 200-7000 Hz spectrum for drift tests."""
    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    t = np.arange(n) / rate
    env_v = 0.5 * (1.0 + np.sin(2 * np.pi * 0.7 * t)) * (0.6 + 0.4 * np.sin(2 * np.pi * 3.1 * t))
    v_l = rng.standard_normal(n) * env_v
    v_r = (0.7 * v_l + 0.7 * rng.standard_normal(n) * env_v)
    b_l = rng.standard_normal(n) * (0.5 + 0.5 * np.exp(-((t % 0.5) * 10)))
    b_r = (0.6 * b_l + 0.8 * rng.standard_normal(n)) * 0.6
    vocal = np.stack([v_l, v_r], axis=1).astype(np.float32) * 0.12
    backing = np.stack([b_l, b_r], axis=1).astype(np.float32) * 0.12
    return vocal + backing, vocal, rate


@pytest.mark.parametrize("ppm", [3.0, 10.0, 30.0])
def test_track_alignment_recovers_clock_drift(ppm):
    mix, vocal, rate = _broadband_pair()
    # Warp vocal so mix[t] matches drifted[t + ppm*1e-6*t]
    synth_seg = align.AlignmentSegment(0.0, len(vocal) / rate, 0.0, 0.0, -ppm, None, None, True, 0, None, rate)
    drifted = align.warp_segment(vocal, 0, len(vocal), synth_seg)

    _, raw_ratio = align.alignment_coherence(mix, drifted, rate)
    if ppm >= 10.0:
        assert raw_ratio is not None and raw_ratio < align.COHERENCE_RATIO_MIN

    found, warped = align.track_alignment(mix, drifted, rate)
    assert found.coherent
    assert len(found.segments) == 1
    assert found.segments[0].drift_ppm == pytest.approx(ppm, abs=1.0)
    assert found.coherence is not None and found.coherence >= align.COHERENCE_MIN
    assert found.coherence_ratio is not None and found.coherence_ratio >= align.COHERENCE_RATIO_MIN
    # Warped waveform matches original vocal closely across the full band
    corr = float(np.dot(warped[2000:-2000, 0], vocal[2000:-2000, 0])) / (
        float(np.linalg.norm(warped[2000:-2000, 0]) * np.linalg.norm(vocal[2000:-2000, 0])) + 1e-12
    )
    assert corr > 0.99


def test_track_alignment_handles_15ms_offset_and_mid_chunk_jump():
    mix, vocal, rate = _broadband_pair(seconds=24.0)
    shift = int(round(0.015 * rate))  # 15 ms = 240 samples at 16 kHz

    # Fixed 15 ms offset fails raw coherence gate, succeeds after tracking
    offset_vocal = align.place(vocal, -shift, len(vocal))
    raw_coh, _ = align.alignment_coherence(mix, offset_vocal, rate)
    assert raw_coh is not None and raw_coh < align.COHERENCE_MIN
    found, _ = align.track_alignment(mix, offset_vocal, rate)
    assert found.coherent
    assert len(found.segments) == 1
    assert found.segments[0].offset_ms == pytest.approx(15.0, abs=0.25)

    # Mid-chunk 15 ms jump at 12 s splits into two coherent segments
    half = len(vocal) // 2
    jumped = np.concatenate([vocal[:half], np.zeros((shift, 2), np.float32), vocal[half:]])[:len(vocal)]
    found_jump, _ = align.track_alignment(mix, jumped, rate)
    assert found_jump.coherent
    assert len(found_jump.segments) == 2
    assert found_jump.segments[0].offset_ms == pytest.approx(0.0, abs=0.5)
    assert found_jump.segments[1].offset_ms == pytest.approx(15.0, abs=0.5)
    assert 11.0 <= found_jump.segments[0].end <= 13.0


def test_track_alignment_marks_unrelated_audio_incoherent():
    mix, _, rate = _broadband_pair(seconds=12.0)
    unrelated = np.random.default_rng(99).standard_normal(mix.shape).astype(np.float32) * 0.1
    found, _ = align.track_alignment(mix, unrelated, rate)
    assert not found.coherent
    assert found.coherence is None or found.coherence < align.COHERENCE_MIN
    assert found.segments and found.segments[0].offset_samples is None
    assert found.segments[0].drift_ppm is None


def test_gcc_phat_delay_handles_unequal_lengths_without_wraparound():
    rate = 16_000
    rng = np.random.default_rng(21)
    ref = rng.standard_normal(rate).astype(np.float32) * 0.1
    other = np.concatenate([np.zeros(5 * rate, np.float32), ref])
    delay, psr = align.gcc_phat_delay(ref, other, rate)
    assert delay == pytest.approx(5 * rate, abs=0.25)
    assert psr > 10.0


def test_track_alignment_finds_short_candidate_in_longer_mix():
    rate = 16_000
    rng = np.random.default_rng(22)
    mix = rng.standard_normal((60 * rate, 2)).astype(np.float32) * 0.1
    for pos_s in (0, 15, 45):
        excerpt = mix[pos_s * rate:(pos_s + 10) * rate]
        found, _ = align.track_alignment(mix, excerpt, rate)
        assert found.coherent
        assert found.segments[0].offset_samples == pytest.approx(-pos_s * rate, abs=1.0)
        assert found.coverage is not None and found.coverage >= 0.95


def test_track_alignment_handles_200ms_jump_short_input_and_narrow_lag():
    rate = 16_000
    rng = np.random.default_rng(23)

    # 200 ms insertion halfway through a 6 s clip splits cleanly into two coherent segments
    n6 = 6 * rate
    sig6 = rng.standard_normal((n6, 2)).astype(np.float32) * 0.1
    ins = int(0.2 * rate)
    jumped = np.concatenate([sig6[:n6 // 2], np.zeros((ins, 2), np.float32), sig6[n6 // 2:]])[:n6]
    found_jmp, _ = align.track_alignment(sig6, jumped, rate)
    assert len(found_jmp.segments) == 2
    assert all(seg.coherent for seg in found_jmp.segments)
    assert found_jmp.segments[0].offset_ms == pytest.approx(0.0, abs=1.0)
    assert found_jmp.segments[1].offset_ms == pytest.approx(200.0, abs=1.0)

    # Very short 256-sample input must not raise a convolution broadcast error
    short = rng.standard_normal((256, 2)).astype(np.float32) * 0.1
    found_short, _ = align.track_alignment(short, short, rate)
    assert isinstance(found_short, align.Alignment)

    # Narrow 1 ms max_shift_seconds still tracks a 10-sample delay with positive support points
    n10 = 10 * rate
    sig10 = rng.standard_normal((n10, 2)).astype(np.float32) * 0.1
    delayed = align.place(sig10, -10, n10)
    found_narrow, _ = align.track_alignment(sig10, delayed, rate, max_shift_seconds=0.001)
    assert found_narrow.coherent
    assert found_narrow.segments[0].points > 0
    assert found_narrow.segments[0].offset_samples == pytest.approx(10.0, abs=0.25)


def test_track_alignment_splits_incoherent_half_and_reports_coverage():
    mix, vocal, rate = _broadband_pair(seconds=24.0, seed=29)
    half = len(vocal) // 2
    stretched = np.interp(
        np.linspace(0, half - 1, int(half * 1.03)),
        np.arange(half),
        vocal[half:, 0],
    )[:half]
    hybrid = np.concatenate([vocal[:half], np.stack([stretched, stretched], axis=1).astype(np.float32)])
    found, _ = align.track_alignment(mix, hybrid, rate)
    assert found.coverage is not None and found.coverage < 0.65
    assert any(not seg.coherent for seg in found.segments)


