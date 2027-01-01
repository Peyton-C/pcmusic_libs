"""Adversarial regression suite for `pcmusic.provenance` using synthetic stereo stems
and an oracle soft-mask separator (no copyrighted audio fixtures).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy.signal import butter, istft, sosfilt, stft

from conftest import add_stem_box, needs_ffmpeg
from pcmusic import align, audio, provenance as prov

RATE = 16_000


def _bp(x: np.ndarray, lo: float, hi: float, rate: int = RATE) -> np.ndarray:
    sos = butter(4, [lo, hi], btype="bandpass", fs=rate, output="sos")
    return sosfilt(sos, x, axis=0)


def _lp(x: np.ndarray, hi: float, rate: int = RATE) -> np.ndarray:
    sos = butter(4, hi, btype="lowpass", fs=rate, output="sos")
    return sosfilt(sos, x, axis=0)


def _hp(x: np.ndarray, lo: float, rate: int = RATE) -> np.ndarray:
    sos = butter(4, lo, btype="highpass", fs=rate, output="sos")
    return sosfilt(sos, x, axis=0)


def _make_synthetic_stems(seconds: float = 20.0, seed: int = 42) -> dict[str, np.ndarray]:
    """Four independent musical stereo stems (Drums, Bass, Other, Vocals) with harmonic
    structure, phrase pauses, wide vocal dynamics, and realistic stereo width.
    """
    rng = np.random.default_rng(seed)
    n = int(round(seconds * RATE))
    t = np.arange(n, dtype=np.float64) / RATE

    # Drums: transient kicks + crisp stereo snares and hi-hats across the band
    kick_env = np.exp(-((t % 0.5) * 18.0))
    snare_env = np.exp(-(((t + 0.25) % 0.5) * 24.0))
    hat_env = np.exp(-((t % 0.125) * 40.0))
    drums = (
        0.35 * np.sin(2.0 * np.pi * 60.0 * t)[:, None] * kick_env[:, None]
        + 0.30 * _bp(rng.standard_normal((n, 2)), 300.0, 4800.0) * snare_env[:, None]
        + 0.22 * _hp(rng.standard_normal((n, 2)), 3000.0) * hat_env[:, None]
    )

    # Bass: pitched notes changing every second with upper-mid overtones
    bass_notes = [55.0, 65.4, 73.4, 82.4]
    bass = np.zeros((n, 2), dtype=np.float64)
    for sec in range(int(seconds)):
        s0, s1 = sec * RATE, min(n, (sec + 1) * RATE)
        tt = t[s0:s1]
        f0 = bass_notes[sec % len(bass_notes)]
        note_env = np.exp(-((tt - tt[0]) * 2.0)) * (1.0 - np.exp(-((tt - tt[0]) * 60.0)))
        sig = sum((0.6 ** k) * np.sin(2.0 * np.pi * f0 * (k + 1) * tt + rng.uniform(0.0, 6.28)) for k in range(8))
        bass[s0:s1, 0] = 0.22 * sig * note_env
        bass[s0:s1, 1] = 0.20 * sig * note_env + 0.05 * _bp(rng.standard_normal(s1 - s0), 300.0, 4800.0) * note_env

    # Other: stereo harmonic chords + mild broadband texture across 250-6500 Hz
    chords = [(261.6, 329.6, 392.0), (220.0, 261.6, 329.6), (174.6, 220.0, 261.6), (196.0, 246.9, 293.7)]
    other = np.zeros((n, 2), dtype=np.float64)
    for step in range(int(seconds * 2)):
        s0, s1 = int(step * 0.5 * RATE), min(n, int((step + 1) * 0.5 * RATE))
        tt = t[s0:s1]
        chord = chords[(step // 4) % len(chords)]
        env = np.hanning(s1 - s0) ** 0.35
        for idx_f, f0 in enumerate(chord):
            pan_l = 0.3 + 0.35 * idx_f
            pan_r = 1.0 - pan_l
            for h in range(1, 10):
                if f0 * h > 6800.0:
                    break
                amp = 0.06 / (h ** 0.85)
                ph_l, ph_r = rng.uniform(0.0, 6.28), rng.uniform(0.0, 6.28)
                other[s0:s1, 0] += amp * pan_l * np.sin(2.0 * np.pi * f0 * h * tt + ph_l) * env
                other[s0:s1, 1] += amp * pan_r * np.sin(2.0 * np.pi * f0 * h * tt + ph_r) * env
        other[s0:s1] += _bp(rng.standard_normal((s1 - s0, 2)), 300.0, 4800.0) * 0.06 * env[:, None]

    # Vocals: sung harmonic melody with vibrato, formant peaks, breathy sibilance, and pauses
    melody = [293.7, 329.6, 392.0, 440.0, 392.0, 349.2, 329.6, 293.7, 0.0, 0.0]
    vocals = np.zeros((n, 2), dtype=np.float64)
    step_s = 0.4
    for idx in range(int(seconds / step_s)):
        f0 = melody[idx % len(melody)]
        if f0 == 0.0:
            continue
        s0, s1 = int(idx * step_s * RATE), min(n, int((idx + 0.82) * step_s * RATE))
        tt = t[s0:s1]
        dyn = 0.35 + 0.65 * ((idx * 3) % 5) / 4.0
        env = (np.hanning(s1 - s0) ** 0.5) * dyn
        vib = 1.0 + 0.012 * np.sin(2.0 * np.pi * 5.5 * tt)
        phase = 2.0 * np.pi * np.cumsum(f0 * vib) / RATE
        sig_l = np.zeros(s1 - s0, dtype=np.float64)
        sig_r = np.zeros(s1 - s0, dtype=np.float64)
        for h in range(1, 18):
            fh = f0 * h
            if fh > 6800.0:
                break
            formant = math.exp(-0.5 * ((fh - 900.0) / 500.0) ** 2) + 0.8 * math.exp(-0.5 * ((fh - 2800.0) / 900.0) ** 2) + 0.25
            amp = 0.14 * formant / (h ** 0.7)
            ph_diff = rng.uniform(-0.8, 0.8)
            sig_l += amp * np.sin(h * phase)
            sig_r += amp * np.sin(h * phase + ph_diff)
        sib = _hp(rng.standard_normal((s1 - s0, 2)), 3000.0) * 0.06 * np.exp(-((tt - tt[0]) * 18.0))[:, None]
        vocals[s0:s1, 0] += sig_l * env + sib[:, 0]
        vocals[s0:s1, 1] += sig_r * env + sib[:, 1]

    return {
        "Drums": drums.astype(np.float32),
        "Bass": bass.astype(np.float32),
        "Other": other.astype(np.float32),
        "Vocals": vocals.astype(np.float32),
    }


def _oracle_separate(stems: dict[str, np.ndarray], *, power: float = 1.5) -> dict[str, np.ndarray]:
    """Oracle soft-mask separator on a different STFT grid (2048 / 512) from the detector
    (1600 / 800), modeling mixture-phase neural separation without matching frame boundaries.
    """
    names = list(stems.keys())
    n = min(len(a) for a in stems.values())
    mix = sum(stems[k][:n] for k in names)
    out = {k: np.zeros((n, mix.shape[1]), dtype=np.float32) for k in names}
    nperseg, noverlap = 2048, 1536
    for ch in range(mix.shape[1]):
        _, _, X = stft(mix[:, ch], fs=RATE, nperseg=nperseg, noverlap=noverlap)
        specs = {}
        denom = np.full(X.shape, 1e-18, dtype=np.float64)
        for k in names:
            _, _, S = stft(stems[k][:n, ch], fs=RATE, nperseg=nperseg, noverlap=noverlap)
            mag_p = np.abs(S) ** power
            specs[k] = mag_p
            denom += mag_p
        for k in names:
            mask = specs[k] / denom
            _, rec = istft(X * mask, fs=RATE, nperseg=nperseg, noverlap=noverlap)
            out[k][:, ch] = rec[:n].astype(np.float32)
    return out


def _compress_linked(
    sig: np.ndarray,
    *,
    ratio: float,
    attack_ms: float,
    release_ms: float,
    threshold_db: float = -12.0,
    rate: int = RATE,
) -> np.ndarray:
    """Causal linked-stereo peak compressor with RMS makeup gain (matching research controls)."""
    arr = np.asarray(sig, dtype=np.float64)
    peak = np.max(np.abs(arr), axis=1)
    active = peak[peak > 1e-4]
    ref = float(np.percentile(active, 90)) if active.size else 1.0
    thresh = ref * (10.0 ** (threshold_db / 20.0))

    a_coef = math.exp(-1.0 / max(1.0, attack_ms * 1e-3 * rate))
    r_coef = math.exp(-1.0 / max(1.0, release_ms * 1e-3 * rate))
    env = np.empty(len(peak), dtype=np.float64)
    cur = 0.0
    for i, p in enumerate(peak):
        if p > cur:
            cur = a_coef * cur + (1.0 - a_coef) * p
        else:
            cur = r_coef * cur + (1.0 - r_coef) * p
        env[i] = cur

    over = np.maximum(env / (thresh + 1e-12), 1.0)
    gain = over ** (1.0 / ratio - 1.0)
    out = arr * gain[:, None]
    rms_in = math.sqrt(float(np.mean(arr ** 2))) + 1e-12
    rms_out = math.sqrt(float(np.mean(out ** 2))) + 1e-12
    return (out * (rms_in / rms_out)).astype(np.float32)


def _assert_valid_schema(result: prov.ProvenanceResult) -> dict:
    doc = result.to_dict()
    prov.check(doc)
    # Must serialize with strict JSON (no NaN, Infinity, -Infinity)
    encoded = json.dumps(doc, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["schema"] == prov.SCHEMA
    assert decoded["version"] == prov.VERSION
    assert decoded["estimator_version"] == prov.ESTIMATOR_VERSION
    assert decoded["verdict"] in ("likely_separated", "likely_real", "inconclusive")
    assert isinstance(decoded["reason_codes"], list) and decoded["reason_codes"]
    assert decoded["min_detectable_graft_seconds"] == prov.MIN_DETECTABLE_GRAFT_SECONDS
    return decoded


@pytest.fixture(scope="module")
def synth():
    stems = _make_synthetic_stems(seconds=20.0, seed=42)
    backing = stems["Drums"] + stems["Bass"] + stems["Other"]
    vocals = stems["Vocals"]
    mix = backing + vocals
    sep_two = _oracle_separate({"Backing": backing, "Vocals": vocals})
    sep_four = _oracle_separate(stems)
    return {
        "stems": stems,
        "backing": backing,
        "vocals": vocals,
        "mix": mix,
        "sep_backing": sep_two["Backing"],
        "sep_vocals": sep_two["Vocals"],
        "sep_four": sep_four,
    }


def test_standalone_exact_real_and_oracle_separated(synth):
    r_real_v = prov.detect_standalone(synth["vocals"], synth["mix"], RATE, candidate_name="Vocals")
    r_real_b = prov.detect_standalone(synth["backing"], synth["mix"], RATE, candidate_name="Backing")
    r_sep_v = prov.detect_standalone(synth["sep_vocals"], synth["mix"], RATE, candidate_name="Vocals")
    r_sep_b = prov.detect_standalone(synth["sep_backing"], synth["mix"], RATE, candidate_name="Backing")

    for r in (r_real_v, r_real_b, r_sep_v, r_sep_b):
        _assert_valid_schema(r)

    assert r_real_v.verdict == "likely_real"
    assert r_real_b.verdict == "likely_real"
    assert r_sep_v.verdict == "likely_separated"
    assert r_sep_b.verdict == "likely_separated"
    assert r_sep_v.measurements["pa_wk"] >= 0.35
    assert r_sep_v.measurements["wk_side"] >= 0.30
    assert r_sep_v.measurements["pa_wk_leak_rescored"] >= prov.LEAK_RESCORE_MIN


@pytest.mark.parametrize("ppm", [3.0, 10.0, 30.0])
def test_clock_drift_recovered_for_real_and_separated(synth, ppm):
    def apply_drift(sig):
        seg = align.AlignmentSegment(0.0, len(sig) / RATE, 0.0, 0.0, -ppm, None, None, True, 0, None, RATE)
        return align.warp_segment(sig, 0, len(sig), seg)

    drifted_real = apply_drift(synth["vocals"])
    drifted_sep = apply_drift(synth["sep_vocals"])

    # Without drift alignment, >=10 ppm must fail coherence and emit inconclusive
    if ppm >= 10.0:
        r_unaligned = prov.detect_standalone(drifted_real, synth["mix"], RATE, align_drift=False)
        assert r_unaligned.verdict == "inconclusive"
        assert "low_alignment_coherence" in r_unaligned.reason_codes

    r_real = prov.detect_standalone(drifted_real, synth["mix"], RATE)
    r_sep = prov.detect_standalone(drifted_sep, synth["mix"], RATE)
    _assert_valid_schema(r_real)
    _assert_valid_schema(r_sep)
    assert r_real.verdict == "likely_real"
    assert r_sep.verdict == "likely_separated"
    assert r_real.alignment["segments"][0]["drift_ppm"] == pytest.approx(ppm, abs=1.5)


def test_15ms_offset_and_mid_chunk_jump(synth):
    shift = int(round(0.015 * RATE))

    # Fixed 15 ms offset: blocked without alignment, recovered with alignment
    off_real = align.place(synth["vocals"], -shift, len(synth["vocals"]))
    r_raw = prov.detect_standalone(off_real, synth["mix"], RATE, align_drift=False)
    assert r_raw.verdict == "inconclusive"
    assert "low_alignment_coherence" in r_raw.reason_codes

    r_fixed = prov.detect_standalone(off_real, synth["mix"], RATE)
    _assert_valid_schema(r_fixed)
    assert r_fixed.verdict == "likely_real"

    # Mid-chunk 15 ms jump at 10 s for both real and separated vocals
    half = len(synth["vocals"]) // 2
    jmp_real = np.concatenate([synth["vocals"][:half], np.zeros((shift, 2), np.float32),
                               synth["vocals"][half:]])[:len(synth["vocals"])]
    jmp_sep = np.concatenate([synth["sep_vocals"][:half], np.zeros((shift, 2), np.float32),
                              synth["sep_vocals"][half:]])[:len(synth["sep_vocals"])]
    r_jmp_real = prov.detect_standalone(jmp_real, synth["mix"], RATE)
    r_jmp_sep = prov.detect_standalone(jmp_sep, synth["mix"], RATE)
    assert len(r_jmp_real.alignment["segments"]) == 2
    assert r_jmp_real.verdict == "likely_real"
    assert r_jmp_sep.verdict == "likely_separated"


@pytest.mark.parametrize("ratio", [2.0, 4.0, 10.0])
@pytest.mark.parametrize("timing", [(2.0, 40.0), (15.0, 150.0), (40.0, 400.0)])
def test_vocal_only_broadband_compression_never_false_positives(synth, ratio, timing):
    attack_ms, release_ms = timing
    comp_vox = _compress_linked(synth["vocals"], ratio=ratio, attack_ms=attack_ms, release_ms=release_ms)
    comp_mix = synth["backing"] + comp_vox
    r = prov.detect_standalone(synth["vocals"], comp_mix, RATE, candidate_name="Vocals")
    _assert_valid_schema(r)
    assert r.verdict != "likely_separated"
    assert r.measurements["pa_wk"] < prov.STANDALONE_SEP_MIN
    if ratio <= 4.0 or attack_ms >= 15.0:
        assert r.verdict == "likely_real"


def test_causal_multiband_compression_and_deessing_never_false_positive(synth):
    v = synth["vocals"]
    # 3-band causal multiband compressor (low < 600, mid 600-3500, high > 3500 Hz)
    low = _lp(v, 600.0)
    mid = _bp(v, 600.0, 3500.0)
    high = _hp(v, 3500.0)
    mb_vox = (
        _compress_linked(low, ratio=4.0, attack_ms=10.0, release_ms=120.0)
        + _compress_linked(mid, ratio=6.0, attack_ms=8.0, release_ms=100.0)
        + _compress_linked(high, ratio=8.0, attack_ms=3.0, release_ms=60.0)
    )
    r_mb = prov.detect_standalone(v, synth["backing"] + mb_vox, RATE)
    _assert_valid_schema(r_mb)
    assert r_mb.verdict != "likely_separated"

    # >4.5 kHz causal de-esser on vocal
    body = _lp(v, 4500.0)
    sibilance = _hp(v, 4500.0)
    deessed = body + _compress_linked(sibilance, ratio=10.0, attack_ms=2.0, release_ms=40.0, threshold_db=-18.0)
    r_de = prov.detect_standalone(v, synth["backing"] + deessed, RATE)
    _assert_valid_schema(r_de)
    assert r_de.verdict != "likely_separated"
    assert r_de.measurements["pa_wk_multiband"] is not None
    assert r_de.measurements["pa_wk_multiband"] < 0.15


@pytest.mark.parametrize("db_shift", [-4.0, +4.0])
def test_stem_balance_shifts_stay_likely_real(synth, db_shift):
    gain = 10.0 ** (db_shift / 20.0)
    shifted_mix = synth["backing"] + synth["vocals"] * gain
    r_vox = prov.detect_standalone(synth["vocals"], shifted_mix, RATE)
    r_back = prov.detect_standalone(synth["backing"], shifted_mix, RATE)
    assert r_vox.verdict == "likely_real"
    assert r_back.verdict == "likely_real"


@pytest.mark.parametrize("bleed_db", [-20.0, -30.0, -40.0])
def test_zero_lag_bleed_vs_1ms_acoustic_bleed(synth, bleed_db):
    alpha = 10.0 ** (bleed_db / 20.0)

    # Zero-lag static bleed must NEVER trigger likely_separated; -20 dB caught by L(f) gate
    zero_bleed = synth["vocals"] + alpha * synth["backing"]
    r_zero = prov.detect_standalone(zero_bleed, synth["mix"], RATE)
    _assert_valid_schema(r_zero)
    assert r_zero.verdict != "likely_separated"
    if bleed_db >= -20.0:
        assert r_zero.verdict == "inconclusive"
        assert "static_bleed_or_subtraction" in r_zero.reason_codes
        assert r_zero.confounders["static_bleed_or_subtraction"] is True

    # 1 ms delayed mono headphone bleed (single vocal mic): much lower PA_wk than zero-lag,
    # near-zero stereo side, never likely_separated, and likely_real at realistic (-30/-40 dB) levels
    delayed_back = align.place(synth["backing"], -16, len(synth["backing"]))
    mono_bleed = delayed_back.mean(axis=1, keepdims=True).repeat(2, axis=1)
    r_1ms = prov.detect_standalone(synth["vocals"] + alpha * mono_bleed, synth["mix"], RATE)
    _assert_valid_schema(r_1ms)
    assert r_1ms.verdict != "likely_separated"
    assert abs(r_1ms.measurements["wk_side"]) < 0.10
    if bleed_db >= -30.0:
        assert r_1ms.measurements["pa_wk"] < r_zero.measurements["pa_wk"] - 0.30
    if bleed_db <= -30.0:
        assert r_1ms.verdict == "likely_real"


def test_diy_subtraction_flagged_as_static_bleed_not_neural_separation(synth):
    diy_vocal = synth["mix"] - 0.9 * synth["backing"]
    r = prov.detect_standalone(diy_vocal, synth["mix"], RATE)
    _assert_valid_schema(r)
    assert r.verdict == "inconclusive"
    assert "static_bleed_or_subtraction" in r.reason_codes


@pytest.mark.parametrize("active_ms", [100, 250, 500])
def test_sparse_vocals_rejected_by_support_gates(synth, active_ms):
    n = len(synth["vocals"])
    sparse = np.zeros_like(synth["vocals"])
    length = int(round(active_ms * 1e-3 * RATE))
    start = n // 2
    sparse[start:start + length] = synth["vocals"][start:start + length]
    mix = synth["backing"] + sparse
    r = prov.detect_standalone(sparse, mix, RATE)
    _assert_valid_schema(r)
    assert r.verdict == "inconclusive"
    assert any(code in r.reason_codes for code in (
        "insufficient_active_duration", "insufficient_support", "low_alignment_coherence",
    ))


def test_silence_candidate_equals_mix_and_unrelated_audio(synth):
    zeros = np.zeros_like(synth["mix"])
    r_silent = prov.detect_standalone(zeros, synth["mix"], RATE)
    doc_s = _assert_valid_schema(r_silent)
    assert r_silent.verdict == "inconclusive"
    assert "silent_input" in r_silent.reason_codes
    # Unmeasured values must be JSON null, never 0
    assert doc_s["measurements"]["pa_wk"] is None
    assert doc_s["measurements"]["wk_side"] is None

    r_same = prov.detect_standalone(synth["mix"], synth["mix"], RATE)
    _assert_valid_schema(r_same)
    assert r_same.verdict == "inconclusive"
    assert "candidate_matches_mix" in r_same.reason_codes
    assert r_same.confounders["candidate_matches_mix"] is True

    unrelated = np.random.default_rng(777).standard_normal(synth["mix"].shape).astype(np.float32) * 0.1
    r_unrel = prov.detect_standalone(unrelated, synth["mix"], RATE)
    _assert_valid_schema(r_unrel)
    assert r_unrel.verdict == "inconclusive"
    assert "low_alignment_coherence" in r_unrel.reason_codes


@pytest.mark.parametrize("graft_sec", [0.4, 2.5, 4.0, 8.0])
@pytest.mark.parametrize("grid_shift", [0, 200, 400])
def test_localized_grafts_across_durations_and_frame_grid_shifts(synth, graft_sec, grid_shift):
    t0 = 8.0
    s0 = int(round(t0 * RATE))
    s1 = int(round((t0 + graft_sec) * RATE))
    cand = synth["vocals"].copy()
    cand[s0:s1] = synth["sep_vocals"][s0:s1]

    # Shift both candidate and mix by grid_shift samples to test frame-grid invariance
    cand_s = cand[grid_shift:]
    mix_s = synth["mix"][grid_shift:]
    r = prov.detect_standalone(cand_s, mix_s, RATE)
    _assert_valid_schema(r)

    flagged = [s for s in r.sections if s["verdict"] == "likely_separated"]
    expected_start = t0 - grid_shift / RATE
    expected_end = t0 + graft_sec - grid_shift / RATE

    if graft_sec < 1.0:
        # 0.4 s graft is well below min_detectable_graft_seconds (2.0 s)
        assert not flagged
    else:
        assert flagged, f"expected localized graft for {graft_sec} s (shift {grid_shift})"
        # At least one flagged section overlaps the true graft window
        assert any(s["start"] <= expected_end and s["end"] >= expected_start for s in flagged)
        assert r.verdict != "likely_real"


def test_paired_two_part_loose_muxed_and_mix_confirmed(synth):
    # Loose real pair: no peak -> inconclusive + no_shared_audio (never likely_real)
    r_real_loose = prov.detect_paired(
        synth["vocals"], synth["backing"], RATE, muxed=False, names=("Vocals", "Backing"),
    )
    _assert_valid_schema(r_real_loose)
    assert r_real_loose.verdict == "inconclusive"
    assert "no_shared_audio" in r_real_loose.reason_codes
    assert r_real_loose.measurements["max_abs_pa"] < prov.PAIRED_SCAN_NO_PEAK_MAX

    # Loose separated pair shifted by +25 ms: scan finds exact lag, emits shared_audio (not likely_separated)
    shift = int(round(0.025 * RATE))
    sep_back_shifted = align.place(synth["sep_backing"], -shift, len(synth["sep_backing"]))
    r_sep_loose = prov.detect_paired(
        synth["sep_vocals"], sep_back_shifted, RATE, muxed=False, names=("Vocals", "Backing"),
    )
    _assert_valid_schema(r_sep_loose)
    assert r_sep_loose.verdict == "inconclusive"
    assert "shared_audio" in r_sep_loose.reason_codes
    assert r_sep_loose.measurements["lag_ms"] == pytest.approx(25.0, abs=0.2)
    assert r_sep_loose.measurements["max_abs_pa"] >= 0.40

    # Muxed preserves lag 0
    r_muxed = prov.detect_paired(
        synth["sep_vocals"], synth["sep_backing"], RATE, muxed=True, names=("Vocals", "Backing"),
    )
    assert r_muxed.measurements["lag_samples"] == 0
    assert r_muxed.verdict == "inconclusive"
    assert "shared_audio" in r_muxed.reason_codes

    # Mix-anchored confirms likely_separated and likely_real
    r_sep_mix = prov.detect_paired(
        synth["sep_vocals"], sep_back_shifted, RATE, mix=synth["mix"], names=("Vocals", "Backing"),
    )
    r_real_mix = prov.detect_paired(
        synth["vocals"], synth["backing"], RATE, mix=synth["mix"], names=("Vocals", "Backing"),
    )
    assert r_sep_mix.verdict == "likely_separated"
    assert r_real_mix.verdict == "likely_real"


def test_four_part_stem_set_real_full_sep_backing_only_and_stream0_check(synth):
    # Real 4-part set with synthesized stream-0 mix
    r_real = prov.detect_stem_set(synth["stems"], RATE, stream0_mix=synth["mix"])
    doc_real = _assert_valid_schema(r_real)
    assert r_real.verdict == "likely_real"
    assert len(doc_real["measurements"]["pairs"]) == 6
    assert r_real.confounders["stream0_is_stem_sum"] is True
    assert "synthesized_stream0_mix" in r_real.reason_codes
    # Synthesized stream 0 must not run independent standalone votes
    assert doc_real["measurements"]["standalone"] is None

    # Full 4-part separation
    r_full = prov.detect_stem_set(synth["sep_four"], RATE, stream0_mix=synth["mix"])
    _assert_valid_schema(r_full)
    assert r_full.verdict == "likely_separated"
    assert "full_stem_separation" in r_full.reason_codes

    # Backing-only separation (real vocals + oracle-split D/B/O, matching Get Busy / RF AC IN)
    backing_only_sep = _oracle_separate({
        "Drums": synth["stems"]["Drums"],
        "Bass": synth["stems"]["Bass"],
        "Other": synth["stems"]["Other"],
    })
    backing_only_set = {**backing_only_sep, "Vocals": synth["stems"]["Vocals"]}
    r_back = prov.detect_stem_set(backing_only_set, RATE, stream0_mix=synth["mix"])
    _assert_valid_schema(r_back)
    assert r_back.verdict == "likely_separated"
    assert "backing_only_separated" in r_back.reason_codes
    assert abs(r_back.measurements["two_part"]["pa"]) < 0.12

    # Localized separated sample on one pair (Other/Vocals for 4 s) inside a real 4-part set
    sampled = {k: v.copy() for k, v in synth["stems"].items()}
    s0, s1 = int(6.0 * RATE), int(10.0 * RATE)
    ov_sep = _oracle_separate({"Other": synth["stems"]["Other"][s0:s1], "Vocals": synth["stems"]["Vocals"][s0:s1]})
    sampled["Other"][s0:s1] = ov_sep["Other"]
    sampled["Vocals"][s0:s1] = ov_sep["Vocals"]
    r_sample = prov.detect_stem_set(sampled, RATE, stream0_mix=synth["mix"])
    _assert_valid_schema(r_sample)
    assert r_sample.verdict == "inconclusive"
    assert "localized_shared_phase" in r_sample.reason_codes
    assert any(sec["pair"] == "Other / Vocals" and sec["start"] <= 10.0 and sec["end"] >= 6.0
               for sec in r_sample.sections)


def test_custom_slot_names_without_assuming_dbov_order(synth):
    # Completely custom slot names in reversed/non-NI order
    custom_sep = {
        "Alpha": synth["sep_four"]["Vocals"],
        "Beta": synth["sep_four"]["Other"],
        "Gamma": synth["sep_four"]["Bass"],
        "Delta": synth["sep_four"]["Drums"],
    }
    r = prov.detect_stem_set(custom_sep, RATE, stream0_mix=synth["mix"])
    doc = _assert_valid_schema(r)
    assert r.verdict == "likely_separated"
    assert doc["role_mapping"] == {"Alpha": "unknown", "Beta": "unknown", "Gamma": "unknown", "Delta": "unknown"}
    assert doc["measurements"]["two_part"] is None  # no vocal slot guessed by position
    assert set(doc["measurements"]["pairs"].keys()) == {
        "Alpha / Beta", "Alpha / Gamma", "Alpha / Delta",
        "Beta / Gamma", "Beta / Delta", "Gamma / Delta",
    }


def _write_custom_stem_mp4(tmp_path, mix: np.ndarray, stems: list[tuple[str, str, np.ndarray]]) -> str:
    inputs = []
    mix_wav = tmp_path / "mix.wav"
    audio.write(mix_wav, mix, RATE)
    inputs += ["-i", str(mix_wav)]
    for i, (_, _, arr) in enumerate(stems):
        wav = tmp_path / f"stem_{i}.wav"
        audio.write(wav, arr, RATE)
        inputs += ["-i", str(wav)]
    out = tmp_path / "custom.stem.mp4"
    maps = [arg for i in range(len(stems) + 1) for arg in ("-map", str(i))]
    audio.ff.run(["-y", *inputs, *maps, "-c:a", "alac", "-map_metadata", "-1", "-fflags", "+bitexact", str(out)])
    add_stem_box(out, {"stems": [{"name": n, "color": c} for n, c, _ in stems], "version": 1})
    return str(out)


@needs_ffmpeg
def test_file_level_entry_points_and_custom_ni_stem_mp4(tmp_path, synth):
    mix_path = audio.write(tmp_path / "mix.wav", synth["mix"], RATE)
    real_v_path = audio.write(tmp_path / "real_vox.wav", synth["vocals"], RATE)
    sep_v_path = audio.write(tmp_path / "sep_vox.wav", synth["sep_vocals"], RATE)
    sep_b_path = audio.write(tmp_path / "sep_back.wav", synth["sep_backing"], RATE)

    r_sa_real = prov.analyze_standalone(real_v_path, mix_path)
    r_sa_sep = prov.analyze_standalone(sep_v_path, mix_path)
    assert _assert_valid_schema(r_sa_real)["verdict"] == "likely_real"
    assert _assert_valid_schema(r_sa_sep)["verdict"] == "likely_separated"

    r_pair = prov.analyze_paired(sep_v_path, sep_b_path, mix_path=mix_path)
    assert _assert_valid_schema(r_pair)["verdict"] == "likely_separated"

    # Custom NI slot names inside a real .stem.mp4 read via pcmusic.stemfile
    stem_mp4 = _write_custom_stem_mp4(tmp_path, synth["mix"], [
        ("Lead", "#56B4E9", synth["sep_four"]["Vocals"]),
        ("Synths", "#CC79A7", synth["sep_four"]["Other"]),
        ("Sub", "#D55E00", synth["sep_four"]["Bass"]),
        ("Perc", "#009E73", synth["sep_four"]["Drums"]),
    ])
    r_file = prov.analyze_stem_file(stem_mp4)
    doc = _assert_valid_schema(r_file)
    assert doc["verdict"] == "likely_separated"
    assert doc["role_mapping"] == {"Lead": "vocals", "Synths": "other", "Sub": "bass", "Perc": "drums"}
    assert "Lead / Synths" in doc["measurements"]["pairs"]
    assert doc["confounders"]["stream0_is_stem_sum"] is True


def test_processed_mix_copies_and_half_mix_noise_rejected(synth):
    rng = np.random.default_rng(301)
    mix = synth["mix"]

    # Half identical to mix + half -120 dB independent noise must never be likely_real
    half = len(mix) // 2
    half_mix = np.concatenate([mix[:half], rng.standard_normal((len(mix) - half, 2)).astype(np.float32) * 1e-6])
    for align_drift in (True, False):
        r = prov.detect_standalone(half_mix, mix, RATE, align_drift=align_drift)
        _assert_valid_schema(r)
        assert r.verdict == "inconclusive"

    # Compressed, soft-clipped, hard-clipped, and noisy mix copies must never be likely_real
    noise16 = rng.standard_normal(mix.shape).astype(np.float32) * (math.sqrt(float(np.mean(mix ** 2))) * 10 ** (-16 / 20))
    for cand in (
        _compress_linked(mix, ratio=4.0, attack_ms=5.0, release_ms=80.0),
        np.tanh(3.0 * mix).astype(np.float32),
        np.tanh(8.0 * mix).astype(np.float32),
        mix + noise16,
    ):
        r = prov.detect_standalone(cand, mix, RATE)
        _assert_valid_schema(r)
        assert r.verdict == "inconclusive"
        assert "candidate_matches_mix" in r.reason_codes


def test_partial_alignment_coverage_blocks_likely_real(synth):
    half = len(synth["vocals"]) // 2
    stretched = np.interp(
        np.linspace(0, half - 1, int(half * 1.03)),
        np.arange(half),
        synth["sep_vocals"][half:, 0],
    )[:half]
    hybrid = np.concatenate([
        synth["vocals"][:half],
        np.stack([stretched, stretched], axis=1).astype(np.float32),
    ])
    r = prov.detect_standalone(hybrid, synth["mix"], RATE)
    doc = _assert_valid_schema(r)
    assert r.verdict == "inconclusive"
    assert "partial_alignment_coverage" in r.reason_codes
    assert doc["alignment"]["coverage"] < prov.MIN_ALIGNMENT_COVERAGE
    assert any("low_alignment_coherence" in s["reason_codes"] for s in r.sections)


@pytest.mark.parametrize("graft_sec,start_sec", [
    (2.0, 0.5), (2.0, 4.5), (2.0, 8.5),   # active 2.0 s grafts (no 0.8 s pause inside)
    (2.5, 0.5), (2.5, 7.0), (2.5, 11.0),  # 2.5 s grafts across positions
    (3.0, 2.0), (3.0, 7.0), (3.0, 11.0),  # 3.0 s grafts straddling 0.8 s vocal pauses
])
@pytest.mark.parametrize("part", ["vocals", "backing"])
def test_short_grafts_detected_across_positions_and_parts(synth, graft_sec, start_sec, part):
    s0 = int(round(start_sec * RATE))
    s1 = int(round((start_sec + graft_sec) * RATE))
    cand = synth[part].copy()
    cand[s0:s1] = synth[f"sep_{part}"][s0:s1]
    r = prov.detect_standalone(cand, synth["mix"], RATE)
    _assert_valid_schema(r)
    assert r.verdict != "likely_real"
    flagged = [s for s in r.sections if s["verdict"] == "likely_separated"]
    assert flagged
    # Every flagged section strictly meets minimum duration and N_eff, with tight edges
    for sec in flagged:
        assert sec["end"] - sec["start"] >= prov.MIN_DETECTABLE_GRAFT_SECONDS - 1e-3
        assert sec["n_eff"] >= prov.SECTION_MIN_NEFF
    assert any(abs(s["start"] - start_sec) <= 1.25 and abs(s["end"] - (start_sec + graft_sec)) <= 1.25
               for s in flagged)


def test_invalid_stereo_side_cannot_steal_paired_lag(synth):
    rng = np.random.default_rng(302)
    m_a = synth["sep_vocals"].mean(axis=1)
    m_b = synth["sep_backing"].mean(axis=1)
    side_noise = rng.standard_normal(len(m_a)).astype(np.float32) * (float(np.std(m_a)) * 1e-3)
    side_delayed = align.place(side_noise, -80, len(m_a))
    a_fake = np.stack([m_a + side_noise, m_a - side_noise], axis=1)
    b_fake = np.stack([m_b + side_delayed, m_b - side_delayed], axis=1)
    r = prov.detect_paired(a_fake, b_fake, RATE, muxed=False)
    _assert_valid_schema(r)
    assert r.measurements["lag_samples"] == 0
    assert "shared_audio" in r.reason_codes


def test_paired_localized_graft_unrelated_mix_muxed_and_duplicate_names(synth):
    # Localized 3 s paired graft must report localized_shared_phase, not no_shared_audio
    v_g = synth["vocals"].copy()
    b_g = synth["backing"].copy()
    s0, s1 = int(8.0 * RATE), int(11.0 * RATE)
    v_g[s0:s1] = synth["sep_vocals"][s0:s1]
    b_g[s0:s1] = synth["sep_backing"][s0:s1]
    r_graft = prov.detect_paired(v_g, b_g, RATE, muxed=True)
    _assert_valid_schema(r_graft)
    assert "localized_shared_phase" in r_graft.reason_codes
    assert "no_shared_audio" not in r_graft.reason_codes

    # Loose paired against unrelated mix must report low_alignment_coherence, not no_shared_audio
    unrelated = np.random.default_rng(303).standard_normal(synth["mix"].shape).astype(np.float32) * 0.1
    r_unrel = prov.detect_paired(synth["sep_vocals"], synth["sep_backing"], RATE, mix=unrelated)
    doc_u = _assert_valid_schema(r_unrel)
    assert r_unrel.verdict == "inconclusive"
    assert "low_alignment_coherence" in r_unrel.reason_codes
    assert "no_shared_audio" not in r_unrel.reason_codes
    assert doc_u["measurements"]["pa"] is None

    # Duplicate names must not overwrite each other in standalone confirmation
    r_dup = prov.detect_paired(
        synth["sep_vocals"], synth["backing"], RATE, mix=synth["mix"], names=("song.wav", "song.wav"),
    )
    _assert_valid_schema(r_dup)
    assert r_dup.verdict == "likely_separated"
    assert len(r_dup.measurements["standalone"]) == 2


def test_stem_set_low_freq_sines_two_stem_mixed_shapes_and_bus_folds(synth):
    # Four low-frequency sines (100-180 Hz) have no in-band energy -> inconclusive
    t6 = np.arange(6 * RATE) / RATE
    sines = {f"S{i}": np.stack([0.2 * np.sin(2 * np.pi * f * t6)] * 2, axis=1).astype(np.float32)
             for i, f in enumerate((100.0, 130.0, 170.0, 180.0))}
    r_sines = prov.detect_stem_set(sines, RATE)
    _assert_valid_schema(r_sines)
    assert r_sines.verdict == "inconclusive"
    assert "insufficient_support" in r_sines.reason_codes

    # Short 1.6 s excerpt lacks active duration -> inconclusive
    short_set = {k: v[:int(1.6 * RATE)] for k, v in synth["stems"].items()}
    assert prov.detect_stem_set(short_set, RATE).verdict == "inconclusive"

    # Two-stem set routes through paired-mode safeguards (never likely_real without mix)
    r_two = prov.detect_stem_set({"Vocals": synth["vocals"], "Backing": synth["backing"]}, RATE)
    _assert_valid_schema(r_two)
    assert r_two.mode == "paired"
    assert r_two.verdict == "inconclusive"
    assert "no_shared_audio" in r_two.reason_codes

    # Mixed (N,), (N, 1), and (N, 2) stem shapes sum safely without broadcasting errors
    mixed = {
        "Drums": synth["stems"]["Drums"][:, 0],
        "Bass": synth["stems"]["Bass"][:, :1],
        "Other": synth["stems"]["Other"],
        "Vocals": synth["stems"]["Vocals"],
    }
    assert prov.detect_stem_set(mixed, RATE).verdict == "likely_real"

    # Shared dry bus fold (like Official `confused`) and 3-stem common send -> shared_bus_or_bleed
    bus_fold = {k: v.copy() for k, v in synth["stems"].items()}
    bus_fold["Other"] = bus_fold["Other"] + 0.6 * synth["stems"]["Drums"] + 0.35 * synth["stems"]["Vocals"]
    r_bus = prov.detect_stem_set(bus_fold, RATE)
    _assert_valid_schema(r_bus)
    assert r_bus.verdict == "inconclusive"
    assert "shared_bus_or_bleed" in r_bus.reason_codes

    rng = np.random.default_rng(304)
    send = 0.35 * _bp(rng.standard_normal(synth["mix"].shape), 300.0, 6000.0).astype(np.float32)
    common_send = {k: (v + send if k != "Vocals" else v) for k, v in synth["stems"].items()}
    r_send = prov.detect_stem_set(common_send, RATE)
    _assert_valid_schema(r_send)
    assert r_send.verdict == "inconclusive"
    assert "shared_bus_or_bleed" in r_send.reason_codes

    # Adverse standalone localized graft blocks stem-set likely_real
    stems_graft = {k: v.copy() for k, v in synth["stems"].items()}
    stems_graft["Vocals"][8 * RATE:11 * RATE] = synth["sep_vocals"][8 * RATE:11 * RATE]
    r_adv = prov.detect_stem_set(stems_graft, RATE, reference_mix=synth["mix"])
    _assert_valid_schema(r_adv)
    assert r_adv.verdict == "inconclusive"
    assert "localized_separation" in r_adv.reason_codes


def test_role_inference_validation_and_null_unmeasured_fields(synth):
    assert prov.infer_role("Lead Guitar") == "other"
    assert prov.infer_role("Lead Synth") == "other"
    assert prov.infer_role("Song (No Vocals) Instrumental.wav") == "other"
    assert prov.infer_role("Lead") == "vocals"
    assert prov.infer_role("Lead Vocal") == "vocals"

    bad = synth["vocals"].copy()
    bad[100, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        prov.detect_standalone(bad, synth["mix"], RATE)

    # Failed alignment emits JSON null for unmeasured support and unlocked offset/drift
    unrelated = np.random.default_rng(305).standard_normal(synth["mix"].shape).astype(np.float32) * 0.1
    doc = _assert_valid_schema(prov.detect_standalone(unrelated, synth["mix"], RATE))
    assert doc["measurements"]["n_eff"] is None
    assert doc["measurements"]["n_eff_side"] is None
    assert doc["measurements"]["active_seconds"] is None
    assert doc["alignment"]["segments"][0]["offset_samples"] is None
    assert doc["alignment"]["segments"][0]["drift_ppm"] is None


@needs_ffmpeg
def test_excerpt_origin_and_muxed_container_start_times(tmp_path, synth):
    # Excerpt starting at 4.0 s shifts section timestamps into the source file's timeline
    cand = synth["vocals"].copy()
    cand[10 * RATE:14 * RATE] = synth["sep_vocals"][10 * RATE:14 * RATE]
    mix_path = audio.write(tmp_path / "mix.wav", synth["mix"], RATE)
    cand_path = audio.write(tmp_path / "cand.wav", cand, RATE)
    r_exc = prov.analyze_standalone(cand_path, mix_path, start=4.0, duration=14.0)
    doc_exc = _assert_valid_schema(r_exc)
    assert doc_exc["reference"]["excerpt_start"] == pytest.approx(4.0)
    flagged = [s for s in doc_exc["sections"] if s["verdict"] == "likely_separated"]
    assert flagged and any(9.0 <= s["start"] <= 11.5 and 12.5 <= s["end"] <= 15.0 for s in flagged)

    # Muxed container with unequal stream start_time (stream 1 delayed 50 ms via -itsoffset):
    # stream 1 audio starts 50 ms earlier in the file so start_time=+0.05 aligns it back to stream 0.
    sep_v = audio.write(tmp_path / "sv.wav", synth["sep_vocals"], RATE)
    sep_b_early = audio.write(tmp_path / "sb.wav", synth["sep_backing"][int(0.05 * RATE):], RATE)
    mkv = tmp_path / "muxed.mka"
    audio.ff.run(["-y", "-i", str(sep_v), "-itsoffset", "0.05", "-i", str(sep_b_early),
                  "-map", "0:a:0", "-map", "1:a:0", "-c:a", "flac", str(mkv)])
    r_mux = prov.analyze_muxed_pair(mkv, stream_a=0, stream_b=1, names=("Vocals", "Backing"))
    doc_mux = _assert_valid_schema(r_mux)
    assert doc_mux["measurements"]["muxed"] is True
    assert "shared_audio" in doc_mux["reason_codes"]
    assert doc_mux["measurements"]["pa"] >= 0.45


@needs_ffmpeg
def test_nested_standalone_timestamps_shifted_on_excerpt(tmp_path, synth):
    # Graft vocal at 10..14 s in a 20 s clip; analyze excerpt starting at 4.0 s
    grafted_v = synth["vocals"].copy()
    grafted_v[10 * RATE:14 * RATE] = synth["sep_vocals"][10 * RATE:14 * RATE]
    mix_path = audio.write(tmp_path / "mix.wav", synth["mix"], RATE)
    vox_path = audio.write(tmp_path / "vocals.wav", grafted_v, RATE)
    back_path = audio.write(tmp_path / "backing.wav", synth["backing"], RATE)

    # 1. analyze_paired with mix_path and start=4.0 shifts both top-level and nested standalone timestamps
    r_pair = prov.analyze_paired(vox_path, back_path, mix_path=mix_path, start=4.0, duration=14.0)
    doc_pair = _assert_valid_schema(r_pair)
    for sub in doc_pair["measurements"]["standalone"].values():
        assert sub["alignment"]["segments"][0]["start"] == pytest.approx(4.0, abs=0.05)
        assert sub["sections"][0]["start"] == pytest.approx(4.0, abs=0.05)
    nested_v_flagged = [s for s in doc_pair["measurements"]["standalone"]["vocals.wav"]["sections"]
                        if s["verdict"] == "likely_separated"]
    assert nested_v_flagged and any(9.0 <= s["start"] <= 11.5 and 12.5 <= s["end"] <= 15.0
                                    for s in nested_v_flagged)

    # 2. analyze_stem_file with reference_mix_path and start=4.0 shifts nested standalone timestamps too
    stem_mp4 = _write_custom_stem_mp4(tmp_path, synth["mix"], [
        ("Drums", "#009E73", synth["stems"]["Drums"]),
        ("Bass", "#D55E00", synth["stems"]["Bass"]),
        ("Other", "#CC79A7", synth["stems"]["Other"]),
        ("Vocals", "#56B4E9", grafted_v),
    ])
    r_stem = prov.analyze_stem_file(stem_mp4, reference_mix_path=mix_path, start=4.0, duration=14.0)
    doc_stem = _assert_valid_schema(r_stem)
    assert doc_stem["measurements"]["standalone"] is not None
    top_v_flagged = [s for s in doc_stem["sections"] if s.get("stem") == "Vocals"]
    nested_stem_v = [s for s in doc_stem["measurements"]["standalone"]["Vocals"]["sections"]
                     if s["verdict"] == "likely_separated"]
    assert top_v_flagged and nested_stem_v
    assert top_v_flagged[0]["start"] == pytest.approx(nested_stem_v[0]["start"], abs=0.01)
    assert top_v_flagged[0]["end"] == pytest.approx(nested_stem_v[0]["end"], abs=0.01)
    assert 9.0 <= nested_stem_v[0]["start"] <= 11.5
    assert doc_stem["measurements"]["standalone"]["Vocals"]["alignment"]["segments"][0]["start"] == pytest.approx(4.0, abs=0.05)


def test_sub_threshold_trimmed_span_never_emits_likely_separated():
    # Mirror Official/Niggas In Paris open-mic bleed burst: a 1.8 s (36-frame) burst with
    # uneven weights (n_eff ~ 11.0 < SECTION_MIN_NEFF=12.0) flanked by clean frames whose
    # 2.5 s (50-frame) sliding window borrows clean frames to cross n_eff >= 12 and pa >= 0.30.
    n_frames = 200  # 10 s at 50 ms hop
    den = np.full(n_frames, 1.0, dtype=np.float64)
    num = np.zeros(n_frames, dtype=np.float64)
    # 36-frame (1.8 s) burst at frames 80..116: peaky weights give trimmed n_eff < 12,
    # while a 50-frame window [73..123] gets n_eff > 15 and pa > 0.50.
    den[80:116] = 0.5
    den[92:102] = 3.5
    num[80:116] = 0.75 * den[80:116]

    seg_data = {
        "seg_start": 0.0,
        "seg_end": n_frames * prov.FRAME_STEP_SECONDS,
        "num_wk_t": num,
        "den_wk_t": den,
        "num_side_t": np.zeros(n_frames),
        "den_side_t": np.zeros(n_frames),
        "num_leak_t": 0.3 * num,
        "den_leak_t": den,
        "num_4b_t": num,
        "den_4b_t": den,
    }
    sections = prov._localize_standalone_sections(seg_data, side_valid=False)
    flagged = [s for s in sections if s["verdict"] == "likely_separated"]
    assert not flagged

    # Same sub-threshold burst in _localize_pair_sections must also be rejected
    pair_metrics = {
        "num_t": num, "den_t": den,
        "num_side_t": np.zeros(n_frames), "den_side_t": np.zeros(n_frames),
        "side_valid": False,
    }
    pair_sections = prov._localize_pair_sections(pair_metrics, n_frames * prov.FRAME_STEP_SECONDS)
    assert not pair_sections


def test_backing_only_split_checks_standalone_vocal_before_classifying(synth):
    # Backing D/B/O separated from backing (zero phase link to vocals), plus a vocal
    # separated from the mix in an independent run (1 ms offset from backing split so
    # D/V, B/V, O/V and two_part stay near 0, while standalone[Vocals] vs reference_mix
    # fires likely_separated — the RF AC IN with separated acapella failure mode).
    backing_sep = _oracle_separate({
        "Drums": synth["stems"]["Drums"],
        "Bass": synth["stems"]["Bass"],
        "Other": synth["stems"]["Other"],
    })
    sep_vocal_other_run = align.place(synth["sep_vocals"], -16, len(synth["sep_vocals"]))

    rf_ac_in_bad_vox = {**backing_sep, "Vocals": sep_vocal_other_run}
    r_full = prov.detect_stem_set(rf_ac_in_bad_vox, RATE, reference_mix=synth["mix"])
    _assert_valid_schema(r_full)
    assert r_full.verdict == "likely_separated"
    assert "full_stem_separation" in r_full.reason_codes
    assert "backing_only_separated" not in r_full.reason_codes
    assert "confirmed_by_standalone" in r_full.reason_codes

    # Control: same backing-only split with genuine real vocals stays backing_only_separated
    rf_ac_in_real_vox = {**backing_sep, "Vocals": synth["vocals"]}
    r_back = prov.detect_stem_set(rf_ac_in_real_vox, RATE, reference_mix=synth["mix"])
    _assert_valid_schema(r_back)
    assert r_back.verdict == "likely_separated"
    assert "backing_only_separated" in r_back.reason_codes


def test_silent_rest_noise_floor_never_flags_localized_shared_phase(synth):
    # Mirror Lover Girl (0:51-0:54, Bass at -103 dB) and Back to Black (0:00-0:15, Bass/Vocals
    # at -95 dB): correlated noise below MIN_SIGNAL_RMS (-80 dBFS) during a silent rest must
    # not be normalized into a localized_shared_phase span.
    rng = np.random.default_rng(401)
    stems = {k: v.copy() for k, v in synth["stems"].items()}
    s0, s1 = int(6.0 * RATE), int(10.0 * RATE)
    shared_floor = rng.standard_normal((s1 - s0, 2)).astype(np.float32) * 1.5e-5  # ~-96 dBFS
    stems["Bass"][s0:s1] = shared_floor
    stems["Other"][s0:s1] = shared_floor * 5.0
    r = prov.detect_stem_set(stems, RATE, stream0_mix=synth["mix"])
    _assert_valid_schema(r)
    assert r.verdict == "likely_real"
    assert not r.sections


@pytest.mark.parametrize("bleed_gain", [0.15, -0.15])
def test_localized_static_bleed_burst_filtered_while_inverted_graft_survives(synth, bleed_gain):
    # Mirror Back to Black (0:23.8-0:26.0) and (Don't Fear) The Reaper (1:11.7-1:14.0):
    # a brief static acoustic bleed burst into a resting stem collapses under local L(f).
    stems = {k: v.copy() for k, v in synth["stems"].items()}
    s0, s1 = int(6.0 * RATE), int(9.0 * RATE)
    stems["Bass"][s0:s1] = 0.02 * stems["Bass"][s0:s1] + bleed_gain * stems["Other"][s0:s1]
    r_bleed = prov.detect_stem_set(stems, RATE)
    _assert_valid_schema(r_bleed)
    assert r_bleed.verdict == "likely_real"
    assert not r_bleed.sections

    # Control: a 3 s polarity-inverted oracle-separated graft still survives local L(f)
    inv_graft = {k: v.copy() for k, v in synth["stems"].items()}
    ov_sep = _oracle_separate({
        "Other": synth["stems"]["Other"][s0:s1],
        "Vocals": synth["stems"]["Vocals"][s0:s1],
    })
    inv_graft["Other"][s0:s1] = ov_sep["Other"]
    inv_graft["Vocals"][s0:s1] = -ov_sep["Vocals"]
    r_inv = prov.detect_stem_set(inv_graft, RATE)
    _assert_valid_schema(r_inv)
    assert r_inv.verdict == "inconclusive"
    assert "localized_shared_phase" in r_inv.reason_codes
    assert any(sec["pair"] == "Other / Vocals" and sec["pa"] < 0 for sec in r_inv.sections)


def test_borderline_global_static_bleed_reports_shared_bus_not_borderline(synth):
    # Mirror Free Bird (Drums/Bass pa=+0.211, leak=+0.008): mild static bleed in the
    # 0.20..0.25 band reports shared_bus_or_bleed without emitting localized_shared_phase spans.
    stems = {k: v.copy() for k, v in synth["stems"].items()}
    # Tune static bleed so Drums/Bass lands in [0.20, 0.25) while collapsing under L(f)
    stems["Bass"] = stems["Bass"] + 0.08 * stems["Drums"]
    m = prov._pair_metrics(stems["Drums"], stems["Bass"])
    # Adjust gain if synthetic ratio lands outside 0.20..0.25
    lo, hi = 0.01, 0.40
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        m = prov._pair_metrics(synth["stems"]["Drums"], synth["stems"]["Bass"] + mid * synth["stems"]["Drums"])
        if m["pa"] is not None and m["pa"] < 0.22:
            lo = mid
        else:
            hi = mid
    stems["Bass"] = synth["stems"]["Bass"] + 0.5 * (lo + hi) * synth["stems"]["Drums"]

    r = prov.detect_stem_set(stems, RATE)
    _assert_valid_schema(r)
    db_pa = r.measurements["pairs"]["Drums / Bass"]["pa"]
    assert 0.20 <= db_pa < prov.PAIR_SEP_MIN
    assert r.verdict == "inconclusive"
    assert "shared_bus_or_bleed" in r.reason_codes
    assert "borderline_phase_agreement" not in r.reason_codes
    assert r.confounders["shared_bus_or_bleed"] is True
    assert not r.sections


def test_silent_vocal_instrumental_separation_is_full_not_backing_only(synth):
    # Mirror Cliffs of Dover: separated instrumental with a silent Vocals slot must emit
    # full_stem_separation rather than backing_only_separated.
    backing_sep = _oracle_separate({
        "Drums": synth["stems"]["Drums"],
        "Bass": synth["stems"]["Bass"],
        "Other": synth["stems"]["Other"],
    })
    instrumental = {**backing_sep, "Vocals": np.zeros_like(synth["vocals"])}
    r = prov.detect_stem_set(instrumental, RATE)
    _assert_valid_schema(r)
    assert r.verdict == "likely_separated"
    assert "full_stem_separation" in r.reason_codes
    assert "backing_only_separated" not in r.reason_codes


def test_quiet_bin_unweighted_catches_high_sdr_sparse_drums(synth):
    # Mirror Stem Fission on Dancehall drums (Temperature, Whine Up, Bottom Bitch):
    # loud time-frequency bins are recovered cleanly (real phase) while quieter weak bins
    # carry time-varying soft-mask mixture phase, diluting quadratic pa_wk below 0.12.
    drums = synth["stems"]["Drums"]
    sep_drums = synth["sep_four"]["Drums"]
    mix = synth["mix"]
    n = len(drums)
    hybrid = np.zeros_like(drums)
    for ch in range(2):
        _, _, D = stft(drums[:, ch], fs=RATE, nperseg=2048, noverlap=1536)
        _, _, Ds = stft(sep_drums[:, ch], fs=RATE, nperseg=2048, noverlap=1536)
        _, _, M = stft(mix[:, ch], fs=RATE, nperseg=2048, noverlap=1536)
        ratio = np.abs(D) / (np.abs(M) + 1e-12)
        out_spec = np.where(ratio >= 0.12, D, Ds)
        _, rec = istft(out_spec, fs=RATE, nperseg=2048, noverlap=1536)
        hybrid[:, ch] = rec[:n].astype(np.float32)

    r = prov.detect_standalone(hybrid, mix, RATE, candidate_name="Drums")
    doc = _assert_valid_schema(r)
    assert doc["measurements"]["pa_wk"] <= prov.STANDALONE_REAL_MAX
    assert doc["measurements"]["pa_wk_unw"] > prov.STANDALONE_UNW_REAL_MAX
    assert doc["measurements"]["pa_wk_deleak_cos2"] > prov.STANDALONE_DELEAK_COS2_MIN
    assert r.verdict != "likely_real"
    assert "quiet_bin_phase_agreement" in r.reason_codes


def test_pairwise_unweighted_recovers_high_sdr_stem_set(synth):
    # Mirror Stem Fission Large / Atmos sets (Big Dawgs Large, Not Like Us AT):
    # loud bins per stem are exact real (diluting quadratic pairwise pa below 0.25) while
    # quiet bins retain soft-mask mixture phase so pa_unw + pa_unw_leak_rescored recover them.
    mix = synth["mix"]
    n = len(mix)
    high_sdr = {}
    for k, real_s in synth["stems"].items():
        sep_s = synth["sep_four"][k]
        out = np.zeros_like(real_s)
        for ch in range(2):
            _, _, S = stft(real_s[:, ch], fs=RATE, nperseg=2048, noverlap=1536)
            _, _, Ss = stft(sep_s[:, ch], fs=RATE, nperseg=2048, noverlap=1536)
            _, _, M = stft(mix[:, ch], fs=RATE, nperseg=2048, noverlap=1536)
            ratio = np.abs(S) / (np.abs(M) + 1e-12)
            _, rec = istft(np.where(ratio >= 0.20, S, Ss), fs=RATE, nperseg=2048, noverlap=1536)
            out[:, ch] = rec[:n].astype(np.float32)
        high_sdr[k] = out

    r = prov.detect_stem_set(high_sdr, RATE, stream0_mix=mix)
    doc = _assert_valid_schema(r)
    assert r.verdict == "likely_separated"
    assert all(p["pa"] is None or p["pa"] < prov.PAIR_SEP_MIN for p in doc["measurements"]["pairs"].values())
    unw_hits = [p for p in doc["measurements"]["pairs"].values()
                if p["pa_unw"] is not None and p["pa_unw"] >= prov.PAIR_UNW_SEP_MIN]
    assert len(unw_hits) >= 2


def test_schema_check_accepts_v1_and_v2_and_rejects_unknown():
    prov.check({"schema": prov.SCHEMA, "version": 1})
    prov.check({"schema": prov.SCHEMA, "version": 2})
    with pytest.raises(ValueError):
        prov.check({"schema": prov.SCHEMA, "version": 3})




