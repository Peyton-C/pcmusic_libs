"""Stem separation detection: distinguishing genuine session stems from separated audio.

Supports three modes:
- standalone: one candidate stem against a reference mix, using drift-aware alignment,
  alternating 9-bin complex H(f) and per-frame broadband g(t), signed weak-bin phase
  agreement (PA_wk) and stereo side (WkSide), static-leak L(f) and 4-band g(t, b)
  confounder gates, and 2.5 s sliding-window graft localization.
- paired: two stems (e.g. vocals and backing), preserving container timestamps when
  muxed, anchoring to a mix when supplied, or scanning lag over +/-60 ms calibrated on
  max |PA|.
- stem_set: multi-stem sets (such as .stem.mp4), computing the full pairwise matrix
  using manifest slot names from `pcmusic.stemfile`, pairwise static-leak re-scoring to
  separate shared buses from neural masks, and a stream-0 sum check so synthesized mixes
  do not double-count against pairwise votes.

Like `pcmusic.qa`, this module measures and emits provisional verdicts and reason codes;
callers decide what to do with a flag.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import re

import numpy as np
from scipy.signal import resample_poly

from . import align, audio, ffmpeg as ff, stemfile

SCHEMA = "pcmusic.provenance"
VERSION = 2
READS = (1, 2)
ESTIMATOR_VERSION = "2.0.0"

# Analysis STFT parameters: 16 kHz, 100 ms Hann frames (10 Hz bins), 50% overlap to
# suppress frame-grid sensitivity on short transients and localized grafts.
RATE = 16_000
N_FFT = 1_600
HOP = 800
FRAME_STEP_SECONDS = HOP / RATE

# Frequency bands (Hz). Bin k at 16 kHz / 1600 samples is 10 * k Hz.
BB_BAND = (200.0, 6990.0)
MAIN_BAND = (1000.0, 6990.0)
LOW_BAND = (80.0, 400.0)

# Conditioning ratios for standalone residual phase agreement
WEAK_RATIO = 0.35
STRONG_RATIO = 1.5

# Validity and support gates (evaluated before verdicts)
MIN_SIGNAL_RMS = 1e-4
MIN_MAIN_BAND_SHARE = 1e-4
MIN_RESIDUAL_RATIO = 0.03
MIN_WEAK_BIN_SHARE = 0.0015
MIN_CANDIDATE_RATIO = 1e-4
MIN_ACTIVE_SECONDS = 2.0
MIN_NEFF = 20.0
MIN_SIDE_NEFF = 15.0
MIN_PAIR_NEFF = 15.0
MIN_SIDE_ENERGY_RATIO = 0.01
MIN_WEAK_WEIGHT = 1e-10
MIN_WEAK_BINS = 200
MIN_ALIGNMENT_COVERAGE = 0.80

# Standalone verdict thresholds (provisional; 0.12 to 0.30 held as inconclusive gray zone)
STANDALONE_REAL_MIN = -0.20
STANDALONE_REAL_MAX = 0.12
STANDALONE_SEP_MIN = 0.30
STANDALONE_SIDE_REAL_MIN = -0.20
STANDALONE_SIDE_REAL_MAX = 0.18
STANDALONE_SIDE_SEP_MIN = 0.20

# Unweighted weak-bin phase agreement thresholds: quadratic |HA|^2 weighting lets a few
# cleanly separated transient bins drown out quieter bins where high-SDR complex-mask
# separators (Stem Fission Small/Large on Temperature, Bottom Bitch, Revolving door) still
# leak mixture phase. Gated by 4-band gain (multiband dynamics) and per-bin median L(f)
# residual cos^2 (0.500 for independent stems and 1 ms acoustic bleed; >0.515 for masks).
STANDALONE_UNW_REAL_MAX = 0.08
STANDALONE_UNW_4B_REAL_MAX = 0.06
STANDALONE_DELEAK_COS2_MIN = 0.515
STANDALONE_DELEAK_COS2_HARD = 0.535
STANDALONE_UNW_SEP_MIN = 0.28
STANDALONE_UNW_4B_SEP_MIN = 0.24
STANDALONE_UNW_DELEAK_COS2_SEP_MIN = 0.535
STANDALONE_UNW_LEAK_MIN = 0.02
STANDALONE_UNW_SIDE_SEP_MIN = 0.16

# Confounder thresholds
# Zero-lag static bleed (-20 dB) drops to ~-0.17 under weak-bin L(f) re-scoring while
# neural separations remain positive (+0.16 to +0.22).
LEAK_RESCORE_MIN = 0.06
PAIR_LEAK_RESCORE_MIN = 0.08
# Regularized 4-band g(t, b) drops causal multiband / de-esser false elevation sharply
# while costing only ~0.01 on neural separations.
MULTIBAND_DROP_MIN = 0.06
MULTIBAND_REAL_MAX = 0.22

# Sliding-window graft and sample localization (pooled frame numerators/denominators
# without refitting H(f) on short windows, avoiding short-window false positives).
SECTION_WINDOW_SECONDS = 2.5
SECTION_MIN_NEFF = 12.0
SECTION_MIN_SIDE_NEFF = 8.0
MIN_DETECTABLE_GRAFT_SECONDS = 2.0

# Paired two-part mode thresholds
PAIRED_MAX_LAG_MS = 60.0
PAIRED_SCAN_NO_PEAK_MAX = 0.18
PAIRED_SCAN_SHARED_MIN = 0.30
PAIRED_MUXED_NO_PEAK_MAX = 0.12
PAIRED_MUXED_SHARED_MIN = 0.22

# Four-part / multi-stem pair matrix thresholds
PAIR_REAL_MAX = 0.12
PAIR_STATIC_BLEED_MIN = 0.20
PAIR_SEP_MIN = 0.25
PAIR_SIDE_ASSIST_MONO_MIN = 0.20
PAIR_SIDE_ASSIST_MIN = 0.25
PAIR_INVERTED_MAX = -0.25
# Unweighted pairwise phase agreement catches high-SDR separations (Stem Fission Small/Large
# on Not Like Us, Pon de Replay, I think about it all the time, Big Dawgs Large) whose loud
# overlapping bins dilute quadratic min(|A|, |B|)^2 PA, while genuine Official pairs sit near 0.
PAIR_UNW_REAL_MAX = 0.08
PAIR_UNW_SEP_MIN = 0.14
PAIR_UNW_PA_FLOOR = 0.05
PAIR_UNW_LEAK_MIN = 0.05

# Stream-0 sum check: when stream 0 is synthesized from the stems, standalone residual
# tests against stream 0 measure the same pair algebraically and must not double-count.
STREAM0_SUM_RESIDUAL_MAX = 0.03
STREAM0_SUM_CORR_MIN = 0.98

_EXACT_ROLE_ALIASES: dict[str, tuple[str, ...]] = {
    "vocals": ("vocals", "vocal", "vox", "voice", "lead", "lead vocal", "lead vocals",
               "lead vox", "acapella", "acappella", "singing"),
    "drums": ("drums", "drum", "perc", "percussion", "beat", "beats", "kit", "rhythm"),
    "bass": ("bass", "sub", "808", "bassline", "low", "lows"),
    "other": ("other", "inst", "instrumental", "music", "synth", "synths", "keys",
              "guitar", "piano", "strings", "backing", "melody", "chords", "horns",
              "sax", "fx", "pads"),
}
# Instrument tokens are checked before vocal tokens, and bare "lead" is excluded from
# token matching so "Lead Guitar" / "Lead Synth" map to "other" instead of "vocals".
_TOKEN_ROLE_ORDER: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("drums", ("drums", "drum", "perc", "percussion", "beat", "beats", "kit", "rhythm")),
    ("bass", ("bass", "sub", "808", "bassline")),
    ("other", ("other", "inst", "instrumental", "music", "synth", "synths", "keys",
               "guitar", "piano", "strings", "backing", "melody", "chords", "horns",
               "sax", "fx", "pads")),
    ("vocals", ("vocals", "vocal", "vox", "voice", "acapella", "acappella", "singing")),
)
_NO_VOCAL_RE = re.compile(r"\b(?:no|without|non)[\s_-]*(?:vocals?|vox)\b", re.IGNORECASE)


def _clean_float(value: float | None, digits: int | None = None) -> float | None:
    if value is None:
        return None
    f = float(value)
    if not math.isfinite(f):
        return None
    return round(f, digits) if digits is not None else f


def _sanitize(obj):
    """Recursively replace non-finite floats with None so JSON serialization never emits NaN/Inf."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


@dataclass
class ProvenanceResult:
    """Versioned separation detection report."""

    mode: str
    verdict: str
    reason_codes: list[str]
    role_mapping: dict[str, str]
    measurements: dict
    confounders: dict
    sections: list[dict] = field(default_factory=list)
    alignment: dict | None = None
    reference: dict | None = None
    min_detectable_graft_seconds: float = MIN_DETECTABLE_GRAFT_SECONDS
    estimator_version: str = ESTIMATOR_VERSION
    version: int = VERSION
    schema: str = SCHEMA

    def to_dict(self) -> dict:
        return _sanitize({
            "schema": self.schema,
            "version": self.version,
            "estimator_version": self.estimator_version,
            "mode": self.mode,
            "verdict": self.verdict,
            "reason_codes": list(self.reason_codes),
            "role_mapping": dict(self.role_mapping),
            "reference": self.reference,
            "alignment": self.alignment,
            "measurements": self.measurements,
            "confounders": self.confounders,
            "min_detectable_graft_seconds": self.min_detectable_graft_seconds,
            "sections": self.sections,
        })


def check(doc: dict) -> dict:
    """Validate that `doc` is a provenance document readable by this version of pcmusic."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError("not a pcmusic provenance report")
    if doc.get("version") not in READS:
        raise ValueError(f"pcmusic provenance version {doc.get('version')}, "
                         f"this reads {', '.join(map(str, READS))}")
    return doc


def infer_role(name: str) -> str:
    """Infer a coarse stem role from a manifest slot name without assuming fixed slot order."""
    base = os.path.splitext(name.strip())[0].strip().lower()
    if not base:
        return "unknown"
    if _NO_VOCAL_RE.search(base):
        return "other"
    for role, aliases in _EXACT_ROLE_ALIASES.items():
        if base in aliases:
            return role
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", base) if tok]
    for role, aliases in _TOKEN_ROLE_ORDER:
        if any(tok in aliases for tok in tokens):
            return role
    return "unknown"


def _validate_audio(sig: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(sig, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"{label}: expected 1D or 2D audio array, got shape {arr.shape}")
    if arr.ndim == 2 and arr.shape[1] == 0:
        raise ValueError(f"{label}: audio array has zero channels")
    if arr.size and not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{label}: audio contains non-finite (NaN or Inf) samples")
    return arr


def _to_16k(sig: np.ndarray, rate: int, label: str = "audio") -> np.ndarray:
    arr = _validate_audio(sig, label)
    if rate <= 0:
        raise ValueError(f"{label}: sample rate must be positive, got {rate}")
    if rate == RATE or len(arr) == 0:
        return arr
    g = math.gcd(int(rate), RATE)
    up, down = RATE // g, int(rate) // g
    return resample_poly(arr, up, down, axis=0).astype(np.float32, copy=False)


def _as_common_channels(arrays: list[np.ndarray]) -> list[np.ndarray]:
    """Normalize a list of 1D/2D audio arrays to a common `(N, C)` shape before summing."""
    min_len = min(len(a) for a in arrays)
    want_stereo = any(a.ndim == 2 and a.shape[1] >= 2 for a in arrays)
    out: list[np.ndarray] = []
    for arr in arrays:
        trimmed = arr[:min_len]
        if trimmed.ndim == 1:
            col = trimmed[:, None]
            out.append(np.repeat(col, 2, axis=1) if want_stereo else col)
        elif trimmed.shape[1] == 1:
            out.append(np.repeat(trimmed, 2, axis=1) if want_stereo else trimmed)
        else:
            out.append(trimmed[:, :2])
    return out


def _sum_stems(arrays: list[np.ndarray]) -> np.ndarray:
    normed = _as_common_channels(arrays)
    total = np.zeros_like(normed[0], dtype=np.float64)
    for arr in normed:
        total += arr
    return total.astype(np.float32)


def _mid_side(sig: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim == 1:
        return arr, None
    if arr.shape[1] == 1:
        return arr[:, 0], None
    left, right = arr[:, 0], arr[:, 1]
    return 0.5 * (left + right), 0.5 * (left - right)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def _stft(x: np.ndarray) -> np.ndarray:
    if len(x) < N_FFT:
        return np.zeros((0, N_FFT // 2 + 1), dtype=np.complex128)
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    window = np.hanning(N_FFT)
    return np.fft.rfft(frames * window[None, :], axis=1)


def _smooth9(v: np.ndarray) -> np.ndarray:
    if len(v) < 2:
        return v.copy()
    padded = np.pad(v, 4, mode="edge")
    return np.convolve(padded, np.full(9, 1.0 / 9.0), mode="valid")


def _band_mask(low: float, high: float, *, high_inclusive: bool = True) -> np.ndarray:
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / RATE)
    if high_inclusive:
        return (freqs >= low) & (freqs <= high)
    return (freqs >= low) & (freqs < high)


_BB_MASK = _band_mask(*BB_BAND, high_inclusive=True)
_MAIN_MASK = _band_mask(*MAIN_BAND, high_inclusive=True)
_LOW_MASK = _band_mask(*LOW_BAND, high_inclusive=False)
_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / RATE)


def _phase_agreement_terms(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed phase agreement numerator and weight per (frame, bin).

    Algebraically identical to `w * cos(angle(A * B.conj()))` with `w = min(|A|, |B|)^2`,
    without `atan2` or 0/0 singularities when either coefficient vanishes.
    """
    a_mag = np.abs(A)
    b_mag = np.abs(B)
    lo = np.minimum(a_mag, b_mag)
    hi = np.maximum(a_mag, b_mag)
    w = lo ** 2
    cross_re = np.real(A * B.conj())
    ratio = np.divide(lo, hi, out=np.zeros_like(lo), where=hi > 0.0)
    num = ratio * cross_re
    return num, w


def _pool_frames(num_t: np.ndarray, den_t: np.ndarray) -> tuple[float | None, float]:
    """Pool frame-level numerators and denominators into `(score, n_eff)`."""
    if len(den_t) == 0:
        return None, 0.0
    total_w = float(den_t.sum())
    total_w2 = float((den_t ** 2).sum())
    if total_w <= MIN_WEAK_WEIGHT or total_w2 <= 0.0:
        return None, 0.0
    n_eff = (total_w ** 2) / total_w2
    score = float(np.clip(float(num_t.sum()) / total_w, -1.0, 1.0))
    return score, float(n_eff)


def _fit_4band_gain(
    X_m: np.ndarray,
    HA_base: np.ndarray,
    g_bb: np.ndarray,
) -> np.ndarray:
    """Regularized 4-band per-frame gain g(t, f) across log-spaced 300 to 5,000 Hz centers,
    with a 25% ridge toward broadband g(t) to absorb causal multiband dynamics and de-essing
    while leaving narrowband separator masks exposed.
    """
    centers = np.geomspace(300.0, 5000.0, 4)
    mids = np.sqrt(centers[:-1] * centers[1:])
    edges = np.concatenate([[BB_BAND[0]], mids, [BB_BAND[1] + 1.0]])
    n_frames = X_m.shape[0]
    g_bands = np.empty((n_frames, 4), dtype=np.float64)

    for b in range(4):
        sel = (_FREQS >= edges[b]) & (_FREQS < edges[b + 1])
        Xb = X_m[:, sel]
        Hb = HA_base[:, sel]
        num_b = np.real((Xb * Hb.conj()).sum(axis=1))
        den_b = (np.abs(Hb) ** 2).sum(axis=1)
        max_d = float(den_b.max()) if den_b.size else 0.0
        if max_d <= 1e-20:
            g_bands[:, b] = g_bb
            continue
        act = den_b > max(float(np.percentile(den_b, 20)), 1e-6 * max_d)
        ridge = 0.25 * float(np.median(den_b[act])) if np.any(act) else 1.0
        g_bands[:, b] = np.clip((num_b + ridge * g_bb) / (den_b + ridge + 1e-24), 0.15, 6.0)

    # Interpolate smoothly across log-frequency between band centers
    log_c = np.log(centers)
    log_f = np.log(np.maximum(_FREQS, centers[0]))
    g_full = np.empty((n_frames, len(_FREQS)), dtype=np.float64)
    for k, lf in enumerate(log_f):
        if lf <= log_c[0]:
            g_full[:, k] = g_bands[:, 0]
        elif lf >= log_c[-1]:
            g_full[:, k] = g_bands[:, -1]
        else:
            idx = int(np.searchsorted(log_c, lf)) - 1
            t = (lf - log_c[idx]) / (log_c[idx + 1] - log_c[idx])
            g_full[:, k] = (1.0 - t) * g_bands[:, idx] + t * g_bands[:, idx + 1]
    return g_full


def _standalone_segment(X_seg: np.ndarray, A_seg: np.ndarray, seg_start: float) -> dict | None:
    """Run the 2-iteration H(f) + broadband g(t) estimator on one aligned segment."""
    xm, xs = _mid_side(X_seg)
    am, as_ = _mid_side(A_seg)
    X_m = _stft(xm)
    A_m = _stft(am)
    n_frames = len(X_m)
    if n_frames < 2:
        return None

    # Alternating fit: 9-bin complex H(f) and real broadband per-frame g(t) over 200-6990 Hz
    g = np.ones((n_frames, 1), dtype=np.float64)
    H = np.ones(X_m.shape[1], dtype=np.complex128)
    for _ in range(2):
        Ag = A_m * g
        mag2 = np.abs(Ag) ** 2
        eps = 1e-12 * float(np.median(mag2.sum(axis=0))) + 1e-24
        H = _smooth9((X_m * Ag.conj()).sum(axis=0)) / (_smooth9(mag2.sum(axis=0)) + eps)
        HA = A_m * H[None, :]
        num_t = np.real((X_m[:, _BB_MASK] * HA[:, _BB_MASK].conj()).sum(axis=1))
        den_t = (np.abs(HA[:, _BB_MASK]) ** 2).sum(axis=1)
        max_den = float(den_t.max()) if den_t.size else 0.0
        if max_den <= 1e-24:
            return None
        active = den_t > max(float(np.percentile(den_t, 20)), 1e-6 * max_den)
        ridge = 0.05 * float(np.median(den_t[active])) if np.any(active) else 1.0
        g_raw = np.clip((num_t + ridge) / (den_t + ridge + 1e-24), 0.15, 6.0)
        scale = float(np.median(g_raw[active])) if np.any(active) else 1.0
        if scale <= 0.0 or not math.isfinite(scale):
            scale = 1.0
        g = (g_raw / scale)[:, None]
        H = H * scale

    HA_base = A_m * H[None, :]
    HA_m = HA_base * g
    R_m = X_m - HA_m
    abs_ha = np.abs(HA_m)
    abs_r = np.abs(R_m)
    ratio_m = abs_ha / (abs_r + 1e-24)

    # Active duration and energy ratios
    e_frame = (np.abs(A_m[:, _BB_MASK]) ** 2).sum(axis=1)
    max_ef = float(e_frame.max()) if e_frame.size else 0.0
    act_frames = (e_frame > max(1e-10, 0.01 * float(np.percentile(e_frame, 95)))
                  if max_ef > 0 else np.zeros(n_frames, dtype=bool))
    active_seconds = float(act_frames.sum()) * FRAME_STEP_SECONDS

    x_main_e = float((np.abs(X_m[:, _MAIN_MASK]) ** 2).sum())
    r_main_e = float((np.abs(R_m[:, _MAIN_MASK]) ** 2).sum())
    ha_main_e = float((np.abs(HA_m[:, _MAIN_MASK]) ** 2).sum())
    a_main_e = float((np.abs(A_m[:, _MAIN_MASK]) ** 2).sum())

    # Require non-trivial bin energy so silent / -120 dB noise frames never inflate
    # weak_bin_count or effective frame support N_eff.
    mean_x_bin = x_main_e / max(1, n_frames * int(_MAIN_MASK.sum()))
    bin_r_floor = max(1e-18, 1e-8 * mean_x_bin)
    bin_ha_floor = max(1e-20, 1e-11 * mean_x_bin)
    energy_ok = (abs_r ** 2 > bin_r_floor) & (abs_ha ** 2 > bin_ha_floor)

    num_all, w_all = _phase_agreement_terms(HA_m, R_m)
    weak_mask = (ratio_m < WEAK_RATIO) & energy_ok
    strong_mask = (ratio_m > STRONG_RATIO) & energy_ok

    wk_sel = weak_mask[:, _MAIN_MASK]
    str_sel = strong_mask[:, _MAIN_MASK]
    low_sel = weak_mask[:, _LOW_MASK]

    num_wk_t = (num_all[:, _MAIN_MASK] * wk_sel).sum(axis=1)
    den_wk_t = (w_all[:, _MAIN_MASK] * wk_sel).sum(axis=1)
    num_str_t = (num_all[:, _MAIN_MASK] * str_sel).sum(axis=1)
    den_str_t = (w_all[:, _MAIN_MASK] * str_sel).sum(axis=1)
    num_low_t = (num_all[:, _LOW_MASK] * low_sel).sum(axis=1)
    den_low_t = (w_all[:, _LOW_MASK] * low_sel).sum(axis=1)
    weak_bin_count = int(wk_sel.sum())

    # Unweighted weak-bin cosine phase agreement (all weak bins above energy floors share
    # unit weight so high-SNR separated transients do not mask quiet-bin mixture phase).
    cos_main = np.real(HA_m[:, _MAIN_MASK] * R_m[:, _MAIN_MASK].conj()) / (
        abs_ha[:, _MAIN_MASK] * abs_r[:, _MAIN_MASK] + 1e-24
    )
    num_unw_t = (cos_main * wk_sel).sum(axis=1)
    den_unw_t = wk_sel.sum(axis=1).astype(np.float64)

    # Per-bin median complex ratio L_med(f) on HA_base / R (before per-frame g(t)) removes
    # static bleed including 1 ms acoustic delay ramps; for independent stems and 1 ms mic
    # bleed, residual cos^2 collapses to ~0.500 while time-varying neural masks stay >0.515.
    ha_base_main = HA_base[:, _MAIN_MASK]
    r_main = R_m[:, _MAIN_MASK]
    L_med = np.zeros(ha_base_main.shape[1], dtype=np.complex128)
    valid_cols = wk_sel.sum(axis=0) >= 5
    if np.any(valid_cols):
        Z_sub = np.where(
            wk_sel[:, valid_cols],
            ha_base_main[:, valid_cols] / (r_main[:, valid_cols] + 1e-24),
            np.nan + 1j * np.nan,
        )
        L_med[valid_cols] = (
            np.nan_to_num(np.nanmedian(Z_sub.real, axis=0))
            + 1j * np.nan_to_num(np.nanmedian(Z_sub.imag, axis=0))
        )
    ha_base_dl = ha_base_main - L_med[None, :] * r_main
    cos_dl_base = np.real(ha_base_dl * r_main.conj()) / (
        np.abs(ha_base_dl) * abs_r[:, _MAIN_MASK] + 1e-24
    )
    num_cos2_t = ((cos_dl_base ** 2) * wk_sel).sum(axis=1)

    # Weak-bin static leak L(f) re-score: separates zero-lag static bleed or DIY
    # subtraction from time-varying neural separation masks.
    L_num = _smooth9((weak_mask * HA_m * R_m.conj()).sum(axis=0))
    L_den = _smooth9((weak_mask * (abs_r ** 2)).sum(axis=0))
    eps_L = 1e-12 * float(np.median(L_den[_MAIN_MASK])) + 1e-24
    L_filt = L_num / (L_den + eps_L)
    HA_deleak = HA_m - L_filt[None, :] * R_m
    num_lk_all, w_lk_all = _phase_agreement_terms(HA_deleak, R_m)
    num_leak_t = (num_lk_all[:, _MAIN_MASK] * wk_sel).sum(axis=1)
    den_leak_t = (w_lk_all[:, _MAIN_MASK] * wk_sel).sum(axis=1)

    # Regularized 4-band g(t, b) diagnostic for frequency-dependent dynamics
    g_4b = _fit_4band_gain(X_m, HA_base, g[:, 0])
    HA_4b = HA_base * g_4b
    R_4b = X_m - HA_4b
    ratio_4b = np.abs(HA_4b) / (np.abs(R_4b) + 1e-24)
    wk_4b_sel = ((ratio_4b < WEAK_RATIO) & (np.abs(R_4b) ** 2 > bin_r_floor)
                 & (np.abs(HA_4b) ** 2 > bin_ha_floor))[:, _MAIN_MASK]
    num_4b_all, w_4b_all = _phase_agreement_terms(HA_4b[:, _MAIN_MASK], R_4b[:, _MAIN_MASK])
    num_4b_t = (num_4b_all * wk_4b_sel).sum(axis=1)
    den_4b_t = (w_4b_all * wk_4b_sel).sum(axis=1)
    cos_4b = np.real(HA_4b[:, _MAIN_MASK] * R_4b[:, _MAIN_MASK].conj()) / (
        np.abs(HA_4b[:, _MAIN_MASK]) * np.abs(R_4b[:, _MAIN_MASK]) + 1e-24
    )
    num_unw_4b_t = (cos_4b * wk_4b_sel).sum(axis=1)
    den_unw_4b_t = wk_4b_sel.sum(axis=1).astype(np.float64)

    # Stereo side channel (reusing mono broadband g(t), gated by side energy)
    num_side_t = np.zeros(n_frames, dtype=np.float64)
    den_side_t = np.zeros(n_frames, dtype=np.float64)
    num_side_unw_t = np.zeros(n_frames, dtype=np.float64)
    den_side_unw_t = np.zeros(n_frames, dtype=np.float64)
    x_side_e = 0.0
    a_side_e = 0.0
    if xs is not None and as_ is not None:
        X_s = _stft(xs)
        A_s = _stft(as_)
        x_side_e = float((np.abs(X_s[:, _MAIN_MASK]) ** 2).sum())
        a_side_e = float((np.abs(A_s[:, _MAIN_MASK]) ** 2).sum())
        Ag_s = A_s * g
        mag2_s = np.abs(Ag_s) ** 2
        eps_s = 1e-12 * float(np.median(mag2_s.sum(axis=0))) + 1e-24
        H_s = _smooth9((X_s * Ag_s.conj()).sum(axis=0)) / (_smooth9(mag2_s.sum(axis=0)) + eps_s)
        HA_s = Ag_s * H_s[None, :]
        R_s = X_s - HA_s
        ratio_s = np.abs(HA_s) / (np.abs(R_s) + 1e-24)
        mean_xs_bin = x_side_e / max(1, n_frames * int(_MAIN_MASK.sum()))
        s_r_floor = max(1e-18, 1e-8 * mean_xs_bin)
        s_ha_floor = max(1e-20, 1e-11 * mean_xs_bin)
        wk_s_sel = ((ratio_s < WEAK_RATIO) & (np.abs(R_s) ** 2 > s_r_floor)
                    & (np.abs(HA_s) ** 2 > s_ha_floor))[:, _MAIN_MASK]
        num_s_all, w_s_all = _phase_agreement_terms(HA_s[:, _MAIN_MASK], R_s[:, _MAIN_MASK])
        num_side_t = (num_s_all * wk_s_sel).sum(axis=1)
        den_side_t = (w_s_all * wk_s_sel).sum(axis=1)
        cos_s = np.real(HA_s[:, _MAIN_MASK] * R_s[:, _MAIN_MASK].conj()) / (
            np.abs(HA_s[:, _MAIN_MASK]) * np.abs(R_s[:, _MAIN_MASK]) + 1e-24
        )
        num_side_unw_t = (cos_s * wk_s_sel).sum(axis=1)
        den_side_unw_t = wk_s_sel.sum(axis=1).astype(np.float64)

    return {
        "seg_start": seg_start,
        "seg_end": seg_start + len(X_seg) / RATE,
        "active_seconds": active_seconds,
        "x_main_e": x_main_e,
        "r_main_e": r_main_e,
        "ha_main_e": ha_main_e,
        "a_main_e": a_main_e,
        "x_side_e": x_side_e,
        "a_side_e": a_side_e,
        "weak_bin_count": weak_bin_count,
        "num_wk_t": num_wk_t,
        "den_wk_t": den_wk_t,
        "num_unw_t": num_unw_t,
        "den_unw_t": den_unw_t,
        "num_cos2_t": num_cos2_t,
        "num_str_t": num_str_t,
        "den_str_t": den_str_t,
        "num_low_t": num_low_t,
        "den_low_t": den_low_t,
        "num_leak_t": num_leak_t,
        "den_leak_t": den_leak_t,
        "num_4b_t": num_4b_t,
        "den_4b_t": den_4b_t,
        "num_unw_4b_t": num_unw_4b_t,
        "den_unw_4b_t": den_unw_4b_t,
        "num_side_t": num_side_t,
        "den_side_t": den_side_t,
        "num_side_unw_t": num_side_unw_t,
        "den_side_unw_t": den_side_unw_t,
    }


def _sliding_pool(num_t: np.ndarray, den_t: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    """Sliding sum over `win` frames returning `(scores, n_eff)` per window."""
    if len(den_t) < win:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    cs_n = np.concatenate([[0.0], np.cumsum(num_t)])
    cs_w = np.concatenate([[0.0], np.cumsum(den_t)])
    cs_w2 = np.concatenate([[0.0], np.cumsum(den_t ** 2)])
    n_win = cs_n[win:] - cs_n[:-win]
    w_win = cs_w[win:] - cs_w[:-win]
    w2_win = cs_w2[win:] - cs_w2[:-win]
    n_eff = np.divide(w_win ** 2, w2_win, out=np.zeros_like(w_win), where=w2_win > 0.0)
    scores = np.full_like(w_win, np.nan)
    valid = w_win > MIN_WEAK_WEIGHT
    scores[valid] = np.clip(n_win[valid] / w_win[valid], -1.0, 1.0)
    return scores, n_eff


def _classify_standalone_window(
    score: float | None,
    n_eff: float,
    side_score: float | None,
    side_neff: float,
    leak_score: float | None,
    mb_score: float | None = None,
    *,
    side_valid: bool,
) -> tuple[str, list[str]]:
    if score is None or n_eff < SECTION_MIN_NEFF:
        return "inconclusive", ["insufficient_support"]
    if score >= STANDALONE_SEP_MIN:
        if leak_score is None or leak_score < LEAK_RESCORE_MIN:
            return "inconclusive", ["static_bleed_or_subtraction"]
        if (mb_score is not None and (score - mb_score) >= MULTIBAND_DROP_MIN
                and mb_score < MULTIBAND_REAL_MAX):
            return "inconclusive", ["frequency_dependent_dynamics"]
        if side_valid and side_neff >= SECTION_MIN_SIDE_NEFF:
            if side_score is not None and side_score >= STANDALONE_SIDE_SEP_MIN:
                return "likely_separated", ["weak_bin_phase_agreement", "stereo_side_phase_agreement"]
            return "inconclusive", ["mono_side_disagreement"]
        return "likely_separated", ["weak_bin_phase_agreement"]
    if STANDALONE_REAL_MIN <= score <= STANDALONE_REAL_MAX:
        if side_valid and side_neff >= SECTION_MIN_SIDE_NEFF and side_score is not None:
            if not (STANDALONE_SIDE_REAL_MIN <= side_score <= STANDALONE_SIDE_REAL_MAX):
                return "inconclusive", ["elevated_stereo_side"]
        return "likely_real", ["independent_residual_phase"]
    if score < STANDALONE_REAL_MIN:
        return "inconclusive", ["negative_residual_phase"]
    return "inconclusive", ["borderline_phase_agreement"]


def _refine_flagged_span(
    i0: int,
    i1: int,
    num_t: np.ndarray,
    den_t: np.ndarray,
    *,
    signed: bool,
    edge_threshold: float,
) -> tuple[int, int]:
    """Locate the tightest elevated core `[r0, r1)` inside a flagged window union `[i0, i1)`
    using Kadane's maximum-sum subarray on `excess[t] = sgn * num_t[t] - edge_threshold * den_t[t]`.

    Clean frames (`pa < edge_threshold`) carry negative excess and are excluded even past
    isolated noise blips, so sub-threshold bursts cannot borrow adjacent clean frames to
    pad duration or N_eff. Callers enforce `SECTION_MIN_NEFF` and `MIN_DETECTABLE_GRAFT_SECONDS`.
    """
    if i1 <= i0:
        return i0, i1
    sgn = 1.0 if signed or float(num_t[i0:i1].sum()) >= 0.0 else -1.0
    excess = sgn * num_t[i0:i1] - edge_threshold * den_t[i0:i1]

    best_sum = -math.inf
    best_lo = 0
    best_hi = 0
    cur_sum = 0.0
    cur_lo = 0
    for idx, val in enumerate(excess):
        v = float(val)
        if cur_sum <= 0.0:
            cur_sum = v
            cur_lo = idx
        else:
            cur_sum += v
        if cur_sum > best_sum:
            best_sum = cur_sum
            best_lo = cur_lo
            best_hi = idx + 1

    if best_sum <= 0.0 or best_hi <= best_lo:
        return i0, i0

    lo, hi = i0 + best_lo, i0 + best_hi
    span_mean_w = float(den_t[lo:hi].mean()) if hi > lo else 0.0
    frame_w_floor = max(MIN_WEAK_WEIGHT, 0.02 * span_mean_w)
    while hi - lo > 1 and float(den_t[lo]) <= frame_w_floor:
        lo += 1
    while hi - lo > 1 and float(den_t[hi - 1]) <= frame_w_floor:
        hi -= 1
    return lo, hi


def _localize_standalone_sections(seg_data: dict, *, side_valid: bool) -> list[dict]:
    """Pool frame numerators and denominators over 2.5 s sliding windows inside one aligned
    segment to localize short grafts and separated passages without refitting H(f).

    Contiguous runs of flagged sliding windows cover the union of their contributing
    frames and trim clean leading/trailing margins; only trimmed spans meeting both
    `MIN_DETECTABLE_GRAFT_SECONDS` and `_classify_standalone_window(...) == 'likely_separated'`
    (including `SECTION_MIN_NEFF`) are emitted as separated sections.
    """
    num_wk = seg_data["num_wk_t"]
    den_wk = seg_data["den_wk_t"]
    num_side = seg_data["num_side_t"]
    den_side = seg_data["den_side_t"]
    num_leak = seg_data["num_leak_t"]
    den_leak = seg_data["den_leak_t"]
    num_4b = seg_data["num_4b_t"]
    den_4b = seg_data["den_4b_t"]
    n_frames = len(den_wk)
    win = max(4, int(round(SECTION_WINDOW_SECONDS / FRAME_STEP_SECONDS)))
    min_graft_frames = max(4, int(round(MIN_DETECTABLE_GRAFT_SECONDS / FRAME_STEP_SECONDS)))

    def _make_section(i0: int, i1: int, *, allow_separated: bool = False) -> dict:
        sl = slice(i0, i1)
        t_start = seg_data["seg_start"] if i0 == 0 else seg_data["seg_start"] + i0 * FRAME_STEP_SECONDS
        t_end = seg_data["seg_end"] if i1 == n_frames else seg_data["seg_start"] + i1 * FRAME_STEP_SECONDS
        score, n_eff = _pool_frames(num_wk[sl], den_wk[sl])
        side_score, side_neff = _pool_frames(num_side[sl], den_side[sl]) if side_valid else (None, 0.0)
        leak_score, _ = _pool_frames(num_leak[sl], den_leak[sl])
        mb_score, _ = _pool_frames(num_4b[sl], den_4b[sl])
        verdict, codes = _classify_standalone_window(
            score, n_eff, side_score, side_neff, leak_score, mb_score, side_valid=side_valid,
        )
        if verdict == "likely_separated" and (not allow_separated or (i1 - i0) < min_graft_frames):
            verdict = "inconclusive"
            codes = ["insufficient_support"]
        return {
            "_i0": i0,
            "_i1": i1,
            "start": _clean_float(t_start, 3),
            "end": _clean_float(t_end, 3),
            "verdict": verdict,
            "pa_wk": _clean_float(score, 4),
            "wk_side": _clean_float(side_score, 4) if side_valid and side_neff >= SECTION_MIN_SIDE_NEFF else None,
            "pa_wk_leak_rescored": _clean_float(leak_score, 4),
            "n_eff": _clean_float(n_eff, 2) if n_eff > 0 else None,
            "reason_codes": codes,
        }

    if n_frames < win:
        sec = _make_section(0, n_frames, allow_separated=True)
        sec.pop("_i0", None)
        sec.pop("_i1", None)
        return [sec]

    sc_wk, neff_wk = _sliding_pool(num_wk, den_wk, win)
    sc_side, neff_side = _sliding_pool(num_side, den_side, win) if side_valid else (None, None)
    sc_leak, _ = _sliding_pool(num_leak, den_leak, win)
    sc_4b, _ = _sliding_pool(num_4b, den_4b, win)

    n_win = len(sc_wk)
    win_labels: list[str] = []
    for i in range(n_win):
        s_wk = None if not math.isfinite(sc_wk[i]) else float(sc_wk[i])
        s_sd = None if (sc_side is None or not math.isfinite(sc_side[i])) else float(sc_side[i])
        n_sd = 0.0 if neff_side is None else float(neff_side[i])
        s_lk = None if not math.isfinite(sc_leak[i]) else float(sc_leak[i])
        s_4b = None if not math.isfinite(sc_4b[i]) else float(sc_4b[i])
        label, _ = _classify_standalone_window(
            s_wk, float(neff_wk[i]), s_sd, n_sd, s_lk, s_4b, side_valid=side_valid,
        )
        win_labels.append(label)

    # Merge overlapping flagged sliding windows into contiguous unions first, then locate
    # the elevated core with Kadane's algorithm. Reject refined spans below
    # MIN_DETECTABLE_GRAFT_SECONDS or failing _classify_standalone_window (incl. SECTION_MIN_NEFF).
    raw_unions: list[tuple[int, int]] = []
    for i in range(n_win):
        if win_labels[i] != "likely_separated":
            continue
        u0, u1 = i, min(n_frames, i + win)
        if raw_unions and u0 <= raw_unions[-1][1]:
            raw_unions[-1] = (raw_unions[-1][0], max(raw_unions[-1][1], u1))
        else:
            raw_unions.append((u0, u1))

    sep_spans: list[tuple[int, int]] = []
    for u0, u1 in raw_unions:
        r0, r1 = _refine_flagged_span(
            u0, u1, num_wk, den_wk, signed=True, edge_threshold=0.25,
        )
        if (r1 - r0) >= min_graft_frames and _make_section(r0, r1, allow_separated=True)["verdict"] == "likely_separated":
            if sep_spans and r0 <= sep_spans[-1][1]:
                sep_spans[-1] = (sep_spans[-1][0], max(sep_spans[-1][1], r1))
            else:
                sep_spans.append((r0, r1))

    # Assign non-separated frames from window center labels, then overlay confirmed separated spans
    half = win // 2
    frame_labels = ["inconclusive"] * n_frames
    for idx_w, label in enumerate(win_labels):
        frame_labels[idx_w + half] = "inconclusive" if label == "likely_separated" else label
    for k in range(half):
        frame_labels[k] = "inconclusive" if win_labels[0] == "likely_separated" else win_labels[0]
    for k in range(n_win + half, n_frames):
        frame_labels[k] = "inconclusive" if win_labels[-1] == "likely_separated" else win_labels[-1]
    for r0, r1 in sep_spans:
        for k in range(r0, r1):
            frame_labels[k] = "likely_separated"

    sections: list[dict] = []
    run_start = 0
    for idx in range(1, n_frames + 1):
        if idx < n_frames and frame_labels[idx] == frame_labels[run_start]:
            continue
        allow_sep = frame_labels[run_start] == "likely_separated"
        sections.append(_make_section(run_start, idx, allow_separated=allow_sep))
        run_start = idx

    # Absorb brief (< 0.5 s) low-support transition slivers sitting between identical
    # verdicts, and collapse adjacent sections whose verdicts match.
    changed = True
    while changed and len(sections) > 1:
        changed = False
        idx_s = 0
        while idx_s < len(sections):
            if idx_s + 1 < len(sections) and sections[idx_s]["verdict"] == sections[idx_s + 1]["verdict"]:
                allow_sep = sections[idx_s]["verdict"] == "likely_separated"
                sections[idx_s] = _make_section(
                    sections[idx_s]["_i0"], sections[idx_s + 1]["_i1"], allow_separated=allow_sep,
                )
                del sections[idx_s + 1]
                changed = True
                continue
            if (0 < idx_s < len(sections) - 1
                    and sections[idx_s]["verdict"] == "inconclusive"
                    and "insufficient_support" in sections[idx_s]["reason_codes"]
                    and (sections[idx_s]["_i1"] - sections[idx_s]["_i0"]) * FRAME_STEP_SECONDS < 0.5
                    and sections[idx_s - 1]["verdict"] == sections[idx_s + 1]["verdict"]):
                allow_sep = sections[idx_s - 1]["verdict"] == "likely_separated"
                sections[idx_s - 1] = _make_section(
                    sections[idx_s - 1]["_i0"], sections[idx_s + 1]["_i1"], allow_separated=allow_sep,
                )
                del sections[idx_s:idx_s + 2]
                changed = True
                break
            idx_s += 1

    for sec in sections:
        sec.pop("_i0", None)
        sec.pop("_i1", None)
    return sections


def _empty_standalone_measurements() -> dict:
    return {
        "pa_wk": None,
        "wk_side": None,
        "pa_wk_unw": None,
        "wk_side_unw": None,
        "pa_wk_unw_multiband": None,
        "pa_wk_deleak_cos2": None,
        "pa_str": None,
        "wk_low": None,
        "pa_wk_multiband": None,
        "pa_wk_leak_rescored": None,
        "n_eff": None,
        "n_eff_side": None,
        "active_seconds": None,
        "weak_bin_share": None,
        "residual_ratio": None,
        "side_valid": False,
    }


def _detect_standalone_from_aligned(
    X: np.ndarray,
    A_aligned: np.ndarray,
    alignment: align.Alignment,
    *,
    candidate_name: str,
    reference_info: dict | None,
) -> ProvenanceResult:
    """Core standalone detector given pre-computed alignment and warped candidate."""
    role_mapping = {candidate_name: infer_role(candidate_name) if candidate_name != "candidate" else "candidate"}
    confounders: dict = {
        "silent_input": False,
        "low_alignment_coherence": False,
        "partial_alignment_coverage": False,
        "ambiguous_alignment": bool(alignment.ambiguous),
        "candidate_matches_mix": False,
        "insufficient_active_duration": False,
        "insufficient_support": False,
        "static_bleed_or_subtraction": False,
        "frequency_dependent_dynamics": False,
        "mono_side_unavailable": False,
        "localized_separation": False,
    }

    if not alignment.coherent:
        confounders["low_alignment_coherence"] = True
        incoh_sections = [{
            "start": _clean_float(seg.start, 3),
            "end": _clean_float(seg.end, 3),
            "verdict": "inconclusive",
            "pa_wk": None,
            "wk_side": None,
            "pa_wk_leak_rescored": None,
            "n_eff": None,
            "reason_codes": ["low_alignment_coherence"],
        } for seg in alignment.segments]
        return ProvenanceResult(
            mode="standalone",
            verdict="inconclusive",
            reason_codes=["low_alignment_coherence"],
            role_mapping=role_mapping,
            measurements=_empty_standalone_measurements(),
            confounders=confounders,
            sections=incoh_sections,
            alignment=alignment.to_dict(),
            reference=reference_info,
        )

    # Fit H(f) and g(t) per coherent aligned segment; record incoherent segments as
    # inconclusive sections so skipped spans are never hidden.
    seg_results: list[dict] = []
    skipped_sections: list[dict] = []
    for seg in alignment.segments:
        if not seg.coherent:
            skipped_sections.append({
                "start": _clean_float(seg.start, 3),
                "end": _clean_float(seg.end, 3),
                "verdict": "inconclusive",
                "pa_wk": None,
                "wk_side": None,
                "pa_wk_leak_rescored": None,
                "n_eff": None,
                "reason_codes": ["low_alignment_coherence"],
            })
            continue
        s_idx = max(0, int(round(seg.start * RATE)))
        e_idx = min(len(X), len(A_aligned), int(round(seg.end * RATE)))
        if e_idx - s_idx < N_FFT:
            continue
        res = _standalone_segment(X[s_idx:e_idx], A_aligned[s_idx:e_idx], s_idx / RATE)
        if res is not None:
            seg_results.append(res)

    if not seg_results:
        confounders["insufficient_support"] = True
        return ProvenanceResult(
            mode="standalone",
            verdict="inconclusive",
            reason_codes=["insufficient_support"],
            role_mapping=role_mapping,
            measurements=_empty_standalone_measurements(),
            confounders=confounders,
            sections=skipped_sections,
            alignment=alignment.to_dict(),
            reference=reference_info,
        )

    active_seconds = sum(s["active_seconds"] for s in seg_results)
    x_main_e = sum(s["x_main_e"] for s in seg_results)
    r_main_e = sum(s["r_main_e"] for s in seg_results)
    ha_main_e = sum(s["ha_main_e"] for s in seg_results)
    a_main_e = sum(s["a_main_e"] for s in seg_results)
    x_side_e = sum(s["x_side_e"] for s in seg_results)
    a_side_e = sum(s["a_side_e"] for s in seg_results)
    weak_bin_count = sum(s["weak_bin_count"] for s in seg_results)

    residual_ratio = r_main_e / (x_main_e + 1e-24) if x_main_e > 0 else None
    candidate_ratio = ha_main_e / (x_main_e + 1e-24) if x_main_e > 0 else 0.0

    num_wk = np.concatenate([s["num_wk_t"] for s in seg_results])
    den_wk = np.concatenate([s["den_wk_t"] for s in seg_results])
    num_unw = np.concatenate([s["num_unw_t"] for s in seg_results])
    den_unw = np.concatenate([s["den_unw_t"] for s in seg_results])
    num_cos2 = np.concatenate([s["num_cos2_t"] for s in seg_results])
    num_str = np.concatenate([s["num_str_t"] for s in seg_results])
    den_str = np.concatenate([s["den_str_t"] for s in seg_results])
    num_low = np.concatenate([s["num_low_t"] for s in seg_results])
    den_low = np.concatenate([s["den_low_t"] for s in seg_results])
    num_leak = np.concatenate([s["num_leak_t"] for s in seg_results])
    den_leak = np.concatenate([s["den_leak_t"] for s in seg_results])
    num_4b = np.concatenate([s["num_4b_t"] for s in seg_results])
    den_4b = np.concatenate([s["den_4b_t"] for s in seg_results])
    num_unw_4b = np.concatenate([s["num_unw_4b_t"] for s in seg_results])
    den_unw_4b = np.concatenate([s["den_unw_4b_t"] for s in seg_results])
    num_side = np.concatenate([s["num_side_t"] for s in seg_results])
    den_side = np.concatenate([s["den_side_t"] for s in seg_results])
    num_side_unw = np.concatenate([s["num_side_unw_t"] for s in seg_results])
    den_side_unw = np.concatenate([s["den_side_unw_t"] for s in seg_results])

    pa_wk, n_eff = _pool_frames(num_wk, den_wk)
    pa_wk_unw, _ = _pool_frames(num_unw, den_unw)
    pa_wk_deleak_cos2, _ = _pool_frames(num_cos2, den_unw)
    pa_str, _ = _pool_frames(num_str, den_str)
    wk_low, _ = _pool_frames(num_low, den_low)
    pa_wk_leak, _ = _pool_frames(num_leak, den_leak)
    pa_wk_4b, _ = _pool_frames(num_4b, den_4b)
    pa_wk_unw_4b, _ = _pool_frames(num_unw_4b, den_unw_4b)

    # Gate stereo side by both side-to-mid energy ratio and effective frame support so
    # mono stems do not score codec noise on (L - R) / 2.
    side_energy_ok = (
        a_main_e > 0.0 and x_main_e > 0.0
        and (a_side_e / a_main_e) >= MIN_SIDE_ENERGY_RATIO
        and (x_side_e / x_main_e) >= MIN_SIDE_ENERGY_RATIO
    )
    raw_wk_side, n_eff_side = _pool_frames(num_side, den_side) if side_energy_ok else (None, 0.0)
    raw_wk_side_unw, _ = _pool_frames(num_side_unw, den_side_unw) if side_energy_ok else (None, 0.0)
    side_valid = side_energy_ok and raw_wk_side is not None and n_eff_side >= MIN_SIDE_NEFF
    wk_side = raw_wk_side if side_valid else None
    wk_side_unw = raw_wk_side_unw if side_valid else None
    if not side_valid:
        confounders["mono_side_unavailable"] = True

    weak_bin_share = float(den_wk.sum()) / (ha_main_e + 1e-24) if ha_main_e > 0 else None

    measurements = {
        "pa_wk": _clean_float(pa_wk, 4),
        "wk_side": _clean_float(wk_side, 4),
        "pa_wk_unw": _clean_float(pa_wk_unw, 4),
        "wk_side_unw": _clean_float(wk_side_unw, 4),
        "pa_wk_unw_multiband": _clean_float(pa_wk_unw_4b, 4),
        "pa_wk_deleak_cos2": _clean_float(pa_wk_deleak_cos2, 4),
        "pa_str": _clean_float(pa_str, 4),
        "wk_low": _clean_float(wk_low, 4),
        "pa_wk_multiband": _clean_float(pa_wk_4b, 4),
        "pa_wk_leak_rescored": _clean_float(pa_wk_leak, 4),
        "n_eff": _clean_float(n_eff, 2) if n_eff > 0 else None,
        "n_eff_side": _clean_float(n_eff_side, 2) if (side_energy_ok and n_eff_side > 0) else None,
        "active_seconds": _clean_float(active_seconds, 3),
        "weak_bin_share": _clean_float(weak_bin_share, 4),
        "residual_ratio": _clean_float(residual_ratio, 4),
        "side_valid": bool(side_valid),
    }

    # Pre-verdict validity gates (including weak_bin_share, which rejects processed/clipped
    # copies of the mix and half-mix + noise candidates where no distinct residual part exists).
    gate_reasons: list[str] = []
    if residual_ratio is None or residual_ratio < MIN_RESIDUAL_RATIO:
        confounders["candidate_matches_mix"] = True
        gate_reasons.append("candidate_matches_mix")
    elif weak_bin_share is None or weak_bin_share < MIN_WEAK_BIN_SHARE:
        if residual_ratio < 0.25:
            confounders["candidate_matches_mix"] = True
            gate_reasons.append("candidate_matches_mix")
        else:
            confounders["insufficient_support"] = True
            gate_reasons.append("insufficient_weak_bin_energy")
    if candidate_ratio < MIN_CANDIDATE_RATIO:
        confounders["insufficient_support"] = True
        gate_reasons.append("insufficient_candidate_energy")
    if active_seconds < MIN_ACTIVE_SECONDS:
        confounders["insufficient_active_duration"] = True
        gate_reasons.append("insufficient_active_duration")
    if pa_wk is None or n_eff < MIN_NEFF or weak_bin_count < MIN_WEAK_BINS:
        confounders["insufficient_support"] = True
        gate_reasons.append("insufficient_support")

    if gate_reasons:
        return ProvenanceResult(
            mode="standalone",
            verdict="inconclusive",
            reason_codes=gate_reasons,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=skipped_sections,
            alignment=alignment.to_dict(),
            reference=reference_info,
        )

    # Localize short grafts and separated passages via 2.5 s sliding-window pooling
    sections: list[dict] = list(skipped_sections)
    for s_data in seg_results:
        sections.extend(_localize_standalone_sections(s_data, side_valid=side_valid))
    sections.sort(key=lambda s: (s["start"] if s["start"] is not None else 0.0))

    partial_coverage = (
        alignment.coverage is not None and alignment.coverage < MIN_ALIGNMENT_COVERAGE
    )
    if partial_coverage:
        confounders["partial_alignment_coverage"] = True

    # Confounder checks before emitting a verdict
    if pa_wk >= 0.20 and (pa_wk_leak is None or pa_wk_leak < LEAK_RESCORE_MIN):
        confounders["static_bleed_or_subtraction"] = True
        return ProvenanceResult(
            mode="standalone",
            verdict="inconclusive",
            reason_codes=["static_bleed_or_subtraction"],
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=alignment.to_dict(),
            reference=reference_info,
        )

    if (pa_wk >= 0.14 and pa_wk_4b is not None
            and (pa_wk - pa_wk_4b) >= MULTIBAND_DROP_MIN and pa_wk_4b < MULTIBAND_REAL_MAX):
        confounders["frequency_dependent_dynamics"] = True
        return ProvenanceResult(
            mode="standalone",
            verdict="inconclusive",
            reason_codes=["frequency_dependent_dynamics"],
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=alignment.to_dict(),
            reference=reference_info,
        )

    # Global verdict with 0.12..0.30 gray zone and stereo-side confirmation when valid
    if pa_wk >= STANDALONE_SEP_MIN:
        if side_valid:
            if wk_side is not None and wk_side >= STANDALONE_SIDE_SEP_MIN:
                codes = ["weak_bin_phase_agreement", "stereo_side_phase_agreement"]
                if partial_coverage:
                    codes.append("partial_alignment_coverage")
                return ProvenanceResult(
                    mode="standalone",
                    verdict="likely_separated",
                    reason_codes=codes,
                    role_mapping=role_mapping,
                    measurements=measurements,
                    confounders=confounders,
                    sections=sections,
                    alignment=alignment.to_dict(),
                    reference=reference_info,
                )
            return ProvenanceResult(
                mode="standalone",
                verdict="inconclusive",
                reason_codes=["mono_side_disagreement"],
                role_mapping=role_mapping,
                measurements=measurements,
                confounders=confounders,
                sections=sections,
                alignment=alignment.to_dict(),
                reference=reference_info,
            )
        codes = ["weak_bin_phase_agreement"]
        if partial_coverage:
            codes.append("partial_alignment_coverage")
        return ProvenanceResult(
            mode="standalone",
            verdict="likely_separated",
            reason_codes=codes,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=alignment.to_dict(),
            reference=reference_info,
        )

    if pa_wk < STANDALONE_REAL_MIN:
        return ProvenanceResult(
            mode="standalone",
            verdict="inconclusive",
            reason_codes=["negative_residual_phase"],
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=alignment.to_dict(),
            reference=reference_info,
        )

    # Unweighted weak-bin separation confirmation: catches high-SDR complex-mask outputs
    # (Stem Fission Small on Temperature, Whine Up, Bottom Bitch, Revolving door) whose
    # clean loud transients dilute quadratic pa_wk while quiet bins keep strong mixture
    # phase. Static zero-lag bleed at -40..-20 dB gives negative pa_wk_leak_rescored
    # (-0.09 to -0.16), so requiring pa_wk_leak >= STANDALONE_UNW_LEAK_MIN blocks it.
    if (pa_wk_unw is not None and pa_wk_unw >= STANDALONE_UNW_SEP_MIN
            and (pa_wk_unw_4b is None or pa_wk_unw_4b >= STANDALONE_UNW_4B_SEP_MIN)
            and pa_wk_deleak_cos2 is not None
            and pa_wk_deleak_cos2 >= STANDALONE_UNW_DELEAK_COS2_SEP_MIN):
        if pa_wk_leak is None or pa_wk_leak < STANDALONE_UNW_LEAK_MIN:
            confounders["static_bleed_or_subtraction"] = True
            return ProvenanceResult(
                mode="standalone",
                verdict="inconclusive",
                reason_codes=["static_bleed_or_subtraction"],
                role_mapping=role_mapping,
                measurements=measurements,
                confounders=confounders,
                sections=sections,
                alignment=alignment.to_dict(),
                reference=reference_info,
            )
        if side_valid:
            if wk_side_unw is not None and wk_side_unw >= STANDALONE_UNW_SIDE_SEP_MIN:
                codes = ["quiet_bin_phase_agreement", "stereo_side_phase_agreement"]
                if partial_coverage:
                    codes.append("partial_alignment_coverage")
                return ProvenanceResult(
                    mode="standalone",
                    verdict="likely_separated",
                    reason_codes=codes,
                    role_mapping=role_mapping,
                    measurements=measurements,
                    confounders=confounders,
                    sections=sections,
                    alignment=alignment.to_dict(),
                    reference=reference_info,
                )
            return ProvenanceResult(
                mode="standalone",
                verdict="inconclusive",
                reason_codes=["mono_side_disagreement"],
                role_mapping=role_mapping,
                measurements=measurements,
                confounders=confounders,
                sections=sections,
                alignment=alignment.to_dict(),
                reference=reference_info,
            )
        codes = ["quiet_bin_phase_agreement"]
        if partial_coverage:
            codes.append("partial_alignment_coverage")
        return ProvenanceResult(
            mode="standalone",
            verdict="likely_separated",
            reason_codes=codes,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=alignment.to_dict(),
            reference=reference_info,
        )

    # Check whether an otherwise clean global score hides a localized separated graft
    flagged_sections = [s for s in sections if s["verdict"] == "likely_separated"]
    if flagged_sections:
        confounders["localized_separation"] = True
        codes = ["localized_separation"]
        if partial_coverage:
            codes.append("partial_alignment_coverage")
        return ProvenanceResult(
            mode="standalone",
            verdict="inconclusive",
            reason_codes=codes,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=alignment.to_dict(),
            reference=reference_info,
        )

    # Require high coherent coverage (and unambiguous alignment) before issuing likely_real
    if partial_coverage:
        return ProvenanceResult(
            mode="standalone",
            verdict="inconclusive",
            reason_codes=["partial_alignment_coverage"],
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=alignment.to_dict(),
            reference=reference_info,
        )
    if alignment.ambiguous:
        return ProvenanceResult(
            mode="standalone",
            verdict="inconclusive",
            reason_codes=["ambiguous_alignment"],
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=alignment.to_dict(),
            reference=reference_info,
        )

    if pa_wk <= STANDALONE_REAL_MAX:
        # Gate likely_real on unweighted weak-bin phase agreement and residual cos^2 after
        # per-bin median L(f) subtraction: blocks high-SDR separations (Stem Fission Small
        # and Large on Temperature, Whine Up, Rockabye, Big Up, Revolving door, SPEED LIMIT)
        # while preserving genuine Official stems (0/843 lost) and 1 ms acoustic mic bleed.
        unw_elev = (
            pa_wk_unw is not None and pa_wk_unw > STANDALONE_UNW_REAL_MAX
            and (pa_wk_unw_4b is None or pa_wk_unw_4b > STANDALONE_UNW_4B_REAL_MAX)
            and pa_wk_deleak_cos2 is not None and pa_wk_deleak_cos2 > STANDALONE_DELEAK_COS2_MIN
        )
        bimodal_elev = (
            pa_wk_deleak_cos2 is not None and pa_wk_deleak_cos2 >= STANDALONE_DELEAK_COS2_HARD
            and pa_wk >= 0.05
        )
        if unw_elev or bimodal_elev:
            return ProvenanceResult(
                mode="standalone",
                verdict="inconclusive",
                reason_codes=["quiet_bin_phase_agreement"],
                role_mapping=role_mapping,
                measurements=measurements,
                confounders=confounders,
                sections=sections,
                alignment=alignment.to_dict(),
                reference=reference_info,
            )
        if side_valid and wk_side is not None:
            if not (STANDALONE_SIDE_REAL_MIN <= wk_side <= STANDALONE_SIDE_REAL_MAX):
                return ProvenanceResult(
                    mode="standalone",
                    verdict="inconclusive",
                    reason_codes=["elevated_stereo_side"],
                    role_mapping=role_mapping,
                    measurements=measurements,
                    confounders=confounders,
                    sections=sections,
                    alignment=alignment.to_dict(),
                    reference=reference_info,
                )
        return ProvenanceResult(
            mode="standalone",
            verdict="likely_real",
            reason_codes=["independent_residual_phase"],
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=alignment.to_dict(),
            reference=reference_info,
        )

    return ProvenanceResult(
        mode="standalone",
        verdict="inconclusive",
        reason_codes=["borderline_phase_agreement"],
        role_mapping=role_mapping,
        measurements=measurements,
        confounders=confounders,
        sections=sections,
        alignment=alignment.to_dict(),
        reference=reference_info,
    )


def detect_standalone(
    candidate: np.ndarray,
    mix: np.ndarray,
    rate: int,
    *,
    candidate_name: str = "candidate",
    reference_info: dict | None = None,
    align_drift: bool = True,
    min_coherence: float = align.COHERENCE_MIN,
    min_coherence_ratio: float = align.COHERENCE_RATIO_MIN,
) -> ProvenanceResult:
    """Test a single candidate stem against a reference mix.

    Tracks local delay and warps out clock drift before fitting the alternating H(f) and
    broadband g(t) model. Validity and confounder gates run before any verdict is issued.
    """
    A = _to_16k(candidate, rate, "candidate")
    X = _to_16k(mix, rate, "mix")
    role_mapping = {candidate_name: infer_role(candidate_name) if candidate_name != "candidate" else "candidate"}

    xm_raw, _ = _mid_side(X)
    am_raw, _ = _mid_side(A)
    if _rms(xm_raw) < MIN_SIGNAL_RMS or _rms(am_raw) < MIN_SIGNAL_RMS or len(X) < N_FFT or len(A) < N_FFT:
        return ProvenanceResult(
            mode="standalone",
            verdict="inconclusive",
            reason_codes=["silent_input"],
            role_mapping=role_mapping,
            measurements=_empty_standalone_measurements(),
            confounders={
                "silent_input": True,
                "low_alignment_coherence": False,
                "partial_alignment_coverage": False,
                "ambiguous_alignment": False,
                "candidate_matches_mix": False,
                "insufficient_active_duration": False,
                "insufficient_support": False,
                "static_bleed_or_subtraction": False,
                "frequency_dependent_dynamics": False,
                "mono_side_unavailable": False,
                "localized_separation": False,
            },
            sections=[],
            alignment=None,
            reference=reference_info,
        )

    if align_drift:
        alignment, A_aligned = align.track_alignment(
            X, A, RATE, min_coherence=min_coherence, min_coherence_ratio=min_coherence_ratio,
        )
    else:
        n = min(len(X), len(A))
        X = X[:n]
        A_aligned = A[:n]
        coh, ratio = align.alignment_coherence(X, A_aligned, RATE)
        ok = (coh is not None and ratio is not None
              and coh >= min_coherence and ratio >= min_coherence_ratio)
        seg = align.AlignmentSegment(
            start=0.0, end=n / RATE,
            offset_samples=0.0 if ok else None,
            offset_ms=0.0 if ok else None,
            drift_ppm=0.0 if ok else None,
            coherence=coh, coherence_ratio=ratio, coherent=ok, points=0, residual_ms=None, rate=RATE,
        )
        cov = 1.0 if ok else 0.0
        alignment = align.Alignment(rate=RATE, segments=[seg], coherence=coh, coherence_ratio=ratio,
                                    coherent=ok, coverage=cov, ambiguous=False)

    return _detect_standalone_from_aligned(
        X, A_aligned, alignment, candidate_name=candidate_name, reference_info=reference_info,
    )


def _pair_leak_rescore(Am: np.ndarray, Bm: np.ndarray, *, sign: float = 1.0) -> float | None:
    """Two-way 9-bin smooth static-leak L(f) re-score on aligned STFTs in the main band.

    A shared dry bus copy (e.g. Other += c * Drums) or static acoustic mic bleed collapses
    near zero after subtracting smooth9 L(f), whereas a time-varying neural separation mask
    keeps directional agreement (`sign * score`) in at least one direction.
    """
    if len(Am) < 2 or len(Bm) < 2:
        return None
    mag_b2 = (np.abs(Bm) ** 2).sum(axis=0)
    eps_b = 1e-12 * float(np.median(mag_b2[_MAIN_MASK])) + 1e-24
    L_ab = _smooth9((Am * Bm.conj()).sum(axis=0)) / (_smooth9(mag_b2) + eps_b)
    na1, wa1 = _phase_agreement_terms((Am - L_ab[None, :] * Bm)[:, _MAIN_MASK], Bm[:, _MAIN_MASK])
    sc1, _ = _pool_frames(na1.sum(axis=1), wa1.sum(axis=1))

    mag_a2 = (np.abs(Am) ** 2).sum(axis=0)
    eps_a = 1e-12 * float(np.median(mag_a2[_MAIN_MASK])) + 1e-24
    L_ba = _smooth9((Bm * Am.conj()).sum(axis=0)) / (_smooth9(mag_a2) + eps_a)
    na2, wa2 = _phase_agreement_terms(Am[:, _MAIN_MASK], (Bm - L_ba[None, :] * Am)[:, _MAIN_MASK])
    sc2, _ = _pool_frames(na2.sum(axis=1), wa2.sum(axis=1))

    cands = [v for v in (sc1, sc2) if v is not None]
    if not cands:
        return None
    return max(cands) if sign >= 0.0 else min(cands)


def _pair_unw_leak_rescore(
    Am: np.ndarray,
    Bm: np.ndarray,
    bin_ok: np.ndarray,
    *,
    sign: float = 1.0,
) -> float | None:
    """Two-way 9-bin smooth static-leak L(f) re-score on unweighted main-band cosines."""
    if len(Am) < 2 or len(Bm) < 2 or not np.any(bin_ok):
        return None
    abs_a = np.abs(Am[:, _MAIN_MASK])
    abs_b = np.abs(Bm[:, _MAIN_MASK])
    den_t = bin_ok.sum(axis=1).astype(np.float64)

    mag_b2 = (np.abs(Bm) ** 2).sum(axis=0)
    eps_b = 1e-12 * float(np.median(mag_b2[_MAIN_MASK])) + 1e-24
    L_ab = _smooth9((Am * Bm.conj()).sum(axis=0)) / (_smooth9(mag_b2) + eps_b)
    A_dl = (Am - L_ab[None, :] * Bm)[:, _MAIN_MASK]
    c1 = np.real(A_dl * Bm[:, _MAIN_MASK].conj()) / (np.abs(A_dl) * abs_b + 1e-24)
    sc1, _ = _pool_frames((c1 * bin_ok).sum(axis=1), den_t)

    mag_a2 = (np.abs(Am) ** 2).sum(axis=0)
    eps_a = 1e-12 * float(np.median(mag_a2[_MAIN_MASK])) + 1e-24
    L_ba = _smooth9((Bm * Am.conj()).sum(axis=0)) / (_smooth9(mag_a2) + eps_a)
    B_dl = (Bm - L_ba[None, :] * Am)[:, _MAIN_MASK]
    c2 = np.real(Am[:, _MAIN_MASK] * B_dl.conj()) / (abs_a * np.abs(B_dl) + 1e-24)
    sc2, _ = _pool_frames((c2 * bin_ok).sum(axis=1), den_t)

    cands = [v for v in (sc1, sc2) if v is not None]
    if not cands:
        return None
    return max(cands) if sign >= 0.0 else min(cands)


def _pair_metrics(A: np.ndarray, B: np.ndarray) -> dict:
    """Direct signed phase agreement between two time-aligned stems on mono, side, and <400 Hz,
    plus a pairwise static-leak L(f) re-score to distinguish shared dry buses from neural masks.
    """
    n = min(len(A), len(B))
    A = A[:n]
    B = B[:n]
    am, as_ = _mid_side(A)
    bm, bs = _mid_side(B)
    Am, Bm = _stft(am), _stft(bm)
    n_frames = len(Am)
    empty = {
        "pa": None, "pa_side": None, "pa_low": None, "pa_leak_rescored": None,
        "pa_unw": None, "pa_side_unw": None, "pa_unw_leak_rescored": None,
        "n_eff": None, "n_eff_side": None, "active_seconds": 0.0,
        "side_valid": False, "a_active": False, "b_active": False,
        "num_t": np.zeros(0), "den_t": np.zeros(0),
        "num_side_t": np.zeros(0), "den_side_t": np.zeros(0),
    }
    if n_frames < 2:
        return empty

    ea_full = (np.abs(Am) ** 2).sum(axis=1)
    eb_full = (np.abs(Bm) ** 2).sum(axis=1)
    ea = (np.abs(Am[:, _MAIN_MASK]) ** 2).sum(axis=1)
    eb = (np.abs(Bm[:, _MAIN_MASK]) ** 2).sum(axis=1)
    a_m_e = float(ea.sum())
    b_m_e = float(eb.sum())
    a_full_e = float(ea_full.sum())
    b_full_e = float(eb_full.sum())

    # Require genuine in-band (1-7 kHz) energy rather than Hann-window sidelobes of
    # pure low-frequency tones.
    a_inband_rms = math.sqrt(a_m_e / max(1, n_frames * N_FFT))
    b_inband_rms = math.sqrt(b_m_e / max(1, n_frames * N_FFT))
    a_active = a_inband_rms >= MIN_SIGNAL_RMS and (a_m_e / (a_full_e + 1e-24)) >= MIN_MAIN_BAND_SHARE
    b_active = b_inband_rms >= MIN_SIGNAL_RMS and (b_m_e / (b_full_e + 1e-24)) >= MIN_MAIN_BAND_SHARE

    if not (a_active and b_active):
        empty["a_active"] = a_active
        empty["b_active"] = b_active
        return empty

    # Active overlapping duration in 1-7 kHz using absolute energy floors
    e_min = np.minimum(ea, eb)
    max_em = float(e_min.max()) if e_min.size else 0.0
    abs_floor = (MIN_SIGNAL_RMS ** 2) * N_FFT
    act = (e_min > max(abs_floor, 0.01 * float(np.percentile(e_min, 95)))
           if max_em > abs_floor else np.zeros(n_frames, dtype=bool))
    active_seconds = float(act.sum()) * FRAME_STEP_SECONDS

    # Exact Parseval energy for MIN_SIGNAL_RMS (-80 dBFS) on a 1,600-sample Hann STFT:
    # sum(|X[k]|^2) ≈ (3/16) * N_FFT^2 * rms^2. Zero out frames where either stem sits at
    # the codec/digital silence floor so silent rests (Lover Girl 0:51-0:54 at -103 dB,
    # Back to Black 0:00-0:15 at -95 dB) cannot be normalized by 2.5 s sliding windows.
    frame_e_floor = (3.0 / 16.0) * (N_FFT ** 2) * (MIN_SIGNAL_RMS ** 2)
    frame_active = (ea >= frame_e_floor) & (eb >= frame_e_floor)

    num_all, w_all = _phase_agreement_terms(Am, Bm)
    num_t = np.where(frame_active, num_all[:, _MAIN_MASK].sum(axis=1), 0.0)
    den_t = np.where(frame_active, w_all[:, _MAIN_MASK].sum(axis=1), 0.0)
    num_low_t = num_all[:, _LOW_MASK].sum(axis=1)
    den_low_t = w_all[:, _LOW_MASK].sum(axis=1)

    raw_pa, n_eff = _pool_frames(num_t, den_t)
    pa_low, _ = _pool_frames(num_low_t, den_low_t)

    Am_active = Am * frame_active[:, None]
    Bm_active = Bm * frame_active[:, None]

    # Pairwise static-leak L(f) re-score: a shared dry bus copy (e.g. Other += c * Drums)
    # or common static send collapses to ~0 after subtracting smooth9 L(f), whereas a
    # time-varying neural separation mask stays positive in at least one direction.
    pa_leak_rescored = None
    pa_unw = None
    pa_unw_leak_rescored = None
    if raw_pa is not None and n_eff >= MIN_PAIR_NEFF and active_seconds >= MIN_ACTIVE_SECONDS:
        pa_leak_rescored = _pair_leak_rescore(Am_active, Bm_active, sign=1.0)
        abs_am = np.abs(Am[:, _MAIN_MASK])
        abs_bm = np.abs(Bm[:, _MAIN_MASK])
        mean_a2 = float((abs_am ** 2).mean())
        mean_b2 = float((abs_bm ** 2).mean())
        bin_ok = (
            frame_active[:, None]
            & (abs_am ** 2 > max(1e-20, 1e-10 * mean_a2))
            & (abs_bm ** 2 > max(1e-20, 1e-10 * mean_b2))
        )
        cos_ab = np.real(Am[:, _MAIN_MASK] * Bm[:, _MAIN_MASK].conj()) / (abs_am * abs_bm + 1e-24)
        raw_pa_unw, n_eff_unw = _pool_frames((cos_ab * bin_ok).sum(axis=1), bin_ok.sum(axis=1).astype(np.float64))
        if raw_pa_unw is not None and n_eff_unw >= MIN_PAIR_NEFF:
            pa_unw = raw_pa_unw
            pa_unw_leak_rescored = _pair_unw_leak_rescore(Am_active, Bm_active, bin_ok, sign=1.0)

    num_side_t = np.zeros(n_frames, dtype=np.float64)
    den_side_t = np.zeros(n_frames, dtype=np.float64)
    side_valid = False
    pa_side = None
    pa_side_unw = None
    n_eff_side: float | None = None
    if as_ is not None and bs is not None:
        As, Bs = _stft(as_), _stft(bs)
        a_s_e = float((np.abs(As[:, _MAIN_MASK]) ** 2).sum())
        b_s_e = float((np.abs(Bs[:, _MAIN_MASK]) ** 2).sum())
        if (a_m_e > 0 and b_m_e > 0
                and a_s_e / a_m_e >= MIN_SIDE_ENERGY_RATIO
                and b_s_e / b_m_e >= MIN_SIDE_ENERGY_RATIO):
            ns_all, ws_all = _phase_agreement_terms(As[:, _MAIN_MASK], Bs[:, _MAIN_MASK])
            num_side_t = np.where(frame_active, ns_all.sum(axis=1), 0.0)
            den_side_t = np.where(frame_active, ws_all.sum(axis=1), 0.0)
            raw_side, side_neff_val = _pool_frames(num_side_t, den_side_t)
            n_eff_side = side_neff_val if side_neff_val > 0 else None
            if raw_side is not None and side_neff_val >= MIN_PAIR_NEFF and active_seconds >= MIN_ACTIVE_SECONDS:
                pa_side = raw_side
                side_valid = True
                abs_as = np.abs(As[:, _MAIN_MASK])
                abs_bs = np.abs(Bs[:, _MAIN_MASK])
                bin_ok_s = (
                    frame_active[:, None]
                    & (abs_as ** 2 > max(1e-20, 1e-10 * float((abs_as ** 2).mean())))
                    & (abs_bs ** 2 > max(1e-20, 1e-10 * float((abs_bs ** 2).mean())))
                )
                cos_s = np.real(As[:, _MAIN_MASK] * Bs[:, _MAIN_MASK].conj()) / (abs_as * abs_bs + 1e-24)
                raw_su, su_neff = _pool_frames((cos_s * bin_ok_s).sum(axis=1), bin_ok_s.sum(axis=1).astype(np.float64))
                if raw_su is not None and su_neff >= MIN_PAIR_NEFF:
                    pa_side_unw = raw_su

    pa = raw_pa if (raw_pa is not None and n_eff >= MIN_PAIR_NEFF and active_seconds >= MIN_ACTIVE_SECONDS) else None

    return {
        "pa": pa,
        "pa_side": pa_side,
        "pa_low": pa_low,
        "pa_leak_rescored": pa_leak_rescored,
        "pa_unw": pa_unw,
        "pa_side_unw": pa_side_unw,
        "pa_unw_leak_rescored": pa_unw_leak_rescored,
        "n_eff": n_eff if n_eff > 0 else None,
        "n_eff_side": n_eff_side,
        "active_seconds": active_seconds,
        "side_valid": side_valid,
        "a_active": a_active,
        "b_active": b_active,
        "num_t": num_t,
        "den_t": den_t,
        "num_side_t": num_side_t,
        "den_side_t": den_side_t,
        "_Am": Am_active,
        "_Bm": Bm_active,
    }


def _scan_paired_lag(A: np.ndarray, B: np.ndarray, max_lag_ms: float = PAIRED_MAX_LAG_MS) -> tuple[int, dict]:
    """Find the lag in +/-max_lag_ms maximizing |PA(A, B)| without assuming a shared waveform.

    Applies the same side-energy gate during lag selection as in final scoring so a quiet
    (-60 dB) delayed side artifact cannot steal the lag from a genuine lag-0 mono peak.
    """
    n = min(len(A), len(B))
    A = A[:n]
    B = B[:n]
    max_lag = min(int(round(max_lag_ms * 1e-3 * RATE)), max(1, n // 4))
    am, as_ = _mid_side(A)
    bm, bs = _mid_side(B)

    Am = _stft(am)
    Bm0 = _stft(bm)
    a_m_e = float((np.abs(Am[:, _MAIN_MASK]) ** 2).sum()) if len(Am) else 0.0
    b_m_e = float((np.abs(Bm0[:, _MAIN_MASK]) ** 2).sum()) if len(Bm0) else 0.0

    # Only allow the stereo side channel to nominate/score candidate lags when both stems
    # pass the side-to-mid energy ratio gate.
    As = None
    side_energy_ok = False
    if as_ is not None and bs is not None and a_m_e > 0.0 and b_m_e > 0.0:
        As_cand = _stft(as_)
        Bs0 = _stft(bs)
        a_s_e = float((np.abs(As_cand[:, _MAIN_MASK]) ** 2).sum()) if len(As_cand) else 0.0
        b_s_e = float((np.abs(Bs0[:, _MAIN_MASK]) ** 2).sum()) if len(Bs0) else 0.0
        if (a_s_e / a_m_e >= MIN_SIDE_ENERGY_RATIO
                and b_s_e / b_m_e >= MIN_SIDE_ENERGY_RATIO):
            side_energy_ok = True
            As = As_cand

    def candidate_lags(x: np.ndarray, y: np.ndarray, k_peaks: int = 12) -> list[int]:
        if len(x) < 64 or float(np.dot(x, x)) <= 1e-16 or float(np.dot(y, y)) <= 1e-16:
            return []
        nfft = 1 << (2 * len(x) - 1).bit_length()
        X = np.fft.rfft(x, nfft)
        Y = np.fft.rfft(y, nfft)
        cross = np.conj(X) * Y
        freqs = np.fft.rfftfreq(nfft, 1.0 / RATE)
        sel = (freqs >= MAIN_BAND[0]) & (freqs <= MAIN_BAND[1])
        mag = np.abs(cross)
        if not np.any(sel) or float(mag[sel].max()) <= 1e-24:
            return []
        floor = 0.02 * float(mag[sel].max()) + 1e-24
        w_phat = np.zeros_like(cross)
        w_phat[sel] = cross[sel] / (mag[sel] + floor)
        w_raw = np.zeros_like(cross)
        w_raw[sel] = cross[sel]

        lags_arr = np.arange(-max_lag, max_lag + 1, dtype=np.int64)
        circ = lags_arr % nfft
        found: list[int] = []
        for spec in (w_phat, w_raw):
            cc = np.abs(np.fft.irfft(spec, nfft)[circ])
            order = np.argsort(cc)[::-1]
            picked: list[int] = []
            for idx in order:
                lag = int(lags_arr[idx])
                if all(abs(lag - p) >= 3 for p in picked):
                    picked.append(lag)
                    if len(picked) >= k_peaks:
                        break
            found.extend(picked)
        return found

    candidates = {0}
    for lag in candidate_lags(am, bm):
        for delta in (-1, 0, 1):
            if -max_lag <= lag + delta <= max_lag:
                candidates.add(lag + delta)
    if side_energy_ok and as_ is not None and bs is not None:
        for lag in candidate_lags(as_, bs, k_peaks=6):
            for delta in (-1, 0, 1):
                if -max_lag <= lag + delta <= max_lag:
                    candidates.add(lag + delta)

    best_lag = 0
    best_abs = -1.0
    for lag in sorted(candidates):
        b_shift = align.place(bm, lag, len(am))
        Bm = _stft(b_shift)
        num_all, w_all = _phase_agreement_terms(Am[:, _MAIN_MASK], Bm[:, _MAIN_MASK])
        score, n_eff = _pool_frames(num_all.sum(axis=1), w_all.sum(axis=1))
        val = abs(score) if (score is not None and n_eff >= MIN_PAIR_NEFF) else -1.0
        if val > best_abs:
            best_abs = val
            best_lag = lag
        if side_energy_ok and As is not None and bs is not None:
            bs_shift = align.place(bs, lag, len(as_))
            Bs = _stft(bs_shift)
            ns_all, ws_all = _phase_agreement_terms(As[:, _MAIN_MASK], Bs[:, _MAIN_MASK])
            s_score, s_neff = _pool_frames(ns_all.sum(axis=1), ws_all.sum(axis=1))
            s_val = abs(s_score) if (s_score is not None and s_neff >= MIN_PAIR_NEFF) else -1.0
            if s_val > best_abs:
                best_abs = s_val
                best_lag = lag

    B_shifted = align.place(B, best_lag, len(A))
    return best_lag, _pair_metrics(A, B_shifted)


def _localize_pair_sections(
    metrics: dict,
    duration: float,
    *,
    pair_name: str | None = None,
    shared_threshold: float = PAIR_SEP_MIN,
) -> list[dict]:
    """Slide a 2.5 s window over pairwise frame numerators/denominators to localize samples,
    using union-of-windows spans with edge refinement so 2-3 s samples are never dropped.
    """
    num_t = metrics["num_t"]
    den_t = metrics["den_t"]
    num_s = metrics["num_side_t"]
    den_s = metrics["den_side_t"]
    side_valid = metrics["side_valid"]
    n_frames = len(den_t)
    win = max(4, int(round(SECTION_WINDOW_SECONDS / FRAME_STEP_SECONDS)))
    if n_frames < win:
        return []

    sc, neff = _sliding_pool(num_t, den_t, win)
    n_win = len(sc)
    flagged = [math.isfinite(sc[i]) and neff[i] >= SECTION_MIN_NEFF and abs(sc[i]) >= shared_threshold
               for i in range(n_win)]

    raw_unions: list[tuple[int, int]] = []
    for i in range(n_win):
        if not flagged[i]:
            continue
        u0, u1 = i, min(n_frames, i + win)
        if raw_unions and u0 <= raw_unions[-1][1]:
            raw_unions[-1] = (raw_unions[-1][0], max(raw_unions[-1][1], u1))
        else:
            raw_unions.append((u0, u1))

    spans: list[tuple[int, int]] = []
    for u0, u1 in raw_unions:
        r0, r1 = _refine_flagged_span(
            u0, u1, num_t, den_t, signed=False, edge_threshold=0.18,
        )
        if spans and r0 <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], r1))
        else:
            spans.append((r0, r1))

    min_graft_frames = max(4, int(round(MIN_DETECTABLE_GRAFT_SECONDS / FRAME_STEP_SECONDS)))
    Am = metrics.get("_Am")
    Bm = metrics.get("_Bm")
    sections: list[dict] = []
    for r0, r1 in spans:
        if (r1 - r0) < min_graft_frames:
            continue
        sl = slice(r0, r1)
        score, n_eff_span = _pool_frames(num_t[sl], den_t[sl])
        if score is None or n_eff_span < SECTION_MIN_NEFF or abs(score) < shared_threshold:
            continue
        # Gate localized pair spans with local static-leak L(f) so brief live-room mic bleed
        # (Back to Black 0:23.8-0:26.0, (Don't Fear) The Reaper 1:11.7-1:14.0, Free Bird
        # 0:22.1-0:36.3) collapses below PAIR_LEAK_RESCORE_MIN while 2+ s grafts survive.
        if Am is not None and Bm is not None:
            sgn = 1.0 if score >= 0.0 else -1.0
            span_leak = _pair_leak_rescore(Am[sl], Bm[sl], sign=sgn)
            if span_leak is None or (sgn * span_leak) < PAIR_LEAK_RESCORE_MIN:
                continue
        s_score, s_neff_span = _pool_frames(num_s[sl], den_s[sl]) if side_valid else (None, 0.0)
        t_start = 0.0 if r0 == 0 else r0 * FRAME_STEP_SECONDS
        t_end = duration if r1 == n_frames else r1 * FRAME_STEP_SECONDS
        entry = {
            "start": _clean_float(t_start, 3),
            "end": _clean_float(t_end, 3),
            "verdict": "inconclusive",
            "pa": _clean_float(score, 4),
            "pa_side": _clean_float(s_score, 4) if side_valid and s_neff_span >= SECTION_MIN_SIDE_NEFF else None,
            "n_eff": _clean_float(n_eff_span, 2) if n_eff_span > 0 else None,
            "reason_codes": ["localized_shared_phase"],
        }
        if pair_name is not None:
            entry["pair"] = pair_name
        sections.append(entry)
    return sections


def _empty_paired_measurements(*, muxed: bool, standalone: dict | None = None) -> dict:
    return {
        "lag_samples": None,
        "lag_ms": None,
        "pa": None,
        "max_abs_pa": None,
        "pa_side": None,
        "pa_low": None,
        "pa_leak_rescored": None,
        "pa_unw": None,
        "pa_side_unw": None,
        "pa_unw_leak_rescored": None,
        "n_eff": None,
        "n_eff_side": None,
        "active_seconds": None,
        "muxed": bool(muxed),
        "side_valid": False,
        "standalone": standalone,
    }


def detect_paired(
    stem_a: np.ndarray,
    stem_b: np.ndarray,
    rate: int,
    *,
    mix: np.ndarray | None = None,
    muxed: bool = False,
    names: tuple[str, str] = ("stem_a", "stem_b"),
    roles: dict[str, str] | None = None,
    reference_info: dict | None = None,
) -> ProvenanceResult:
    """Test a pair of stems (e.g. vocals and instrumental).

    When `muxed=True`, container timestamps are preserved at lag 0 (even when `mix` is
    also provided for standalone confirmation). For loose files, if `mix` is supplied both
    stems are drift-aligned to it once and standalone residual tests confirm separation;
    otherwise lag is scanned over +/-60 ms and calibrated on max |PA|, reporting
    `no_shared_audio` rather than `likely_real` and `shared_audio` rather than
    `likely_separated`.
    """
    A = _to_16k(stem_a, rate, "stem_a")
    B = _to_16k(stem_b, rate, "stem_b")
    name_a, name_b = names
    if name_a == name_b:
        name_a, name_b = f"{name_a} (1)", f"{name_b} (2)"
    role_mapping = {
        name_a: (roles or {}).get(names[0], infer_role(names[0])),
        name_b: (roles or {}).get(names[1], infer_role(names[1])),
    }

    am_raw, _ = _mid_side(A)
    bm_raw, _ = _mid_side(B)
    confounders: dict = {
        "silent_input": False,
        "low_alignment_coherence": False,
        "insufficient_support": False,
        "unconfirmed_without_mix": mix is None,
        "mix_is_stem_sum": False,
        "mono_side_unavailable": False,
        "localized_shared_phase": False,
    }
    if _rms(am_raw) < MIN_SIGNAL_RMS or _rms(bm_raw) < MIN_SIGNAL_RMS or len(A) < N_FFT or len(B) < N_FFT:
        confounders["silent_input"] = True
        return ProvenanceResult(
            mode="paired",
            verdict="inconclusive",
            reason_codes=["silent_input"],
            role_mapping=role_mapping,
            measurements=_empty_paired_measurements(muxed=muxed),
            confounders=confounders,
            sections=[],
            alignment=None,
            reference=reference_info,
        )

    alignment_dict = None
    standalone_reports: dict[str, dict] | None = None
    standalone_objs: dict[str, ProvenanceResult] = {}

    if mix is not None:
        X = _to_16k(mix, rate, "mix")
        al_a, A_al = align.track_alignment(X, A, RATE)
        al_b, B_al = align.track_alignment(X, B, RATE)
        alignment_dict = {name_a: al_a.to_dict(), name_b: al_b.to_dict()}

        # Reuse pre-computed alignments in standalone checks instead of aligning twice
        res_a = _detect_standalone_from_aligned(X, A_al, al_a, candidate_name=name_a, reference_info=reference_info)
        res_b = _detect_standalone_from_aligned(X, B_al, al_b, candidate_name=name_b, reference_info=reference_info)
        standalone_objs = {name_a: res_a, name_b: res_b}
        standalone_reports = {name_a: res_a.to_dict(), name_b: res_b.to_dict()}

        both_coherent = (
            al_a.coherent and al_b.coherent
            and (al_a.coverage is None or al_a.coverage >= MIN_ALIGNMENT_COVERAGE)
            and (al_b.coverage is None or al_b.coverage >= MIN_ALIGNMENT_COVERAGE)
        )

        if muxed:
            # Preserve container relative timestamps at lag 0 rather than warping A and B independently
            lag_samples = 0
            metrics = _pair_metrics(A, B)
            duration = min(len(A), len(B)) / RATE
            sum_check = _check_stream0_sum(X, {name_a: A_al, name_b: B_al}) if both_coherent else {"is_stem_sum": False}
            confounders["mix_is_stem_sum"] = bool(sum_check["is_stem_sum"])
        elif not both_coherent:
            # Loose mix-anchored stems failed alignment: do not measure pair agreement or claim no_shared_audio
            confounders["low_alignment_coherence"] = True
            return ProvenanceResult(
                mode="paired",
                verdict="inconclusive",
                reason_codes=["low_alignment_coherence"],
                role_mapping=role_mapping,
                measurements=_empty_paired_measurements(muxed=muxed, standalone=standalone_reports),
                confounders=confounders,
                sections=[],
                alignment=alignment_dict,
                reference=reference_info,
            )
        else:
            sum_check = _check_stream0_sum(X, {name_a: A_al, name_b: B_al})
            confounders["mix_is_stem_sum"] = bool(sum_check["is_stem_sum"])
            lag_samples = 0
            metrics = _pair_metrics(A_al, B_al)
            duration = len(X) / RATE
    elif muxed:
        lag_samples = 0
        metrics = _pair_metrics(A, B)
        duration = min(len(A), len(B)) / RATE
    else:
        lag_samples, metrics = _scan_paired_lag(A, B, PAIRED_MAX_LAG_MS)
        duration = min(len(A), len(B)) / RATE

    pa = metrics["pa"]
    pa_side = metrics["pa_side"]
    side_valid = bool(metrics["side_valid"])
    if not side_valid:
        confounders["mono_side_unavailable"] = True

    vals = [abs(v) for v in (pa, pa_side) if v is not None]
    max_abs_pa = max(vals) if vals else None

    measurements = {
        "lag_samples": int(lag_samples) if (pa is not None or pa_side is not None) else None,
        "lag_ms": _clean_float(1000.0 * lag_samples / RATE, 3) if (pa is not None or pa_side is not None) else None,
        "pa": _clean_float(pa, 4),
        "max_abs_pa": _clean_float(max_abs_pa, 4),
        "pa_side": _clean_float(pa_side, 4),
        "pa_low": _clean_float(metrics["pa_low"], 4),
        "pa_leak_rescored": _clean_float(metrics["pa_leak_rescored"], 4),
        "pa_unw": _clean_float(metrics["pa_unw"], 4),
        "pa_side_unw": _clean_float(metrics["pa_side_unw"], 4),
        "pa_unw_leak_rescored": _clean_float(metrics["pa_unw_leak_rescored"], 4),
        "n_eff": _clean_float(metrics["n_eff"], 2),
        "n_eff_side": _clean_float(metrics["n_eff_side"], 2),
        "active_seconds": _clean_float(metrics["active_seconds"], 3),
        "muxed": bool(muxed),
        "side_valid": side_valid,
        "standalone": standalone_reports,
    }

    no_peak_max = PAIRED_MUXED_NO_PEAK_MAX if (muxed or mix is not None) else PAIRED_SCAN_NO_PEAK_MAX
    shared_min = PAIRED_MUXED_SHARED_MIN if (muxed or mix is not None) else PAIRED_SCAN_SHARED_MIN

    sections = _localize_pair_sections(metrics, duration, shared_threshold=shared_min)
    if sections:
        confounders["localized_shared_phase"] = True

    if pa is None and pa_side is None:
        confounders["insufficient_support"] = True
        return ProvenanceResult(
            mode="paired",
            verdict="inconclusive",
            reason_codes=["insufficient_support"],
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=alignment_dict,
            reference=reference_info,
        )

    def _pair_label(val: float | None) -> str:
        if val is None:
            return "insufficient_support"
        if val >= shared_min:
            return "shared_audio"
        if val <= no_peak_max:
            return "no_shared_audio"
        return "borderline_shared_audio"

    pair_code = _pair_label(max_abs_pa)

    # Mix-confirmed paired verdict: standalone tests apply static-leak L(f) and dynamics
    # gates to confirm separation or independence (even when A + B sums to mix).
    if mix is not None and standalone_objs:
        verdicts = [r.verdict for r in standalone_objs.values()]
        if any(v == "likely_separated" for v in verdicts):
            reasons = [pair_code, "confirmed_by_standalone"] if pair_code == "shared_audio" else ["confirmed_by_standalone"]
            if confounders["mix_is_stem_sum"]:
                reasons.append("mix_is_stem_sum")
            return ProvenanceResult(
                mode="paired",
                verdict="likely_separated",
                reason_codes=reasons,
                role_mapping=role_mapping,
                measurements=measurements,
                confounders=confounders,
                sections=sections,
                alignment=alignment_dict,
                reference=reference_info,
            )
        if all(v == "likely_real" for v in verdicts) and pair_code == "no_shared_audio" and not sections:
            reasons = ["no_shared_audio", "confirmed_by_standalone"]
            if confounders["mix_is_stem_sum"]:
                reasons.append("mix_is_stem_sum")
            return ProvenanceResult(
                mode="paired",
                verdict="likely_real",
                reason_codes=reasons,
                role_mapping=role_mapping,
                measurements=measurements,
                confounders=confounders,
                sections=sections,
                alignment=alignment_dict,
                reference=reference_info,
            )
        reasons = ["localized_shared_phase"] if sections else [pair_code]
        if sections and pair_code != "no_shared_audio":
            reasons.append(pair_code)
        for r in standalone_objs.values():
            for code in r.reason_codes:
                if code not in reasons and code != "independent_residual_phase":
                    reasons.append(code)
        return ProvenanceResult(
            mode="paired",
            verdict="inconclusive",
            reason_codes=reasons,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=alignment_dict,
            reference=reference_info,
        )

    # Without a reference mix, paired mode never emits likely_real or likely_separated.
    if sections and pair_code == "no_shared_audio":
        return ProvenanceResult(
            mode="paired",
            verdict="inconclusive",
            reason_codes=["localized_shared_phase"],
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=alignment_dict,
            reference=reference_info,
        )
    reasons = [pair_code]
    if sections and "localized_shared_phase" not in reasons:
        reasons.append("localized_shared_phase")
    return ProvenanceResult(
        mode="paired",
        verdict="inconclusive",
        reason_codes=reasons,
        role_mapping=role_mapping,
        measurements=measurements,
        confounders=confounders,
        sections=sections,
        alignment=alignment_dict,
        reference=reference_info,
    )


def _check_stream0_sum(mix: np.ndarray, stems: dict[str, np.ndarray]) -> dict:
    """Check whether `mix` (stream 0) is a synthesized sum of `stems`."""
    arrays = list(stems.values())
    n = min(len(mix), *(len(a) for a in arrays))
    if n < N_FFT:
        return {"is_stem_sum": False, "residual_ratio": None, "residual_db": None, "correlation": None}
    xm, _ = _mid_side(mix[:n])
    total = np.zeros(n, dtype=np.float64)
    for arr in arrays:
        sm, _ = _mid_side(arr[:n])
        total += sm
    nx = float(np.linalg.norm(xm))
    ns = float(np.linalg.norm(total))
    if nx <= 1e-12 or ns <= 1e-12:
        return {"is_stem_sum": False, "residual_ratio": None, "residual_db": None, "correlation": None}

    # Allow tiny +/-32 sample AAC priming offset when comparing stream 0 to stem sum
    lag, _ = align.gcc_phat_delay(xm, total, RATE, max_lag=32)
    lag_int = int(round(lag))
    shifted = align.place(total.astype(np.float32), lag_int, n).astype(np.float64)
    corr = float(abs(np.dot(xm, shifted)) / (nx * (float(np.linalg.norm(shifted)) + 1e-24)))

    X = _stft(xm)
    S = _stft(shifted)
    mag2 = (np.abs(S) ** 2).sum(axis=0)
    eps = 1e-12 * float(np.median(mag2[_BB_MASK])) + 1e-24
    H = _smooth9((X * S.conj()).sum(axis=0)) / (_smooth9(mag2) + eps)
    R = X - S * H[None, :]
    x_e = float((np.abs(X[:, _BB_MASK]) ** 2).sum())
    r_e = float((np.abs(R[:, _BB_MASK]) ** 2).sum())
    res_ratio = r_e / (x_e + 1e-24) if x_e > 0 else 1.0
    res_db = 10.0 * math.log10(max(res_ratio, 1e-12))
    is_sum = bool(res_ratio <= STREAM0_SUM_RESIDUAL_MAX and corr >= STREAM0_SUM_CORR_MIN)
    return {
        "is_stem_sum": is_sum,
        "residual_ratio": _clean_float(res_ratio, 5),
        "residual_db": _clean_float(res_db, 2),
        "correlation": _clean_float(corr, 5),
    }


def _pair_key(na: str, nb: str, existing: dict) -> str:
    """Stable human-readable pair key, disambiguating if a slot name contains ' / '."""
    key = f"{na} / {nb}"
    if key not in existing:
        return key
    alt = f"{na!r} / {nb!r}"
    if alt not in existing:
        return alt
    idx = 2
    while f"{alt} ({idx})" in existing:
        idx += 1
    return f"{alt} ({idx})"


def detect_stem_set(
    stems: dict[str, np.ndarray],
    rate: int,
    *,
    stream0_mix: np.ndarray | None = None,
    reference_mix: np.ndarray | None = None,
    roles: dict[str, str] | None = None,
    reference_info: dict | None = None,
) -> ProvenanceResult:
    """Test a multi-stem set (typically four parts from a .stem.mp4).

    Builds the full pairwise phase-agreement matrix keyed by manifest slot names without
    assuming fixed D/B/O/V order, runs pairwise static-leak L(f) re-scoring to separate
    genuine shared dry buses from neural masks, and routes two-stem sets through paired-mode
    safeguards. When `stream0_mix` is provided, tests whether stream 0 is synthesized from
    the stems so it is not double-counted against pairwise votes.
    """
    if len(stems) < 2:
        raise ValueError("stem_set mode requires at least two stems")

    stems_16k = {name: _to_16k(arr, rate, name) for name, arr in stems.items()}
    names = list(stems_16k.keys())

    # Route two-slot sets through paired-mode policy so they never bypass paired safeguards
    if len(names) == 2:
        na, nb = names
        ext_mix = _to_16k(reference_mix, rate, "reference_mix") if reference_mix is not None else None
        s0_check = None
        if stream0_mix is not None:
            s0 = _to_16k(stream0_mix, rate, "stream0_mix")
            s0_check = _check_stream0_sum(s0, stems_16k)
            if ext_mix is None and not s0_check["is_stem_sum"]:
                ext_mix = s0
        paired = detect_paired(
            stems_16k[na], stems_16k[nb], RATE,
            mix=ext_mix, muxed=True, names=(na, nb), roles=roles, reference_info=reference_info,
        )
        if s0_check is not None:
            paired.measurements["stream0_sum_check"] = s0_check
            paired.confounders["stream0_is_stem_sum"] = bool(s0_check["is_stem_sum"])
        return paired

    role_mapping = {name: (roles or {}).get(name, infer_role(name)) for name in names}
    duration = min(len(a) for a in stems_16k.values()) / RATE

    pairs_out: dict[str, dict] = {}
    sections: list[dict] = []
    pair_records: list[tuple[str, str, str, dict]] = []
    active_stems: set[str] = set()
    covered_stems: set[str] = set()

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            key = _pair_key(na, nb, pairs_out)
            m = _pair_metrics(stems_16k[na], stems_16k[nb])
            if m["a_active"]:
                active_stems.add(na)
            if m["b_active"]:
                active_stems.add(nb)
            if m["pa"] is not None:
                covered_stems.add(na)
                covered_stems.add(nb)
            pair_records.append((key, na, nb, m))
            pairs_out[key] = {
                "stems": [na, nb],
                "roles": [role_mapping[na], role_mapping[nb]],
                "pa": _clean_float(m["pa"], 4),
                "pa_side": _clean_float(m["pa_side"], 4),
                "pa_low": _clean_float(m["pa_low"], 4),
                "pa_leak_rescored": _clean_float(m["pa_leak_rescored"], 4),
                "pa_unw": _clean_float(m["pa_unw"], 4),
                "pa_side_unw": _clean_float(m["pa_side_unw"], 4),
                "pa_unw_leak_rescored": _clean_float(m["pa_unw_leak_rescored"], 4),
                "n_eff": _clean_float(m["n_eff"], 2),
                "n_eff_side": _clean_float(m["n_eff_side"], 2),
                "active_seconds": _clean_float(m["active_seconds"], 3),
                "side_valid": bool(m["side_valid"]),
            }
            sections.extend(_localize_pair_sections(m, duration, pair_name=key))

    # Optional two-part summary when exactly one vocal slot is identified by manifest/roles
    vocal_slots = [n for n in names if role_mapping[n] == "vocals"]
    backing_slots = [n for n in names if n not in vocal_slots]
    two_part = None
    backing_sum = None
    if len(vocal_slots) == 1 and backing_slots:
        v_slot = vocal_slots[0]
        backing_sum = _sum_stems([stems_16k[n] for n in backing_slots])
        min_len = min(len(backing_sum), len(stems_16k[v_slot]))
        m2 = _pair_metrics(backing_sum[:min_len], stems_16k[v_slot][:min_len])
        two_part = {
            "backing_slots": backing_slots,
            "vocal_slot": v_slot,
            "pa": _clean_float(m2["pa"], 4),
            "pa_side": _clean_float(m2["pa_side"], 4),
            "pa_low": _clean_float(m2["pa_low"], 4),
            "pa_leak_rescored": _clean_float(m2["pa_leak_rescored"], 4),
            "pa_unw": _clean_float(m2["pa_unw"], 4),
            "pa_side_unw": _clean_float(m2["pa_side_unw"], 4),
            "pa_unw_leak_rescored": _clean_float(m2["pa_unw_leak_rescored"], 4),
            "n_eff": _clean_float(m2["n_eff"], 2),
            "n_eff_side": _clean_float(m2["n_eff_side"], 2),
            "active_seconds": _clean_float(m2["active_seconds"], 3),
            "side_valid": bool(m2["side_valid"]),
        }

    # Stream-0 sum check to prevent double-counting synthesized mixes
    stream0_check = None
    stream0_is_sum = False
    if stream0_mix is not None:
        mix0 = _to_16k(stream0_mix, rate, "stream0_mix")
        stream0_check = _check_stream0_sum(mix0, stems_16k)
        stream0_is_sum = bool(stream0_check["is_stem_sum"])

    # Independent standalone checks against external reference_mix (or non-synthesized stream 0)
    standalone_out: dict[str, dict] | None = None
    standalone_votes: list[ProvenanceResult] = []
    standalone_by_name: dict[str, ProvenanceResult] = {}
    ext_mix = _to_16k(reference_mix, rate, "reference_mix") if reference_mix is not None else None
    check_mix = (ext_mix if ext_mix is not None
                 else (_to_16k(stream0_mix, rate, "stream0_mix")
                       if (stream0_mix is not None and not stream0_is_sum) else None))
    if check_mix is not None and len(vocal_slots) == 1 and backing_sum is not None:
        v_slot = vocal_slots[0]
        ref_kind = "external" if ext_mix is not None else "stream0"
        ref_meta = dict(reference_info or {}, kind=ref_kind)
        res_v = detect_standalone(stems_16k[v_slot], check_mix, RATE, candidate_name=v_slot, reference_info=ref_meta)
        res_b = detect_standalone(backing_sum, check_mix, RATE, candidate_name="backing_sum", reference_info=ref_meta)
        standalone_votes = [res_v, res_b]
        standalone_by_name = {v_slot: res_v, "backing_sum": res_b}
        standalone_out = {v_slot: res_v.to_dict(), "backing_sum": res_b.to_dict()}
        # Propagate localized separated sections found by standalone checks
        for name_s, res_s in ((v_slot, res_v), ("backing_sum", res_b)):
            for sec in res_s.sections:
                if sec.get("verdict") == "likely_separated":
                    sections.append({**sec, "stem": name_s})

    confounders = {
        "stream0_is_stem_sum": stream0_is_sum,
        "unknown_slot_roles": any(r == "unknown" for r in role_mapping.values()),
        "insufficient_support": False,
        "localized_shared_phase": False,
        "shared_bus_or_bleed": False,
        "adverse_standalone": False,
    }
    measurements = {
        "pairs": pairs_out,
        "two_part": two_part,
        "stream0_sum_check": stream0_check,
        "standalone": standalone_out,
    }

    measured = [(key, na, nb, m) for key, na, nb, m in pair_records if m["pa"] is not None]
    if not measured:
        confounders["insufficient_support"] = True
        return ProvenanceResult(
            mode="stem_set",
            verdict="inconclusive",
            reason_codes=["insufficient_support"],
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=None,
            reference=reference_info,
        )

    def _pair_is_pos_elevated(m: dict) -> bool:
        pa = m["pa"]
        if pa is None:
            return False
        if pa >= PAIR_SEP_MIN:
            return True
        return (pa >= PAIR_SIDE_ASSIST_MONO_MIN
                and m["side_valid"] and m["pa_side"] is not None
                and m["pa_side"] >= PAIR_SIDE_ASSIST_MIN)

    def _pair_passes_deleak(m: dict) -> bool:
        return m["pa_leak_rescored"] is not None and m["pa_leak_rescored"] >= PAIR_LEAK_RESCORE_MIN

    def _pair_is_orig_static(m: dict) -> bool:
        return (m["pa"] is not None and m["pa"] >= PAIR_STATIC_BLEED_MIN
                and not _pair_passes_deleak(m))

    def _pair_is_unw_elevated(m: dict) -> bool:
        return (m["pa_unw"] is not None and m["pa_unw"] >= PAIR_UNW_SEP_MIN
                and m["pa"] is not None and m["pa"] >= PAIR_UNW_PA_FLOOR)

    def _pair_passes_unw_deleak(m: dict) -> bool:
        return (m["pa_unw_leak_rescored"] is not None
                and m["pa_unw_leak_rescored"] >= PAIR_UNW_LEAK_MIN)

    def _pair_is_inv_sep(m: dict) -> bool:
        return m["pa"] is not None and m["pa"] <= PAIR_INVERTED_MAX

    def _pair_is_clean(m: dict) -> bool:
        pa = m["pa"]
        if pa is None:
            return True
        if abs(pa) > PAIR_REAL_MAX:
            return False
        if m["side_valid"] and m["pa_side"] is not None and abs(m["pa_side"]) > PAIR_REAL_MAX + 0.06:
            return False
        # Unweighted quiet-bin phase agreement blocks likely_real when energy-weighted pa
        # is non-trivial and does not flip sign under static-leak L(f) (exempting brief
        # localized static bleed bursts already filtered out by local L(f) and low-pa noise).
        if (m["pa_unw"] is not None and abs(m["pa_unw"]) > PAIR_UNW_REAL_MAX
                and abs(pa) >= PAIR_UNW_PA_FLOOR):
            sgn = 1.0 if pa >= 0.0 else -1.0
            if m["pa_leak_rescored"] is None or (sgn * m["pa_leak_rescored"]) > 0.0:
                return False
        return True

    pos_sep = []
    pos_static = []
    for rec in measured:
        m = rec[3]
        if _pair_is_pos_elevated(m):
            if _pair_passes_deleak(m):
                pos_sep.append(rec)
            else:
                pos_static.append(rec)
        elif not _pair_is_orig_static(m) and _pair_is_unw_elevated(m):
            if _pair_passes_unw_deleak(m):
                pos_sep.append(rec)
            else:
                pos_static.append(rec)
    borderline_static = [
        (key, na, nb, m) for key, na, nb, m in measured
        if not _pair_is_pos_elevated(m)
        and _pair_is_orig_static(m)
    ]
    inv_sep = [(key, na, nb, m) for key, na, nb, m in measured if _pair_is_inv_sep(m)]

    reasons: list[str] = []
    if stream0_is_sum:
        reasons.append("synthesized_stream0_mix")

    # Separate backing-only splits (e.g. Get Busy / RF AC IN) from full separations,
    # requiring time-varying mask evidence (pairwise L(f) re-score) so static shared dry
    # buses / bus folds / common sends do not trigger likely_separated. Check standalone
    # vocal results as well so an RF AC IN file with a separated acapella from another
    # run (zero D/V, B/V, O/V but separated standalone vocal) is classified as full, and
    # require an active measured vocal stem so silent-vocal instrumentals (Cliffs of Dover)
    # report full_stem_separation rather than backing_only_separated.
    if len(pos_sep) >= 2:
        any_sa_sep = any(r.verdict == "likely_separated" for r in standalone_votes)
        if len(vocal_slots) == 1:
            v_slot = vocal_slots[0]
            vocal_sep = [p for p in pos_sep if v_slot in (p[1], p[2])]
            backing_sep = [p for p in pos_sep if v_slot not in (p[1], p[2])]
            vocal_sa_sep = (v_slot in standalone_by_name
                            and standalone_by_name[v_slot].verdict == "likely_separated")
            vocal_independent = (
                v_slot in active_stems
                and two_part is not None
                and two_part["pa"] is not None
                and abs(two_part["pa"]) < 0.15
                and (two_part["pa_unw"] is None or abs(two_part["pa_unw"]) < 0.10)
            )
            if backing_sep and not vocal_sep and not vocal_sa_sep and vocal_independent:
                reasons.insert(0, "backing_only_separated")
            else:
                reasons.insert(0, "full_stem_separation")
        else:
            reasons.insert(0, "multi_pair_phase_agreement")
        if any_sa_sep and "confirmed_by_standalone" not in reasons:
            reasons.append("confirmed_by_standalone")
        if all(m["pa"] >= 0.45 and m["side_valid"] and m["pa_side"] is not None and abs(m["pa_side"]) < 0.12
               for _, _, _, m in pos_sep):
            reasons.append("mid_side_or_mono_split")
        return ProvenanceResult(
            mode="stem_set",
            verdict="likely_separated",
            reason_codes=reasons,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=None,
            reference=reference_info,
        )

    if len(inv_sep) >= 2:
        reasons.insert(0, "polarity_inversion_split")
        return ProvenanceResult(
            mode="stem_set",
            verdict="likely_separated",
            reason_codes=reasons,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=None,
            reference=reference_info,
        )

    # Independent standalone confirmation (external mix or non-synthesized stream 0)
    if any(r.verdict == "likely_separated" for r in standalone_votes):
        reasons.insert(0, "confirmed_by_standalone")
        return ProvenanceResult(
            mode="stem_set",
            verdict="likely_separated",
            reason_codes=reasons,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=None,
            reference=reference_info,
        )

    if pos_static:
        # Elevated pairs collapsed under static-leak L(f): consistent with a shared dry
        # bus fold or common send rather than neural separation.
        confounders["shared_bus_or_bleed"] = True
        reasons.insert(0, "shared_bus_or_bleed")
        if "shared_audio" not in reasons:
            reasons.insert(0, "shared_audio")
        return ProvenanceResult(
            mode="stem_set",
            verdict="inconclusive",
            reason_codes=reasons,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=None,
            reference=reference_info,
        )

    if len(pos_sep) == 1 or len(inv_sep) == 1:
        reasons.insert(0, "single_pair_shared_audio")
        return ProvenanceResult(
            mode="stem_set",
            verdict="inconclusive",
            reason_codes=reasons,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=None,
            reference=reference_info,
        )

    if borderline_static:
        # Borderline pair (0.20..0.25) collapsed under static-leak L(f): matches standalone's
        # >= 0.20 static-bleed gate (e.g. Free Bird Drums/Bass room bleed at pa=+0.21, leak=+0.008).
        confounders["shared_bus_or_bleed"] = True
        reasons.insert(0, "shared_bus_or_bleed")
        return ProvenanceResult(
            mode="stem_set",
            verdict="inconclusive",
            reason_codes=reasons,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=None,
            reference=reference_info,
        )

    # Propagate adverse standalone results (e.g. localized_separation, bleed, alignment failure)
    adverse_sa = [r for r in standalone_votes if r.verdict != "likely_real"]
    if adverse_sa:
        confounders["adverse_standalone"] = True
        for r in adverse_sa:
            for code in r.reason_codes:
                if code not in reasons:
                    reasons.insert(0, code)
        return ProvenanceResult(
            mode="stem_set",
            verdict="inconclusive",
            reason_codes=reasons,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=None,
            reference=reference_info,
        )

    # Require every active stem to participate in at least one measured pair before likely_real
    uncovered = active_stems - covered_stems
    if uncovered:
        confounders["insufficient_support"] = True
        reasons.insert(0, "insufficient_support")
        return ProvenanceResult(
            mode="stem_set",
            verdict="inconclusive",
            reason_codes=reasons,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=None,
            reference=reference_info,
        )

    if sections:
        confounders["localized_shared_phase"] = True
        reasons.insert(0, "localized_shared_phase")
        return ProvenanceResult(
            mode="stem_set",
            verdict="inconclusive",
            reason_codes=reasons,
            role_mapping=role_mapping,
            measurements=measurements,
            confounders=confounders,
            sections=sections,
            alignment=None,
            reference=reference_info,
        )

    if all(_pair_is_clean(m) for _, _, _, m in measured):
        if len(measured) >= 2:
            reasons.insert(0, "pairs_independent")
            return ProvenanceResult(
                mode="stem_set",
                verdict="likely_real",
                reason_codes=reasons,
                role_mapping=role_mapping,
                measurements=measurements,
                confounders=confounders,
                sections=sections,
                alignment=None,
                reference=reference_info,
            )

    reasons.insert(0, "borderline_phase_agreement")
    return ProvenanceResult(
        mode="stem_set",
        verdict="inconclusive",
        reason_codes=reasons,
        role_mapping=role_mapping,
        measurements=measurements,
        confounders=confounders,
        sections=sections,
        alignment=None,
        reference=reference_info,
    )


def _slice_excerpt(sig: np.ndarray, rate: int, start: float | None, duration: float | None) -> np.ndarray:
    """Slice after full decode so AAC stream timestamps stay sample-accurate."""
    s = max(0, int(round((start or 0.0) * rate)))
    e = len(sig) if duration is None else min(len(sig), s + max(0, int(round(duration * rate))))
    return sig[s:e]


def _shift_sections(sections: list[dict] | None, offset_seconds: float) -> None:
    if not isinstance(sections, list):
        return
    for sec in sections:
        if not isinstance(sec, dict):
            continue
        if sec.get("start") is not None:
            sec["start"] = _clean_float(sec["start"] + offset_seconds, 3)
        if sec.get("end") is not None:
            sec["end"] = _clean_float(sec["end"] + offset_seconds, 3)


def _shift_alignment(alignment: dict | None, offset_seconds: float) -> None:
    if not isinstance(alignment, dict):
        return
    if "segments" in alignment:
        for seg in alignment["segments"]:
            if seg.get("start") is not None:
                seg["start"] = _clean_float(seg["start"] + offset_seconds, 4)
            if seg.get("end") is not None:
                seg["end"] = _clean_float(seg["end"] + offset_seconds, 4)
    else:
        for sub in alignment.values():
            if isinstance(sub, dict) and "segments" in sub:
                for seg in sub["segments"]:
                    if seg.get("start") is not None:
                        seg["start"] = _clean_float(seg["start"] + offset_seconds, 4)
                    if seg.get("end") is not None:
                        seg["end"] = _clean_float(seg["end"] + offset_seconds, 4)


def _shift_timestamps(result: ProvenanceResult, offset_seconds: float) -> ProvenanceResult:
    """Shift reported alignment and section timestamps into the source file's timeline,
    including nested standalone sub-reports stored in `measurements['standalone']`.
    """
    if not offset_seconds:
        return result
    _shift_sections(result.sections, offset_seconds)
    _shift_alignment(result.alignment, offset_seconds)
    nested = result.measurements.get("standalone") if isinstance(result.measurements, dict) else None
    if isinstance(nested, dict):
        for sub in nested.values():
            if isinstance(sub, dict):
                _shift_sections(sub.get("sections"), offset_seconds)
                _shift_alignment(sub.get("alignment"), offset_seconds)
    return result


def _stream_start_times(path, *, ffmpeg: str | None = None) -> list[float]:
    """Audio stream presentation start times in seconds from ffprobe, preserving container offsets."""
    starts: list[float] = []
    for stream in ff.probe(path, ffmpeg=ffmpeg).get("streams", []):
        if stream.get("codec_type") == "audio":
            raw = stream.get("start_time")
            try:
                val = float(raw) if raw is not None else 0.0
                starts.append(val if math.isfinite(val) else 0.0)
            except (TypeError, ValueError):
                starts.append(0.0)
    return starts


def _read_muxed_streams(
    path,
    indices: list[int],
    *,
    rate: int,
    channels: int = 2,
    ffmpeg: str | None = None,
) -> list[np.ndarray]:
    """Decode selected audio streams from one container, padding front delays so relative
    container presentation timestamps (`start_time`) are preserved to the sample.
    """
    starts = _stream_start_times(path, ffmpeg=ffmpeg)
    sel_starts = [starts[i] if i < len(starts) else 0.0 for i in indices]
    origin = min(sel_starts) if sel_starts else 0.0
    decoded: list[np.ndarray] = []
    for idx, st in zip(indices, sel_starts):
        arr = audio.read(path, stream=idx, rate=rate, channels=channels, ffmpeg=ffmpeg)
        pad_samples = max(0, int(round((st - origin) * rate)))
        if pad_samples > 0:
            arr = np.concatenate([np.zeros((pad_samples, arr.shape[1]), dtype=np.float32), arr], axis=0)
        decoded.append(arr)
    return decoded


def _file_info(
    path,
    *,
    kind: str = "external",
    start: float | None = None,
    duration: float | None = None,
    ffmpeg: str | None = None,
) -> dict:
    info: dict = {"path": str(path), "name": os.path.basename(str(path)), "kind": kind}
    if start is not None or duration is not None:
        info["excerpt_start"] = _clean_float(start or 0.0, 3)
        info["excerpt_duration"] = _clean_float(duration, 3)
    try:
        st = audio.streams(path, ffmpeg=ffmpeg)
        if st:
            info["rate"] = st[0]["rate"]
            info["channels"] = st[0]["channels"]
            info["duration"] = _clean_float(st[0]["duration"], 3)
    except Exception:
        pass
    return info


def analyze_standalone(
    candidate_path,
    mix_path,
    *,
    rate: int = RATE,
    start: float | None = None,
    duration: float | None = None,
    candidate_name: str | None = None,
    align_drift: bool = True,
    ffmpeg: str | None = None,
) -> ProvenanceResult:
    """Read a candidate stem file and a reference mix file and run standalone detection."""
    cand = _slice_excerpt(audio.read(candidate_path, rate=rate, channels=2, ffmpeg=ffmpeg), rate, start, duration)
    mix = _slice_excerpt(audio.read(mix_path, rate=rate, channels=2, ffmpeg=ffmpeg), rate, start, duration)
    name = candidate_name or os.path.basename(str(candidate_path))
    ref_info = _file_info(mix_path, kind="external", start=start, duration=duration, ffmpeg=ffmpeg)
    res = detect_standalone(cand, mix, rate, candidate_name=name, reference_info=ref_info, align_drift=align_drift)
    return _shift_timestamps(res, start or 0.0)


def analyze_paired(
    path_a,
    path_b,
    *,
    mix_path=None,
    rate: int = RATE,
    start: float | None = None,
    duration: float | None = None,
    names: tuple[str, str] | None = None,
    roles: dict[str, str] | None = None,
    ffmpeg: str | None = None,
) -> ProvenanceResult:
    """Read two loose stem files (and an optional reference mix) and run paired detection."""
    a = _slice_excerpt(audio.read(path_a, rate=rate, channels=2, ffmpeg=ffmpeg), rate, start, duration)
    b = _slice_excerpt(audio.read(path_b, rate=rate, channels=2, ffmpeg=ffmpeg), rate, start, duration)
    mix = None
    ref_info = None
    if mix_path is not None:
        mix = _slice_excerpt(audio.read(mix_path, rate=rate, channels=2, ffmpeg=ffmpeg), rate, start, duration)
        ref_info = _file_info(mix_path, kind="external", start=start, duration=duration, ffmpeg=ffmpeg)
    elif start is not None or duration is not None:
        ref_info = {"kind": "none", "excerpt_start": _clean_float(start or 0.0, 3),
                    "excerpt_duration": _clean_float(duration, 3)}
    if names is not None:
        pair_names = names
    else:
        ba, bb = os.path.basename(str(path_a)), os.path.basename(str(path_b))
        pair_names = (ba, bb) if ba != bb else (str(path_a), str(path_b))
    res = detect_paired(a, b, rate, mix=mix, muxed=False, names=pair_names, roles=roles, reference_info=ref_info)
    return _shift_timestamps(res, start or 0.0)


def analyze_muxed_pair(
    path,
    *,
    stream_a: int = 0,
    stream_b: int = 1,
    mix_stream: int | None = None,
    reference_mix_path=None,
    rate: int = RATE,
    start: float | None = None,
    duration: float | None = None,
    names: tuple[str, str] = ("stem_a", "stem_b"),
    roles: dict[str, str] | None = None,
    ffmpeg: str | None = None,
) -> ProvenanceResult:
    """Read two audio streams from one muxed container preserving container `start_time`
    offsets, and run paired detection with `muxed=True`.
    """
    indices = [stream_a, stream_b] + ([mix_stream] if mix_stream is not None else [])
    decoded = _read_muxed_streams(path, indices, rate=rate, channels=2, ffmpeg=ffmpeg)
    a = _slice_excerpt(decoded[0], rate, start, duration)
    b = _slice_excerpt(decoded[1], rate, start, duration)
    mix = None
    ref_info = _file_info(path, kind="muxed", start=start, duration=duration, ffmpeg=ffmpeg)
    if reference_mix_path is not None:
        mix = _slice_excerpt(audio.read(reference_mix_path, rate=rate, channels=2, ffmpeg=ffmpeg),
                             rate, start, duration)
        ref_info = _file_info(reference_mix_path, kind="external", start=start, duration=duration, ffmpeg=ffmpeg)
    elif mix_stream is not None:
        mix = _slice_excerpt(decoded[2], rate, start, duration)
    res = detect_paired(a, b, rate, mix=mix, muxed=True, names=names, roles=roles, reference_info=ref_info)
    return _shift_timestamps(res, start or 0.0)


def analyze_stem_file(
    path,
    *,
    reference_mix_path=None,
    rate: int = RATE,
    start: float | None = None,
    duration: float | None = None,
    roles: dict[str, str] | None = None,
    ffmpeg: str | None = None,
) -> ProvenanceResult:
    """Read a multi-stem container via `pcmusic.stemfile` and run stem-set detection.

    Reads manifest slot names directly rather than assuming fixed D/B/O/V order, preserves
    container `start_time` offsets across streams, and checks whether stream 0 is a
    synthesized sum of the stems.
    """
    names = stemfile.stream_names(path, ffmpeg=ffmpeg)
    if len(names) < 3:
        raise ValueError(f"{path}: expected a multi-stem file with Mix plus at least two stems, "
                         f"found {len(names)} stream(s)")
    decoded = _read_muxed_streams(path, list(range(len(names))), rate=rate, channels=2, ffmpeg=ffmpeg)
    stream0_mix = _slice_excerpt(decoded[0], rate, start, duration)
    stems = {name: _slice_excerpt(arr, rate, start, duration)
             for name, arr in zip(names[1:], decoded[1:])}

    ref_mix = None
    if reference_mix_path is not None:
        ref_mix = _slice_excerpt(audio.read(reference_mix_path, rate=rate, channels=2, ffmpeg=ffmpeg),
                                 rate, start, duration)
        ref_info = _file_info(reference_mix_path, kind="external", start=start, duration=duration, ffmpeg=ffmpeg)
    else:
        ref_info = _file_info(path, kind="stream0", start=start, duration=duration, ffmpeg=ffmpeg)

    res = detect_stem_set(
        stems, rate, stream0_mix=stream0_mix, reference_mix=ref_mix,
        roles=roles, reference_info=ref_info,
    )
    return _shift_timestamps(res, start or 0.0)
