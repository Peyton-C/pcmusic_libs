"""Lining audio up: two versions of a recording, a part against its mix, a downbeat on a sample.

numpy only. Original offset and level helpers come from bejeweled's combine.py unchanged;
drift-aware local GCC-PHAT tracking, piecewise-affine warping and coherence gating extend
them for clock drift and mid-track discontinuities.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import math

import numpy as np

# The coarse search runs on audio averaged down by this much, which finds the offset
# to within a few samples in a fraction of a second, and the chunks below finish it
DECIMATE = 8
CHUNK_SECONDS = 10.0
REFINE_SAMPLES = 64

# A chunk only votes on the offset when the two correlate this well in it. On Work Bitch
# the chunks over 0.3 all landed within 5 samples of each other, while those under it,
# mostly hooks where the words differ, strayed by up to 470.
CHUNK_CONFIDENCE = 0.3
MIN_CHUNKS = 3

# Chunks further than this from the common offset mean the two versions are different
# edits or run at different speeds, and one offset cannot line them up
STEP_TOLERANCE = 0.002
STEP_AGREEMENT = 0.8

# Every offset another edit lines up at is found from chunks of it this long, each
# searched for across the whole of the first. One offset needs this many chunks behind
# it, since a chorus heard again elsewhere in the song wins the odd chunk on its own.
EXTEND_CHUNK_SECONDS = 5.0
OFFSET_SUPPORT = 2
# Chunks that land within this of each other are one offset, found to the sample after.
# HOT TO GO's chunks strayed by up to 30 ms either way of the true offset, from beats
# that line up a little either side of it too.
CLUSTER_SECONDS = 0.05

# Levels are compared in bands across the range a voice occupies
FFT_SAMPLES = 4096
HOP_SAMPLES = 1024
BAND_EDGES = (100.0, 12000.0)
BANDS = 24


def _mono(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio)
    return audio.mean(axis=1) if audio.ndim == 2 else audio


def _averaged(x: np.ndarray) -> np.ndarray:
    usable = len(x) - len(x) % DECIMATE
    return x[:usable].reshape(-1, DECIMATE).mean(axis=1)


def find_offset(reference: np.ndarray, other: np.ndarray, rate: int) -> int:
    """How many samples the other version runs ahead: reference[t] lines up with
    other[t + offset].

    One offset has to hold for the whole recording. Chunks that disagree mean a different
    edit or a different speed, which is refused rather than lined up out of step.
    """
    a, b = _mono(reference), _mono(other)
    low_a, low_b = _averaged(a), _averaged(b)
    size = 1 << (len(low_a) + len(low_b)).bit_length()
    found = np.fft.irfft(np.conj(np.fft.rfft(low_a, size)) * np.fft.rfft(low_b, size), size)
    lag = int(np.argmax(found))
    coarse = (lag if lag < size // 2 else lag - size) * DECIMATE

    chunk, reach = int(CHUNK_SECONDS * rate), REFINE_SAMPLES
    # Padded so the first and last chunks of two versions that start together still have
    # room to be searched either side
    b = np.pad(b, reach)
    lags = []
    for start in range(0, len(a) - chunk + 1, chunk):
        first = start + coarse
        if first < 0 or first + chunk + 2 * reach > len(b):
            continue
        x, y = a[start:start + chunk], b[first:first + chunk + 2 * reach]
        scores = np.correlate(y, x, mode="valid")
        best = int(np.argmax(scores))
        scale = np.linalg.norm(x) * np.linalg.norm(y[best:best + chunk])
        if scale and scores[best] / scale >= CHUNK_CONFIDENCE:
            lags.append(coarse - reach + best)

    if len(lags) < MIN_CHUNKS:
        raise ValueError("the two versions do not line up, they may not be the same recording")
    offset = int(np.median(lags))
    in_step = sum(abs(lag - offset) <= STEP_TOLERANCE * rate for lag in lags)
    if in_step < STEP_AGREEMENT * len(lags):
        raise ValueError("the two versions drift apart, they are different edits or run at "
                         "different speeds")
    return offset


def candidate_offsets(reference: np.ndarray, other: np.ndarray, rate: int) -> list[int]:
    """Every offset another edit lines up with the reference at, to the sample:
    other[t] is reference[t - offset] wherever that offset holds. An extended mix with a
    repeated chorus has two."""
    a, b = _mono(reference), _mono(other)
    low_a, low_b = _averaged(a), _averaged(b)
    chunk = int(EXTEND_CHUNK_SECONDS * rate / DECIMATE)
    if len(low_a) < chunk or len(low_b) < chunk:
        return []
    size = 1 << (len(low_a) + chunk).bit_length()
    spectrum = np.fft.rfft(low_a, size)
    # The reference's level under every chunk-long window, to score each lag on its own
    energy = np.concatenate([[0.0], np.cumsum(low_a.astype(np.float64) ** 2)])
    window_norm = np.sqrt(np.maximum(energy[chunk:] - energy[:-chunk], 0))

    found = []  # (offset, chunk start), at the full rate
    for start in range(0, len(low_b) - chunk + 1, chunk // 2):
        x = low_b[start:start + chunk]
        norm = np.linalg.norm(x)
        if not norm:
            continue
        scores = np.fft.irfft(np.conj(np.fft.rfft(x, size)) * spectrum, size)
        scores = scores[:len(window_norm)] / (window_norm * norm + 1e-12)
        best = int(np.argmax(scores))
        if scores[best] >= CHUNK_CONFIDENCE:
            found.append(((start - best) * DECIMATE, start * DECIMATE))

    found.sort()
    clusters, tolerance = [], CLUSTER_SECONDS * rate
    for offset, start in found:
        if clusters and offset - clusters[-1][-1][0] <= tolerance:
            clusters[-1].append((offset, start))
        else:
            clusters.append([(offset, start)])

    offsets, reach, full = [], int(tolerance) + DECIMATE, chunk * DECIMATE
    for cluster in clusters:
        if len(cluster) < OFFSET_SUPPORT:
            continue
        middle = int(np.median([offset for offset, _ in cluster]))
        total = np.zeros(2 * reach + 1)
        for _, start in cluster:
            x = b[start:start + full]
            y = place(a, start - middle - reach, len(x) + 2 * reach)
            n = len(x) + len(y)
            total += np.fft.irfft(np.conj(np.fft.rfft(x, n)) * np.fft.rfft(y, n), n)[:2 * reach + 1]
        offset = middle + reach - int(np.argmax(total))
        if not any(abs(offset - o) <= DECIMATE for o in offsets):
            offsets.append(offset)
    return offsets


def place(audio: np.ndarray, offset: int, length: int) -> np.ndarray:
    """Audio on another timeline `length` samples long, where its sample `offset` lands on
    the timeline's first, silent wherever it has nothing. Mono or (frames, channels)."""
    audio = np.asarray(audio)
    out = np.zeros((length, *audio.shape[1:]), dtype=np.float32)
    source, target = max(offset, 0), max(-offset, 0)
    count = min(length - target, len(audio) - source)
    if count > 0:
        out[target:target + count] = audio[source:source + count]
    return out


def start_at(audio: np.ndarray, rate: int, seconds: float, lead: float = 0.0) -> np.ndarray:
    """Audio trimmed or padded at the front so the moment at `seconds`, such as bar 1's
    downbeat, lands `lead` seconds in, to the sample. The end is kept."""
    offset = round((seconds - lead) * rate)
    return place(audio, offset, len(audio) - offset)


def band_power(audio: np.ndarray, rate: int, edges=None) -> np.ndarray:
    """Power per band per frame, bands by frames, in BANDS bands from 100 Hz to 12 kHz
    unless `edges` gives others."""
    audio = np.asarray(audio)
    mono = np.pad(_mono(audio), FFT_SAMPLES // 2)
    frames = np.lib.stride_tricks.sliding_window_view(mono, FFT_SAMPLES)[::HOP_SAMPLES]
    window = np.hanning(FFT_SAMPLES).astype(np.float32)
    freqs = np.fft.rfftfreq(FFT_SAMPLES, 1 / rate)
    if edges is None:
        edges = np.geomspace(*BAND_EDGES, BANDS + 1)
    member = np.stack([(freqs >= low) & (freqs < high)
                       for low, high in zip(edges[:-1], edges[1:])]).astype(np.float32)

    out = np.empty((len(member), len(frames)), dtype=np.float32)
    # A few hundred frames at a time, the whole spectrogram at once is gigabytes
    for start in range(0, len(frames), 256):
        spectrum = np.fft.rfft(frames[start:start + 256] * window, axis=1) / window.sum()
        out[:, start:start + 256] = member @ (np.abs(spectrum) ** 2).T
    return out


def fit_gain(mix: np.ndarray, part: np.ndarray) -> float:
    """The gain at which an aligned part comes out of the mix most completely.

    Parts are often released louder than they sit in the mix, an instrumental having more
    room under its limiter. Whatever else is in the mix does not correlate with the part
    over a whole song, so it does not pull the fit. Neither does whatever of the part
    itself fails to line up, so this is the gain to subtract at, and reads under the level
    the part sits at wherever the two are not one waveform.
    """
    power = float(np.vdot(part, part))
    return float(np.vdot(mix, part)) / power if power else 1.0


def fit_levels(mix: np.ndarray, parts: dict[str, np.ndarray], rate: int) -> dict[str, float]:
    """The gain that brings each aligned stereo part to the level it sits at in the mix.

    The fit is on power in bands and not on the waveform, since a part from another
    master, or one that creeps a few samples against the mix over the song, stops
    correlating long before it stops being the same sound at the same level. Hot N Cold's
    acapella wanders 30 samples either way of its mix and correlates with it at 0.05,
    which fit_gain read as 21.5 dB down where this reads 2.7, and the vocal came out 19 dB
    under two separations of the same mix. Its instrumental, 7 samples out at either end,
    read 3.3 dB down and 2.0 here, which is also what the intro measures with nobody
    singing over it.

    Both parts account for the whole mix between them. One alone leaves the rest of the
    song, which is taken as a level of its own in each band, or all of it would count
    towards the part. What of the rest still rises and falls with the part reads as the
    part, 0.2 dB of Hot N Cold's acapella and 0.3 of its instrumental.
    """
    def power(audio):
        # A channel at a time, a part out of phase between the sides is still there
        return sum(band_power(audio[:, [side]], rate) for side in (0, 1)).astype(np.float64)

    m = power(mix)
    p = [power(part) for part in parts.values()]
    # Every band counts alike, or the fit is of the bass alone
    weight = 1 / (m.mean(axis=1, keepdims=True) + 1e-20)
    if len(p) == 1:
        m, p = m - m.mean(axis=1, keepdims=True), [p[0] - p[0].mean(axis=1, keepdims=True)]
    squared = np.linalg.lstsq(np.stack([(x * weight).ravel() for x in p], axis=1),
                              (m * weight).ravel(), rcond=None)[0]
    # A part whose power the mix does not follow at all has no level to find this way
    return {name: float(np.sqrt(g)) if g > 0 else abs(fit_gain(mix, part))
            for (name, part), g in zip(parts.items(), squared)}


# Drift-aware alignment defaults. GCC-PHAT tracks local delay every 2 s so clock drift
# (5 to 30+ ppm, where 10 ppm rotates 6 kHz by 270 deg over 25 s) is fitted as a smooth
# affine warp per contiguous segment, and discontinuities split into separate segments.
TRACK_WINDOW_SECONDS = 2.0
TRACK_HOP_SECONDS = 1.0
TRACK_SEARCH_SECONDS = 0.25
TRACK_JUMP_TOLERANCE_MS = 1.5
TRACK_MAX_DRIFT_PPM = 500.0
TRACK_PSR_MIN = 5.0
TRACK_BAND = (150.0, 7000.0)

# Global-vs-local (2 s) spectral coherence gates in the 1 to 7 kHz analysis band.
# Residual clock drift collapses global coherence while leaving 2 s coherence intact;
# a fixed offset or phase-scrambled signal collapses absolute coherence across the
# 9-bin smoothing window.
COHERENCE_BAND = (1000.0, 6990.0)
COHERENCE_WINDOW_SECONDS = 2.0
COHERENCE_MIN = 0.32
COHERENCE_RATIO_MIN = 0.90

# Kaiser-windowed sinc table for fractional-sample warping. Linear interpolation loses
# over 8 dB at 6 kHz on 16 kHz audio; a 32-tap Kaiser sinc stays flat across the band.
_SINC_HALF = 16
_SINC_PHASES = 256
_SINC_BETA = 8.0


def _clean_float(value: float | None, digits: int | None = None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits) if digits is not None else float(value)


@dataclass
class AlignmentSegment:
    """One contiguous aligned span on the reference timeline, with an affine delay model.

    `reference[t]` lines up with `other[t + delay_at(t)]`, matching `find_offset`.
    Positive `drift_ppm` means `other` runs faster than `reference`.
    """

    start: float
    end: float
    offset_samples: float | None
    offset_ms: float | None
    drift_ppm: float | None
    coherence: float | None
    coherence_ratio: float | None
    coherent: bool
    points: int
    residual_ms: float | None
    rate: int

    def delay_at(self, sample: float | np.ndarray) -> float | np.ndarray:
        """Delay in samples at reference sample index `sample`."""
        if self.offset_samples is None:
            return np.zeros_like(sample, dtype=np.float64) if isinstance(sample, np.ndarray) else 0.0
        drift = 0.0 if self.drift_ppm is None else self.drift_ppm
        midpoint = 0.5 * (self.start + self.end) * self.rate
        return self.offset_samples + (drift * 1e-6) * (sample - midpoint)

    def to_dict(self) -> dict:
        return {
            "start": _clean_float(self.start, 4),
            "end": _clean_float(self.end, 4),
            "offset_samples": _clean_float(self.offset_samples, 3),
            "offset_ms": _clean_float(self.offset_ms, 3),
            "drift_ppm": _clean_float(self.drift_ppm, 3),
            "coherence": _clean_float(self.coherence, 4),
            "coherence_ratio": _clean_float(self.coherence_ratio, 4),
            "coherent": bool(self.coherent),
            "points": int(self.points),
            "residual_ms": _clean_float(self.residual_ms, 4),
        }


@dataclass
class Alignment:
    """Piecewise-affine drift-aware alignment across a recording."""

    rate: int
    segments: list[AlignmentSegment]
    coherence: float | None
    coherence_ratio: float | None
    coherent: bool
    coverage: float | None = None
    ambiguous: bool = False

    def to_dict(self) -> dict:
        return {
            "rate": int(self.rate),
            "coherence": _clean_float(self.coherence, 4),
            "coherence_ratio": _clean_float(self.coherence_ratio, 4),
            "coherent": bool(self.coherent),
            "coverage": _clean_float(self.coverage, 4),
            "ambiguous": bool(self.ambiguous),
            "segments": [seg.to_dict() for seg in self.segments],
        }


@functools.cache
def _sinc_table() -> tuple[np.ndarray, np.ndarray]:
    """256-phase Kaiser-windowed sinc table (plus endpoint) for vectorized warping."""
    taps = np.arange(-_SINC_HALF + 1, _SINC_HALF + 1, dtype=np.float64)
    fracs = np.linspace(0.0, 1.0, _SINC_PHASES + 1, dtype=np.float64)
    u = taps[None, :] - fracs[:, None]
    win = np.i0(_SINC_BETA * np.sqrt(np.maximum(0.0, 1.0 - (u / _SINC_HALF) ** 2))) / np.i0(_SINC_BETA)
    kernel = np.sinc(u) * win
    kernel /= kernel.sum(axis=1, keepdims=True)
    return taps.astype(np.int64), kernel.astype(np.float32)


def _tukey(n: int, alpha: float = 0.1) -> np.ndarray:
    if n <= 1 or alpha <= 0:
        return np.ones(n, dtype=np.float64)
    w = np.ones(n, dtype=np.float64)
    edge = int(round(0.5 * alpha * (n - 1)))
    if edge > 0:
        t = np.linspace(0.0, np.pi, edge + 1)[:-1]
        ramp = 0.5 * (1.0 - np.cos(t))
        w[:edge] = ramp
        w[-edge:] = ramp[::-1]
    return w


def _smooth9(x: np.ndarray) -> np.ndarray:
    """9-bin moving average with edge padding so boundary bins keep unit gain."""
    if len(x) < 2:
        return x.copy()
    padded = np.pad(x, 4, mode="edge")
    return np.convolve(padded, np.full(9, 1.0 / 9.0), mode="valid")


def _refine_peak(cc: np.ndarray, peak_index: int) -> float:
    """Sub-sample circular peak offset in [-0.5, 0.5] using local sinc zoom + parabola."""
    n = len(cc)
    if n < 8:
        return 0.0
    sign = -1.0 if cc[peak_index] < 0 else 1.0
    half = 8
    offsets = np.arange(-half, half + 1)
    neighborhood = cc[(peak_index + offsets) % n] * sign
    # Evaluate Kaiser-windowed sinc on a 1/16-sample grid around the integer peak
    grid = np.linspace(-0.75, 0.75, 25)
    u = offsets[None, :] - grid[:, None]
    win = np.i0(6.0 * np.sqrt(np.maximum(0.0, 1.0 - (u / (half + 1)) ** 2))) / np.i0(6.0)
    vals = (np.sinc(u) * win) @ neighborhood
    best = int(np.argmax(vals))
    if 0 < best < len(grid) - 1:
        y0, y1, y2 = float(vals[best - 1]), float(vals[best]), float(vals[best + 1])
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-24:
            step = float(grid[1] - grid[0])
            delta = 0.5 * (y0 - y2) / denom
            return float(grid[best] + np.clip(delta, -1.0, 1.0) * step)
    return float(grid[best])


def _gcc_phat_window(
    x: np.ndarray,
    y: np.ndarray,
    rate: int,
    *,
    lag_range: tuple[int, int] | None = None,
    band: tuple[float, float] = TRACK_BAND,
    window_y: bool = True,
) -> tuple[float, float]:
    """Sub-sample delay and peak-to-sidelobe ratio for a single pair of mono arrays.

    Positive delay means `x[t]` matches `y[t + delay]`. `lag_range`, when given, is an
    inclusive `(lo, hi)` lag search window in samples.
    """
    nx, ny = len(x), len(y)
    if nx < 16 or ny < 16:
        return 0.0, 0.0
    ex = float(np.dot(x, x))
    ey = float(np.dot(y, y))
    if ex <= 1e-18 or ey <= 1e-18:
        return 0.0, 0.0

    xw = x * _tukey(nx, 0.1)
    yw = y * _tukey(ny, 0.1) if window_y else y
    nfft = 1 << (nx + ny - 1).bit_length()
    X = np.fft.rfft(xw, nfft)
    Y = np.fft.rfft(yw, nfft)
    cross = np.conj(X) * Y

    freqs = np.fft.rfftfreq(nfft, 1.0 / rate)
    hi_freq = min(band[1], 0.48 * rate)
    sel = (freqs >= band[0]) & (freqs <= hi_freq)
    mag = np.abs(cross)
    if not np.any(sel):
        return 0.0, 0.0
    band_mag = mag[sel]
    if float(band_mag.max()) <= 1e-24:
        return 0.0, 0.0
    # Regularized PHAT: equalizes vocal harmonics across the band while keeping
    # -20 dB broadband headphone bleed below the peak floor so bleed cannot steal lock.
    floor = 0.02 * float(band_mag.max()) + 1e-24
    weighted = np.zeros_like(cross)
    weighted[sel] = cross[sel] / (band_mag + floor)
    cc = np.fft.irfft(weighted, nfft)

    # Physical non-wrapping lag interval for x (len nx) against y (len ny) is
    # [-(nx - 1), ny - 1]. Since nfft >= nx + ny - 1, negative lags map to
    # [nfft - (nx - 1) .. nfft - 1] and positive lags to [0 .. ny - 1] without overlap.
    phys_lo, phys_hi = -(nx - 1), ny - 1
    if lag_range is not None:
        lo = max(phys_lo, int(lag_range[0]))
        hi = min(phys_hi, int(lag_range[1]))
    else:
        lo, hi = phys_lo, phys_hi
    if hi < lo:
        return 0.0, 0.0

    lags_valid = np.arange(lo, hi + 1, dtype=np.int64)
    circ_indices = lags_valid % nfft
    valid = cc[circ_indices]
    idx = int(np.argmax(np.abs(valid)))
    lag_int = int(lags_valid[idx])
    peak_circ = int(circ_indices[idx])

    peak_val = float(abs(cc[peak_circ]))
    guard = max(4, int(0.004 * rate))
    # Build sidelobe statistics excluding a +/-4 ms guard around the peak. For very
    # narrow lag_range (smaller than the guard), fall back to the full physical span.
    side = valid[np.abs(lags_valid - lag_int) > guard]
    if side.size < 32:
        phys_lags = np.arange(phys_lo, phys_hi + 1, dtype=np.int64)
        side = cc[phys_lags[np.abs(phys_lags - lag_int) > guard] % nfft]
    if side.size < 8:
        return float(lag_int), 0.0
    sigma = float(np.std(side))
    psr = (peak_val - float(np.mean(np.abs(side)))) / sigma if sigma > 1e-24 else 0.0
    frac = _refine_peak(cc, peak_circ)
    return float(lag_int) + frac, float(psr)


def gcc_phat_delay(
    reference: np.ndarray,
    other: np.ndarray,
    rate: int,
    *,
    max_lag: int | None = None,
    band: tuple[float, float] = TRACK_BAND,
) -> tuple[float, float]:
    """Sub-sample delay and peak-to-sidelobe ratio via band-limited regularized GCC-PHAT.

    `reference[t]` lines up with `other[t + delay]`.
    """
    a = _mono(reference).astype(np.float64, copy=False)
    b = _mono(other).astype(np.float64, copy=False)
    lag_range = None if max_lag is None else (-int(max_lag), int(max_lag))
    return _gcc_phat_window(a, b, rate, lag_range=lag_range, band=band, window_y=True)


def warp_segment(audio: np.ndarray, start: int, end: int, segment: AlignmentSegment) -> np.ndarray:
    """Resample `audio` onto reference samples `[start, end)` using `segment`'s affine warp."""
    arr = np.asarray(audio, dtype=np.float32)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[:, None]
    n_out = max(0, int(end) - int(start))
    channels = arr.shape[1]
    if n_out == 0 or len(arr) == 0:
        out = np.zeros((n_out, channels), dtype=np.float32)
        return out[:, 0] if is_1d else out

    taps, table = _sinc_table()
    # Pad edges with zeros so gathering [idx - 15 .. idx + 16] never wraps or errors
    pad = _SINC_HALF + 1
    padded = np.pad(arr, ((pad, pad), (0, 0)), mode="constant")
    n_src = len(arr)
    out = np.zeros((n_out, channels), dtype=np.float32)

    chunk = 32768
    for offset in range(0, n_out, chunk):
        stop = min(n_out, offset + chunk)
        ref_idx = np.arange(start + offset, start + stop, dtype=np.float64)
        pos = ref_idx + segment.delay_at(ref_idx)
        in_bounds = (pos >= -_SINC_HALF) & (pos < n_src + _SINC_HALF)
        if not np.any(in_bounds):
            continue
        pos_valid = pos[in_bounds]
        base = np.floor(pos_valid).astype(np.int64)
        frac = pos_valid - base
        phase = frac * _SINC_PHASES
        p0 = np.floor(phase).astype(np.int64)
        p0 = np.clip(p0, 0, _SINC_PHASES - 1)
        alpha = (phase - p0).astype(np.float32)
        weights = (1.0 - alpha)[:, None] * table[p0] + alpha[:, None] * table[p0 + 1]

        gather = base[:, None] + taps[None, :] + pad
        gather = np.clip(gather, 0, len(padded) - 1)
        # Zero samples that fall outside the original source bounds
        valid_tap = (base[:, None] + taps[None, :] >= 0) & (base[:, None] + taps[None, :] < n_src)
        samples = padded[gather] * valid_tap[:, :, None]
        out[offset:stop][in_bounds] = np.einsum("nt,ntc->nc", weights, samples)

    return out[:, 0] if is_1d else out


def warp_audio(audio: np.ndarray, length: int, segments: list[AlignmentSegment]) -> np.ndarray:
    """Warp `audio` onto a timeline of `length` samples using piecewise-affine `segments`."""
    arr = np.asarray(audio, dtype=np.float32)
    is_1d = arr.ndim == 1
    shape = (length,) if is_1d else (length, arr.shape[1])
    out = np.zeros(shape, dtype=np.float32)
    for seg in segments:
        s = max(0, int(round(seg.start * seg.rate)))
        e = min(length, int(round(seg.end * seg.rate)))
        if e > s:
            out[s:e] = warp_segment(arr, s, e, seg)
    return out


def _stft_mono(audio: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    mono = _mono(audio).astype(np.float64, copy=False)
    if len(mono) < n_fft:
        return np.zeros((0, n_fft // 2 + 1), dtype=np.complex128)
    frames = np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::hop]
    window = np.hanning(n_fft)
    return np.fft.rfft(frames * window[None, :], axis=1)


def alignment_coherence(
    reference: np.ndarray,
    aligned: np.ndarray,
    rate: int,
    *,
    window_seconds: float = COHERENCE_WINDOW_SECONDS,
    band: tuple[float, float] = COHERENCE_BAND,
) -> tuple[float | None, float | None]:
    """Absolute spectral coherence and global-vs-local (2 s) coherence ratio.

    Computed in the 1 to 7 kHz analysis band with 9-bin smoothing matching the residual
    transfer estimator. Uncorrected drift rotates phase across 2 s chunks and lowers the
    ratio below 0.90; fixed offsets or unrelated signals lower absolute coherence below
    0.32. Returns `(None, None)` when the aligned stem has no active energy.
    """
    n = min(len(reference), len(aligned))
    n_fft = max(64, int(round(0.1 * rate)))
    hop = max(1, n_fft // 2)
    if n < n_fft:
        return None, None

    X = _stft_mono(reference[:n], n_fft, hop)
    A = _stft_mono(aligned[:n], n_fft, hop)
    if len(X) < 2:
        return None, None

    freqs = np.fft.rfftfreq(n_fft, 1.0 / rate)
    hi = min(band[1], 0.48 * rate)
    sel = (freqs >= band[0]) & (freqs <= hi)
    if not np.any(sel):
        return None, None

    Xb = X[:, sel]
    Ab = A[:, sel]
    ea = (np.abs(Ab) ** 2).sum(axis=1)
    max_ea = float(ea.max()) if ea.size else 0.0
    if max_ea <= 1e-12:
        return None, None
    # Restrict to active frames of `aligned` so long instrumental breaks in a vocal stem
    # do not drag down global coherence relative to active 2 s chunks.
    active = ea > max(1e-12, 0.01 * float(np.percentile(ea, 95)))
    if int(active.sum()) < 2:
        return None, None

    Xa = Xb[active]
    Aa = Ab[active]
    cross_all = Xa * Aa.conj()
    s_xa = _smooth9(cross_all.sum(axis=0))
    s_xx = _smooth9((np.abs(Xa) ** 2).sum(axis=0))
    s_aa = _smooth9((np.abs(Aa) ** 2).sum(axis=0))
    denom_c = np.sqrt(np.maximum(s_xx * s_aa, 1e-36))
    c_bin = np.clip(np.abs(s_xa) / denom_c, 0.0, 1.0)
    w_f = s_aa
    w_sum = float(w_f.sum())
    if w_sum <= 1e-24:
        return None, None
    abs_coh = float((w_f * c_bin).sum() / w_sum)

    # Penalize fixed offsets (> 3 ms) even on sparse harmonic signals where 9-bin
    # smoothing spans only a single harmonic line and misses the linear phase ramp.
    raw_cross = cross_all.sum(axis=0)
    raw_norm = np.sqrt(np.maximum((np.abs(Xa) ** 2).sum(axis=0) * (np.abs(Aa) ** 2).sum(axis=0), 1e-36))
    spec_full = np.zeros(n_fft // 2 + 1, dtype=np.complex128)
    spec_full[sel] = raw_cross / (raw_norm + 1e-12 * float(np.max(raw_norm)) + 1e-24)
    ir = np.abs(np.fft.irfft(spec_full, n_fft))
    near = max(2, int(round(0.003 * rate)))
    peak_all = float(ir.max())
    if peak_all > 1e-24:
        peak_near = float(max(ir[:near + 1].max(), ir[-near:].max()))
        abs_coh *= min(1.0, peak_near / peak_all)

    # Local 2 s cross-spectra: by the triangle inequality |sum_k P_k| / sum_k |P_k| is
    # near 1.0 only when every 2 s chunk shares the same phase across the segment.
    chunk_frames = max(2, int(round(window_seconds * rate / hop)))
    n_frames = len(Xb)
    local_mag_sum = np.zeros(Xb.shape[1], dtype=np.float64)
    global_complex = np.zeros(Xb.shape[1], dtype=np.complex128)
    for start in range(0, n_frames, chunk_frames):
        stop = min(n_frames, start + chunk_frames)
        act_slice = active[start:stop]
        if not np.any(act_slice):
            continue
        p_k = _smooth9((Xb[start:stop][act_slice] * Ab[start:stop][act_slice].conj()).sum(axis=0))
        global_complex += p_k
        local_mag_sum += np.abs(p_k)

    local_total = float(local_mag_sum.sum())
    if local_total <= 1e-24:
        return abs_coh, None
    ratio = float(np.clip(np.abs(global_complex).sum() / local_total, 0.0, 1.0))
    return abs_coh, ratio


def _global_coarse_offset(
    a: np.ndarray,
    b: np.ndarray,
    rate: int,
    max_shift_samples: int | None,
    *,
    prefer_offset: float | None = None,
) -> tuple[float, float, bool] | None:
    """Consensus coarse offset across 4 s chunks on decimated audio.

    Returns `(offset_samples, psr, ambiguous)`. Masks each chunk to its physical
    non-wrapping lag interval `[-(win - 1), len(bl) - 1]` so short candidates inside
    longer mixes never alias mod `nfft`, and precomputes `rfft(bl)` once across chunks.
    """
    dec = max(1, rate // 4000)
    r_low = rate / dec
    al = a[:len(a) - len(a) % dec].reshape(-1, dec).mean(axis=1) if dec > 1 else a
    bl = b[:len(b) - len(b) % dec].reshape(-1, dec).mean(axis=1) if dec > 1 else b
    if len(al) < 64 or len(bl) < 64:
        return None

    win = min(len(al), max(int(round(4.0 * r_low)), 64))
    hop = max(1, win // 2 if len(al) < 3 * win else win)
    band_low = (120.0, min(1800.0, 0.45 * r_low))

    if max_shift_samples is None:
        lo_off = -(len(al) - win // 2)
        hi_off = len(bl) - win // 2
    else:
        lim = max(1, int(math.ceil(max_shift_samples / dec)))
        lo_off, hi_off = -lim, lim
    if hi_off < lo_off:
        return None

    n_off = hi_off - lo_off + 1
    accum = np.zeros(n_off, dtype=np.float64)
    counts = np.zeros(n_off, dtype=np.float64)
    n_chunks = 0
    blur_half = min(max(1, int(round(0.012 * r_low))), max(0, (n_off - 1) // 2))
    if blur_half > 0:
        blur = np.hanning(2 * blur_half + 1)
        blur /= blur.sum()
    else:
        blur = None

    chunk_starts = list(range(0, max(1, len(al) - win + 1), hop))
    if chunk_starts[-1] + win < len(al) and len(al) - win > chunk_starts[-1]:
        chunk_starts.append(len(al) - win)

    # Precompute target FFT and frequency mask once for all chunks of identical length `win`
    nfft = 1 << (win + len(bl) - 1).bit_length()
    Y = np.fft.rfft(bl, nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / r_low)
    sel = (freqs >= band_low[0]) & (freqs <= band_low[1])
    if not np.any(sel):
        return None
    tukey_win = _tukey(win, 0.1)
    offs_int = np.arange(lo_off, hi_off + 1, dtype=np.int64)
    phys_lo_k, phys_hi_k = -(win - 1), len(bl) - 1
    phys_k = np.arange(phys_lo_k, phys_hi_k + 1, dtype=np.int64) % nfft

    for start in chunk_starts:
        chunk_a = al[start:start + win]
        if float(np.dot(chunk_a, chunk_a)) <= 1e-12:
            continue
        X = np.fft.rfft(chunk_a * tukey_win, nfft)
        cross = np.conj(X) * Y
        mag = np.abs(cross)
        if float(mag[sel].max()) <= 1e-24:
            continue
        floor = 0.02 * float(mag[sel].max()) + 1e-24
        weighted = np.zeros_like(cross)
        weighted[sel] = cross[sel] / (mag[sel] + floor)
        cc = np.abs(np.fft.irfft(weighted, nfft))
        # Z-score over physical lags only, and mask out-of-range offsets so % nfft never aliases
        cc_phys = cc[phys_k]
        sigma = float(np.std(cc_phys))
        if sigma <= 1e-24:
            continue
        mean_cc = float(np.mean(cc_phys))
        raw_lags = offs_int + start
        in_range = (raw_lags >= phys_lo_k) & (raw_lags <= phys_hi_k)
        if not np.any(in_range):
            continue
        curve = np.zeros(n_off, dtype=np.float64)
        curve[in_range] = (cc[raw_lags[in_range] % nfft] - mean_cc) / sigma
        if blur is not None:
            curve = np.convolve(curve, blur, mode="same")
        accum += curve
        counts[in_range] += 1.0
        n_chunks += 1

    if n_chunks == 0:
        return None
    # Normalize by sqrt(counts) so multi-chunk consensus beats single-chunk edge coincidences
    # without unfairly penalizing short candidates inside longer mixes.
    norm_accum = accum / np.sqrt(np.maximum(counts, 1.0))
    offs = offs_int.astype(np.float64)
    overlap = np.maximum(0.0, np.minimum(len(al), len(bl) - offs) - np.maximum(0.0, -offs))
    score = norm_accum + 0.05 * (overlap / max(1.0, float(min(len(al), len(bl)))))

    best_idx = int(np.argmax(score))
    best_val = float(norm_accum[best_idx])
    guard = max(4, int(round(0.025 * r_low)))
    side = np.concatenate([norm_accum[:max(0, best_idx - guard)], norm_accum[min(n_off, best_idx + guard + 1):]])
    if side.size < 8:
        return float((lo_off + best_idx) * dec), 0.0, False
    sigma = float(np.std(side))
    psr = (best_val - float(np.mean(side))) / sigma if sigma > 1e-24 else 0.0

    # Check for a strong competing repeat hypothesis separated by > 0.25 s; return its
    # offset so `track_alignment` can compare full-rate coherence rather than flagging
    # ambiguity on coarse envelope similarity alone.
    far_guard = max(guard, int(round(0.25 * r_low)))
    comp_mask = np.abs(offs_int - (lo_off + best_idx)) > far_guard
    competitor: float | None = None
    if np.any(comp_mask):
        comp_indices = np.flatnonzero(comp_mask)
        second_local = int(np.argmax(norm_accum[comp_indices]))
        second_idx = int(comp_indices[second_local])
        second_val = float(norm_accum[second_idx])
        if best_val > 0 and second_val >= 0.92 * best_val:
            if prefer_offset is not None:
                pref_low = prefer_offset / dec
                near_ties = np.flatnonzero(norm_accum >= 0.90 * best_val)
                chosen = near_ties[int(np.argmin(np.abs(offs[near_ties] - pref_low)))]
                best_idx = int(chosen)
            else:
                competitor = float((lo_off + second_idx) * dec)

    return float((lo_off + best_idx) * dec), float(psr), competitor


def _fit_affine_robust(
    ts: np.ndarray,
    ds: np.ndarray,
    base_weights: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Robustly fit `d(t) = intercept + slope * (t - t_mid)`.

    Returns `(t_mid, intercept, slope, residual_rms_samples)`.
    """
    t_mid = float(0.5 * (ts[0] + ts[-1]))
    if len(ts) == 1 or float(ts[-1] - ts[0]) <= 1e-6:
        return t_mid, float(np.median(ds)), 0.0, 0.0
    x = ts - t_mid
    bw = np.ones(len(ts), dtype=np.float64) if base_weights is None else np.asarray(base_weights, dtype=np.float64)
    bw = np.maximum(bw / (float(np.max(bw)) + 1e-24), 1e-3)
    w = bw.copy()
    intercept, slope = float(np.median(ds)), 0.0
    for _ in range(5):
        sw = np.sqrt(w)
        A = np.column_stack([np.ones_like(x), x])
        sol = np.linalg.lstsq(A * sw[:, None], ds * sw, rcond=None)[0]
        intercept, slope = float(sol[0]), float(sol[1])
        res = ds - (intercept + slope * x)
        if len(ts) < 5:
            break
        mad = float(np.median(np.abs(res)))
        scale = max(0.35, 1.4826 * mad)
        # Huber-like reweighting suppresses isolated noisy or open-mic bleed windows
        r_abs = np.abs(res)
        huber = np.where(r_abs <= 2.0 * scale, 1.0, (2.0 * scale) / (r_abs + 1e-12))
        w = bw * huber
    res = ds - (intercept + slope * x)
    rms = float(np.sqrt(np.sum(bw * (res ** 2)) / (np.sum(bw) + 1e-24)))
    return t_mid, intercept, slope, rms


def _refine_split(
    a: np.ndarray,
    b: np.ndarray,
    rate: int,
    left_model: tuple[float, float, float],
    right_model: tuple[float, float, float],
    lo: int,
    hi: int,
) -> int:
    """Locate the discontinuity between two adjacent affine segments to ~0.125 s."""
    lo = max(0, int(lo))
    hi = min(len(a), int(hi))
    block = max(64, int(round(0.25 * rate)))
    step = max(32, block // 2)
    if hi - lo <= block:
        return (lo + hi) // 2

    def score_at(s: int, model: tuple[float, float, float]) -> float:
        t_mid, intercept, slope = model
        x = a[s:s + block]
        nx = float(np.dot(x, x))
        if nx <= 1e-14:
            return 0.0
        d = int(round(intercept + slope * (s + 0.5 * block - t_mid)))
        y = place(b, s + d, block).astype(np.float64)
        ny = float(np.dot(y, y))
        if ny <= 1e-14:
            return 0.0
        return float(abs(np.dot(x, y)) / math.sqrt(nx * ny))

    starts = list(range(lo, hi - block + 1, step))
    if len(starts) < 2:
        return (lo + hi) // 2
    diffs = np.array([score_at(s, left_model) - score_at(s, right_model) for s in starts])
    # Best split index k maximizes sum(left_adv[:k]) - sum(left_adv[k:])
    cumsum = np.concatenate([[0.0], np.cumsum(diffs)])
    total = cumsum[-1]
    objective = 2.0 * cumsum - total
    best_k = int(np.argmax(objective))
    if best_k == 0:
        return starts[0]
    if best_k >= len(starts):
        return starts[-1] + block
    return starts[best_k]


def _active_frame_energies(audio: np.ndarray, rate: int) -> tuple[np.ndarray, float]:
    """Broadband (200-6990 Hz) frame energies on 100 ms / 50%-overlap Hann frames."""
    n_fft = max(64, int(round(0.1 * rate)))
    hop = max(1, n_fft // 2)
    step = hop / rate
    spec = _stft_mono(audio, n_fft, hop)
    if len(spec) == 0:
        return np.zeros(0, dtype=np.float64), step
    freqs = np.fft.rfftfreq(n_fft, 1.0 / rate)
    sel = (freqs >= 200.0) & (freqs <= min(6990.0, 0.48 * rate))
    if not np.any(sel):
        return np.zeros(len(spec), dtype=np.float64), step
    return (np.abs(spec[:, sel]) ** 2).sum(axis=1), step


def _compute_coverage(
    other: np.ndarray,
    warped: np.ndarray,
    segments: list[AlignmentSegment],
    rate: int,
) -> float | None:
    """Fraction of `other`'s active time covered by coherent aligned segments."""
    e_oth, step = _active_frame_energies(other, rate)
    if e_oth.size == 0 or float(e_oth.max()) <= 1e-12:
        return None
    thresh = max(1e-12, 0.01 * float(np.percentile(e_oth, 95)))
    total_active = float((e_oth > thresh).sum()) * step
    if total_active <= 0.0:
        return None
    coh_active = 0.0
    for seg in segments:
        if not seg.coherent:
            continue
        s_idx = max(0, int(round(seg.start * rate)))
        e_idx = min(len(warped), int(round(seg.end * rate)))
        if e_idx <= s_idx:
            continue
        e_seg, _ = _active_frame_energies(warped[s_idx:e_idx], rate)
        coh_active += float((e_seg > thresh).sum()) * step
    return float(min(1.0, coh_active / total_active))


def _split_incoherent_spans(
    ref_seg: np.ndarray,
    piece: np.ndarray,
    seg: AlignmentSegment,
    rate: int,
    min_coherence: float,
    min_coherence_ratio: float,
) -> list[AlignmentSegment]:
    """Check 2 s local coherence inside a fitted segment and split out incoherent sub-spans
    (e.g. an unrecovered edit jump or a time-stretched half that still passes global coherence).
    """
    n_seg = len(ref_seg)
    block = max(256, int(round(COHERENCE_WINDOW_SECONDS * rate)))
    if n_seg < 2 * block:
        coh, ratio = alignment_coherence(ref_seg, piece, rate)
        seg.coherence = coh
        seg.coherence_ratio = ratio
        seg.coherent = (coh is not None and ratio is not None
                        and coh >= min_coherence and ratio >= min_coherence_ratio)
        return [seg]

    edges = list(range(0, n_seg, block))
    if n_seg - edges[-1] < block // 2 and len(edges) > 1:
        edges[-1] = n_seg
    else:
        edges.append(n_seg)

    # Compute segment-wide active energy floor so silent instrumental breaks in a vocal
    # stem (which only contain -70 dB codec dither) are treated as silent, not incoherent.
    seg_e, _ = _active_frame_energies(piece, rate)
    seg_floor = max(1e-12, 0.01 * float(np.percentile(seg_e, 95))) if seg_e.size else 1e-12

    labels: list[str] = []
    local_min = 0.85 * min_coherence
    for b0, b1 in zip(edges[:-1], edges[1:]):
        blk_e, _ = _active_frame_energies(piece[b0:b1], rate)
        if blk_e.size == 0 or float(blk_e.max()) <= seg_floor:
            labels.append("silent")
            continue
        l_coh, _ = alignment_coherence(ref_seg[b0:b1], piece[b0:b1], rate)
        if l_coh is None:
            labels.append("silent")
        elif l_coh >= local_min:
            labels.append("ok")
        else:
            labels.append("bad")

    non_silent = {lbl for lbl in labels if lbl != "silent"}
    if len(non_silent) <= 1:
        coh, ratio = alignment_coherence(ref_seg, piece, rate)
        seg.coherence = coh
        seg.coherence_ratio = ratio
        seg.coherent = (coh is not None and ratio is not None
                        and coh >= min_coherence and ratio >= min_coherence_ratio)
        return [seg]

    # Propagate labels across silent pauses from nearest active block
    filled = list(labels)
    for i, lbl in enumerate(filled):
        if lbl != "silent":
            continue
        left = next((filled[j] for j in range(i - 1, -1, -1) if filled[j] != "silent"), None)
        right = next((filled[j] for j in range(i + 1, len(filled)) if filled[j] != "silent"), None)
        filled[i] = left or right or "bad"

    out: list[AlignmentSegment] = []
    run_start = 0
    s_base = int(round(seg.start * rate))
    for i in range(1, len(filled) + 1):
        if i < len(filled) and filled[i] == filled[run_start]:
            continue
        b0, b1 = edges[run_start], edges[i]
        sub_s = s_base + b0
        sub_e = s_base + b1
        coh, ratio = alignment_coherence(ref_seg[b0:b1], piece[b0:b1], rate)
        ok = (coh is not None and ratio is not None
              and coh >= min_coherence and ratio >= min_coherence_ratio)
        mid_delay = seg.delay_at(0.5 * (sub_s + sub_e))
        out.append(AlignmentSegment(
            start=sub_s / rate,
            end=sub_e / rate,
            offset_samples=float(mid_delay) if seg.offset_samples is not None else None,
            offset_ms=1000.0 * float(mid_delay) / rate if seg.offset_samples is not None else None,
            drift_ppm=seg.drift_ppm,
            coherence=coh,
            coherence_ratio=ratio,
            coherent=ok,
            points=seg.points if ok else 0,
            residual_ms=seg.residual_ms if ok else None,
            rate=rate,
        ))
        run_start = i
    return out


def track_alignment(
    reference: np.ndarray,
    other: np.ndarray,
    rate: int,
    *,
    window_seconds: float = TRACK_WINDOW_SECONDS,
    hop_seconds: float = TRACK_HOP_SECONDS,
    max_shift_seconds: float | None = None,
    search_seconds: float = TRACK_SEARCH_SECONDS,
    jump_tolerance_ms: float = TRACK_JUMP_TOLERANCE_MS,
    min_coherence: float = COHERENCE_MIN,
    min_coherence_ratio: float = COHERENCE_RATIO_MIN,
) -> tuple[Alignment, np.ndarray]:
    """Track local delay with GCC-PHAT, split at discontinuities, and piecewise-affine warp
    `other` onto `reference`'s timeline.

    Returns `(alignment, warped_other)`. When alignment cannot be locked or fails the
    coherence gates (`coherence >= min_coherence` and `coherence_ratio >= min_coherence_ratio`),
    `alignment.coherent` is False rather than raising so callers can emit `inconclusive`.
    """
    ref_arr = np.asarray(reference, dtype=np.float32)
    oth_arr = np.asarray(other, dtype=np.float32)
    a = _mono(ref_arr).astype(np.float64, copy=False)
    b = _mono(oth_arr).astype(np.float64, copy=False)
    n_ref = len(a)
    duration = n_ref / rate if n_ref else 0.0

    if n_ref < 64 or len(b) < 64 or float(np.dot(a, a)) <= 1e-16 or float(np.dot(b, b)) <= 1e-16:
        empty = np.zeros((n_ref, *oth_arr.shape[1:]), dtype=np.float32)
        return Alignment(rate=rate, segments=[], coherence=None, coherence_ratio=None,
                         coherent=False, coverage=None, ambiguous=False), empty

    win = min(n_ref, max(256, int(round(window_seconds * rate))))
    hop = max(128, int(round(hop_seconds * rate)))
    search = max(32, int(round(search_seconds * rate)))
    max_shift = None if max_shift_seconds is None else max(1, int(round(max_shift_seconds * rate)))

    # Consensus global coarse offset handles arbitrary offsets and drift without jumping
    # across repeated choruses or loops.
    competitor_offset: float | None = None
    if max_shift is not None and max_shift <= search:
        primary_anchor = 0.0
        local_reach = max_shift
    else:
        found_coarse = _global_coarse_offset(a, b, rate, max_shift)
        if found_coarse is None or found_coarse[1] < 3.5:
            placed = place(oth_arr, 0, n_ref)
            coh, ratio = alignment_coherence(ref_arr, placed, rate)
            ok = (coh is not None and ratio is not None
                  and coh >= min_coherence and ratio >= min_coherence_ratio)
            seg = AlignmentSegment(
                start=0.0, end=duration,
                offset_samples=0.0 if ok else None,
                offset_ms=0.0 if ok else None,
                drift_ppm=0.0 if ok else None,
                coherence=coh, coherence_ratio=ratio, coherent=ok, points=0, residual_ms=None, rate=rate,
            )
            cov = _compute_coverage(oth_arr, placed, [seg], rate) if ok else 0.0
            return Alignment(rate=rate, segments=[seg], coherence=coh, coherence_ratio=ratio,
                             coherent=ok, coverage=cov, ambiguous=False), placed
        primary_anchor, _, competitor_offset = found_coarse
        local_reach = search

    # Local GCC-PHAT delay tracking every hop_seconds (default 2 s window, 1 s hop)
    starts = list(range(0, max(1, n_ref - win + 1), hop))
    if starts[-1] + win < n_ref and n_ref - (starts[-1] + win) >= win // 2:
        starts.append(n_ref - win)

    tracked: list[tuple[float, float, float]] = []
    coarse_int = int(round(primary_anchor))
    unlocked: list[int] = []
    # Compute reference energy scale on `other` so quiet open-mic pause windows with
    # only -20 dB headphone bleed do not outvote active vocal windows.
    win_energies = [float(np.mean(place(b, s + coarse_int, win) ** 2)) for s in starts]
    p90_e = float(np.percentile(win_energies, 90)) if win_energies else 0.0
    min_win_e = max(1e-12, 0.02 * p90_e)
    for idx_s, s in enumerate(starts):
        x = a[s:s + win]
        if float(np.dot(x, x)) <= 1e-12:
            continue
        center = s + 0.5 * win
        e_b = win_energies[idx_s]
        if e_b < min_win_e:
            continue
        y = place(b, s + coarse_int - local_reach, win + 2 * local_reach).astype(np.float64)
        if float(np.dot(y, y)) <= 1e-12:
            unlocked.append(idx_s)
            continue
        lag, psr = _gcc_phat_window(x, y, rate, lag_range=(0, 2 * local_reach), band=TRACK_BAND, window_y=False)
        if psr >= TRACK_PSR_MIN:
            delay = coarse_int + (lag - local_reach)
            tracked.append((center, float(delay), float(e_b)))
        else:
            unlocked.append(idx_s)

    # If a contiguous run of >=2 windows failed near the primary offset (large edit jump > search_seconds),
    # try finding a secondary coarse offset for that span alone, preferring repeats nearest primary_anchor.
    if max_shift is None and len(unlocked) >= 2:
        runs: list[list[int]] = [[unlocked[0]]]
        for idx_s in unlocked[1:]:
            if idx_s == runs[-1][-1] + 1:
                runs[-1].append(idx_s)
            else:
                runs.append([idx_s])
        for run in runs:
            if len(run) < 2:
                continue
            r_start = starts[run[0]]
            r_end = min(n_ref, starts[run[-1]] + win)
            sub_coarse = _global_coarse_offset(
                a[r_start:r_end], b, rate, None, prefer_offset=primary_anchor + r_start,
            )
            if sub_coarse is None or sub_coarse[1] < 4.5:
                continue
            sec_int = int(round(sub_coarse[0] - r_start))
            if abs(sec_int - coarse_int) <= local_reach:
                continue
            for idx_s in run:
                s = starts[idx_s]
                x = a[s:s + win]
                y = place(b, s + sec_int - local_reach, win + 2 * local_reach).astype(np.float64)
                if float(np.dot(y, y)) <= 1e-12:
                    continue
                lag, psr = _gcc_phat_window(x, y, rate, lag_range=(0, 2 * local_reach), band=TRACK_BAND, window_y=False)
                if psr >= TRACK_PSR_MIN:
                    e_b = float(np.mean(place(b, s + sec_int, win) ** 2))
                    tracked.append((s + 0.5 * win, float(sec_int + (lag - local_reach)), max(e_b, 1e-12)))
        tracked.sort(key=lambda pt: pt[0])

    if not tracked:
        # No high-PSR local peaks: place at primary coarse anchor and gate by coherence
        offset_int = coarse_int
        placed = place(oth_arr, offset_int, n_ref)
        coh, ratio = alignment_coherence(ref_arr, placed, rate)
        ok = (coh is not None and ratio is not None
              and coh >= min_coherence and ratio >= min_coherence_ratio)
        seg = AlignmentSegment(
            start=0.0, end=duration,
            offset_samples=float(offset_int) if ok else None,
            offset_ms=1000.0 * offset_int / rate if ok else None,
            drift_ppm=0.0 if ok else None,
            coherence=coh, coherence_ratio=ratio, coherent=ok, points=0, residual_ms=None, rate=rate,
        )
        cov = _compute_coverage(oth_arr, placed, [seg], rate) if ok else 0.0
        return Alignment(rate=rate, segments=[seg], coherence=coh, coherence_ratio=ratio,
                         coherent=ok, coverage=cov, ambiguous=False), placed

    jump_tol = jump_tolerance_ms * 1e-3 * rate
    drift_slack = TRACK_MAX_DRIFT_PPM * 1e-6

    # Reject isolated 1-point tracking glitches whose neighbours agree with each other
    cleaned: list[tuple[float, float, float]] = []
    for i, pt in enumerate(tracked):
        if 0 < i < len(tracked) - 1:
            t_prev, d_prev, _ = tracked[i - 1]
            t_next, d_next, _ = tracked[i + 1]
            if abs(d_next - d_prev) <= jump_tol + drift_slack * (t_next - t_prev):
                interp = d_prev + (d_next - d_prev) * (pt[0] - t_prev) / max(1.0, t_next - t_prev)
                if abs(pt[1] - interp) > jump_tol:
                    continue
        cleaned.append(pt)
    if not cleaned:
        cleaned = tracked

    # Split into contiguous segments wherever delay jumps past tolerance
    groups: list[list[tuple[float, float, float]]] = [[cleaned[0]]]
    for pt in cleaned[1:]:
        prev_t, prev_d, _ = groups[-1][-1]
        allowed = jump_tol + drift_slack * max(0.0, pt[0] - prev_t)
        if abs(pt[1] - prev_d) > allowed:
            groups.append([pt])
        else:
            groups[-1].append(pt)

    # Drop stray single-point noise groups when surrounded by valid multi-point segments,
    # then merge adjacent groups whose affine models actually agree.
    if len(groups) > 1:
        filtered = [g for g in groups if len(g) >= 2]
        if filtered:
            groups = filtered
    merged: list[list[tuple[float, float, float]]] = [groups[0]]
    for grp in groups[1:]:
        t0, d0, s0, _ = _fit_affine_robust(np.array([p[0] for p in merged[-1]]),
                                           np.array([p[1] for p in merged[-1]]))
        pred = d0 + s0 * (grp[0][0] - t0)
        if abs(grp[0][1] - pred) <= jump_tol:
            merged[-1].extend(grp)
        else:
            merged.append(grp)
    groups = merged

    # Fit robust affine drift model per segment and locate exact discontinuity boundaries
    models = []
    for grp in groups:
        ts = np.array([p[0] for p in grp], dtype=np.float64)
        ds = np.array([p[1] for p in grp], dtype=np.float64)
        ws = np.array([p[2] for p in grp], dtype=np.float64)
        models.append((*_fit_affine_robust(ts, ds, ws), len(grp), float(ts[0]), float(ts[-1])))

    boundaries = [0]
    for i in range(len(models) - 1):
        left = models[i]
        right = models[i + 1]
        lo = int(max(0.0, left[6] - 0.5 * win))
        hi = int(min(n_ref, right[5] + 0.5 * win))
        split = _refine_split(a, b, rate, left[:3], right[:3], lo, hi)
        split = max(boundaries[-1] + 1, min(n_ref - 1, split))
        boundaries.append(split)
    boundaries.append(n_ref)

    segments: list[AlignmentSegment] = []
    warped = np.zeros((n_ref, *oth_arr.shape[1:]), dtype=np.float32)
    for i, model in enumerate(models):
        t_mid, intercept, slope, rms, count, _, _ = model
        s_idx, e_idx = boundaries[i], boundaries[i + 1]
        if e_idx <= s_idx:
            continue
        seg_mid = 0.5 * (s_idx + e_idx)
        offset_at_mid = intercept + slope * (seg_mid - t_mid)
        seg = AlignmentSegment(
            start=s_idx / rate,
            end=e_idx / rate,
            offset_samples=float(offset_at_mid),
            offset_ms=1000.0 * float(offset_at_mid) / rate,
            drift_ppm=float(slope * 1e6),
            coherence=None,
            coherence_ratio=None,
            coherent=False,
            points=count,
            residual_ms=1000.0 * rms / rate if count >= 2 else None,
            rate=rate,
        )
        piece = warp_segment(oth_arr, s_idx, e_idx, seg)
        warped[s_idx:e_idx] = piece
        # Split out any incoherent sub-spans (e.g. unrecovered jumps or time-stretched passages)
        segments.extend(_split_incoherent_spans(
            ref_arr[s_idx:e_idx], piece, seg, rate, min_coherence, min_coherence_ratio,
        ))

    # Duration-weighted summary across coherent segments (or all measured segments if none passed)
    measured = [s for s in segments if s.coherence is not None and s.coherence_ratio is not None]
    pool = [s for s in measured if s.coherent] or measured
    if pool:
        weights = np.array([max(1e-6, s.end - s.start) for s in pool], dtype=np.float64)
        total_coh = float(np.sum(weights * [s.coherence for s in pool]) / np.sum(weights))
        total_ratio = float(np.sum(weights * [s.coherence_ratio for s in pool]) / np.sum(weights))
        overall_ok = any(s.coherent for s in segments)
    else:
        total_coh, total_ratio, overall_ok = None, None, False

    # Only flag ambiguity if a distant competing coarse hypothesis achieves comparable
    # full-rate coherence to the chosen alignment.
    ambiguous = False
    if competitor_offset is not None and overall_ok and total_coh is not None:
        comp_placed = place(oth_arr, int(round(competitor_offset)), n_ref)
        comp_coh, comp_ratio = alignment_coherence(ref_arr, comp_placed, rate)
        if (comp_coh is not None and comp_ratio is not None
                and comp_coh >= min_coherence and comp_ratio >= min_coherence_ratio
                and comp_coh >= 0.85 * total_coh):
            ambiguous = True

    coverage = _compute_coverage(oth_arr, warped, segments, rate)
    return Alignment(
        rate=rate,
        segments=segments,
        coherence=total_coh,
        coherence_ratio=total_ratio,
        coherent=overall_ok,
        coverage=coverage,
        ambiguous=ambiguous,
    ), warped
