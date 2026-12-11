"""Loudness as EBU R128 measures it: integrated loudness, loudness range and true peak.

ITU-R BS.1770-4's K-weighting and gating, with the filters worked out for any sample
rate as libebur128 does, so pcmusic reads the same as FFmpeg's ebur128 filter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import signal

# Blocks for momentary loudness, and the step between them
BLOCK = 0.4
STEP = 0.1
SHORT_TERM = 3.0
ABSOLUTE_GATE = -70.0
RELATIVE_GATE = -10.0
RANGE_GATE = -20.0
# Apple's Sound Check level, which pink diamond plays every song at
SOUND_CHECK = -16.0


def _k_filter(rate: int) -> np.ndarray:
    """The two K-weighting biquads for a sample rate, as second-order sections."""
    # High shelf, the head's effect on a sound arriving from in front
    f0, gain, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / rate)
    vh = 10 ** (gain / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0,
             1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    # High pass, the RLB weighting
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / rate)
    a0 = 1 + k / q + k * k
    highpass = [1, -2, 1, 1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return np.array([shelf, highpass])


def _channels(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.ndim != 2 or audio.shape[1] > 2:
        raise ValueError("loudness is measured on mono or stereo audio of shape (frames, channels)")
    return audio


def _power(audio: np.ndarray, rate: int, window: float) -> np.ndarray:
    """K-weighted mean square, summed over channels, for each window every STEP seconds."""
    weighted = signal.sosfilt(_k_filter(rate), _channels(audio), axis=0)
    square = np.concatenate([[0.0], np.cumsum((weighted ** 2).sum(axis=1))])
    size, hop = round(window * rate), round(STEP * rate)
    if len(weighted) < size:
        return np.zeros(0)
    starts = np.arange(0, len(weighted) - size + 1, hop)
    return (square[starts + size] - square[starts]) / size


def _lufs(power) -> np.ndarray | float:
    with np.errstate(divide="ignore"):
        return -0.691 + 10 * np.log10(power)


def momentary(audio: np.ndarray, rate: int) -> np.ndarray:
    """Loudness over 400 ms windows every 100 ms, in LUFS."""
    return _lufs(_power(audio, rate, BLOCK))


def short_term(audio: np.ndarray, rate: int) -> np.ndarray:
    """Loudness over 3 s windows every 100 ms, in LUFS. Window i starts at i / 10 seconds."""
    return _lufs(_power(audio, rate, SHORT_TERM))


def integrated(audio: np.ndarray, rate: int) -> float:
    """Gated loudness of the whole recording, in LUFS. Silence is -inf."""
    power = _power(audio, rate, BLOCK)
    power = power[_lufs(power) > ABSOLUTE_GATE]
    if not len(power):
        return -math.inf
    power = power[_lufs(power) > _lufs(power.mean()) + RELATIVE_GATE]
    return float(_lufs(power.mean()))


def loudness_range(audio: np.ndarray, rate: int) -> float:
    """EBU Tech 3342 loudness range in LU: the spread from the 10th to the 95th percentile
    of short-term loudness, leaving out silence and passages 20 LU under the rest."""
    power = _power(audio, rate, SHORT_TERM)
    power = power[_lufs(power) > ABSOLUTE_GATE]
    if not len(power):
        return 0.0
    loud = _lufs(power[_lufs(power) > _lufs(power.mean()) + RANGE_GATE])
    return float(np.percentile(loud, 95) - np.percentile(loud, 10))


def sample_peak(audio: np.ndarray) -> float:
    """The highest sample, in dBFS."""
    peak = float(np.max(np.abs(audio))) if np.size(audio) else 0.0
    return 20 * math.log10(peak) if peak > 0 else -math.inf


def true_peak(audio: np.ndarray, rate: int) -> float:
    """The highest level between samples as well as on them, in dBTP, from audio
    oversampled four times, or twice from 96 kHz."""
    audio = _channels(audio)
    factor = 4 if rate < 96_000 else 2
    peak = 0.0
    # In blocks, so a long recording is not oversampled whole
    block = rate * 30
    for start in range(0, len(audio), block):
        part = audio[max(0, start - 64):start + block + 64]
        peak = max(peak, float(np.max(np.abs(signal.resample_poly(part, factor, 1, axis=0)))), float(np.max(np.abs(part))))
    return 20 * math.log10(peak) if peak > 0 else -math.inf


@dataclass
class Loudness:
    integrated: float
    range: float
    true_peak: float
    sample_peak: float

    def gain(self, target: float = SOUND_CHECK, ceiling: float = 0.0) -> float:
        """The gain in dB that plays the recording at the target loudness. A boost stops
        where the true peak would reach the ceiling, as ReplayGain's clipping prevention
        does, so a quiet, dynamic recording stays a little under the target."""
        if not math.isfinite(self.integrated):
            return 0.0
        return min(target - self.integrated, ceiling - self.true_peak)

    def to_dict(self) -> dict:
        def r(value):
            return round(value, 2) if math.isfinite(value) else None
        return {"integrated": r(self.integrated), "range": r(self.range),
                "true_peak": r(self.true_peak), "sample_peak": r(self.sample_peak)}


def measure(audio: np.ndarray, rate: int) -> Loudness:
    return Loudness(integrated(audio, rate), loudness_range(audio, rate), true_peak(audio, rate), sample_peak(audio))
