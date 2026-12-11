"""Key and pitch from audio: chroma, tuning, the key, and how much of a part sits in a key.

numpy only. Chroma is folded from a long STFT, which resolves a semitone down to the bass,
rather than a constant-Q transform, so there is no librosa to install.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .key import Key

# Analysis rate. Harmony sits well under 5 kHz, and the bass needs the long window more
# than the top needs the rate.
RATE = 22_050
# 0.74 s at 22,050 Hz: 1.35 Hz bins, so a semitone at 55 Hz spans two and a half of them
N_FFT = 16_384
HOP = 4_096
# A1 to B6, the bass's fundamentals up to a melody's
FMIN, FMAX = 55.0, 2_000.0


def _frames(samples: np.ndarray, n_fft: int, hop: int):
    """Hann-windowed magnitude spectra of mono audio, a block of frames at a time."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if len(samples) < n_fft:
        samples = np.pad(samples, (0, n_fft - len(samples)))
    window = np.hanning(n_fft).astype(np.float32)
    starts = np.arange(0, len(samples) - n_fft + 1, hop)
    for block in range(0, len(starts), 256):
        index = starts[block:block + 256, None] + np.arange(n_fft)
        yield np.abs(np.fft.rfft(samples[index] * window, axis=1))


def tuning(samples: np.ndarray, rate: int = RATE) -> float:
    """How far the music sits from A440, in semitones from -0.5 to 0.5."""
    freqs = np.fft.rfftfreq(N_FFT, 1 / rate)
    band = (freqs >= FMIN) & (freqs <= FMAX)
    total = 0j
    for mags in _frames(samples, N_FFT, HOP):
        mags = mags[:, band]
        # Only spectral peaks, each weighted by its strength
        peaks = (mags[:, 1:-1] > mags[:, :-2]) & (mags[:, 1:-1] >= mags[:, 2:])
        midi = 69 + 12 * np.log2(freqs[band][1:-1] / 440)
        weight = np.where(peaks, mags[:, 1:-1], 0).sum(axis=0)
        total += np.sum(weight * np.exp(2j * np.pi * midi))
    if total == 0:
        return 0.0
    return float(np.angle(total) / (2 * np.pi))


def chroma(samples: np.ndarray, rate: int = RATE, tune: float | None = None) -> np.ndarray:
    """Pitch-class energy per frame, shape (frames, 12), C first. Each bin counts toward the
    nearest semitone after tuning, fading out toward the edge between two."""
    if tune is None:
        tune = tuning(samples, rate)
    freqs = np.fft.rfftfreq(N_FFT, 1 / rate)
    band = (freqs >= FMIN) & (freqs <= FMAX)
    midi = 69 + 12 * np.log2(freqs[band] / 440) - tune
    nearest = np.round(midi)
    weight = np.clip(1 - 2 * np.abs(midi - nearest), 0, 1)
    fold = np.zeros((band.sum(), 12), dtype=np.float32)
    fold[np.arange(band.sum()), nearest.astype(int) % 12] = weight
    out = [mags[:, band] ** 2 @ fold for mags in _frames(samples, N_FFT, HOP)]
    return np.concatenate(out) if out else np.zeros((0, 12), dtype=np.float32)


# Key profiles: the scale's notes, with the tonic triad counted twice. On 162 Festival songs
# with Epic's own keys, these matched more keys than Krumhansl's or Temperley's profiles,
# and nearly as many as profiles learned from the songs themselves.
_MAJOR = np.array([2, 0, 1, 0, 2, 1, 0, 2, 0, 1, 0, 1], dtype=float)
_MINOR = np.array([2, 0, 1, 2, 0, 1, 0, 2, 1, 0, 1, 0], dtype=float)


def profile(frames: np.ndarray) -> np.ndarray:
    """A song's pitch-class profile from chroma frames, log-compressed so a loud chorus does
    not outweigh the quieter rest of the song."""
    frames = np.asarray(frames, dtype=float)
    if not len(frames) or frames.max() <= 0:
        return np.zeros(12)
    return np.log1p(frames / frames.max() * 1e4).sum(axis=0)


@dataclass
class KeyEstimate:
    key: Key
    # The key's correlation with the profile, from -1 to 1
    score: float
    # Every key by score, best first: the relative key is the usual runner-up
    ranking: list[tuple[Key, float]]
    # The pitch-class profile the key was found in, C first
    profile: np.ndarray

    @property
    def margin(self) -> float:
        """How far the key leads the runner-up. Under about 0.05, treat the two as a toss-up."""
        return self.score - self.ranking[1][1]


def estimate_key(profile_or_frames: np.ndarray) -> KeyEstimate:
    """The key whose scale best fits a profile or chroma frames. Under 0.8 of a song's
    keys come out right this way, and most misses are its relative key, so check the margin."""
    vector = np.asarray(profile_or_frames, dtype=float)
    if vector.ndim == 2:
        vector = profile(vector)
    if not vector.any():
        raise ValueError("no pitched sound to find a key in")
    scores = []
    for minor, shape in ((False, _MAJOR), (True, _MINOR)):
        for pitch in range(12):
            scores.append((Key(pitch, minor), float(np.corrcoef(vector, np.roll(shape, pitch))[0, 1])))
    scores.sort(key=lambda item: -item[1])
    return KeyEstimate(scores[0][0], scores[0][1], scores, vector)


def detect_key(samples: np.ndarray, rate: int = RATE) -> KeyEstimate:
    """The key of audio. Pass the stems without drums summed where there are stems: on the
    Festival songs, that found 69% of keys exactly, and the full mix 64%."""
    return estimate_key(chroma(samples, rate))


# Pitch of a single voice, by YIN
YIN_FRAME = 1_024
YIN_HOP = 256
YIN_THRESHOLD = 0.15
VOICE_MIN, VOICE_MAX = 80.0, 1_000.0


def pitch(samples: np.ndarray, rate: int = RATE, fmin: float = VOICE_MIN, fmax: float = VOICE_MAX,
          within: float = 30.0) -> np.ndarray:
    """The fundamental of a single voice every YIN_HOP samples, in Hz, or NaN where it is
    silent, unpitched or more than `within` dB under its loud passages."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    lo, hi = int(rate / fmax), int(rate / fmin) + 1
    span = YIN_FRAME + hi
    starts = np.arange(0, len(samples) - span, YIN_HOP)
    out = np.full(len(starts), np.nan)
    if not len(starts):
        return out
    energy = np.concatenate([[0.0], np.cumsum(samples ** 2)])
    level = 10 * np.log10((energy[starts + YIN_FRAME] - energy[starts]) / YIN_FRAME + 1e-20)
    loud = level > max(np.percentile(level, 95) - within, -60)
    n = 1 << (2 * span - 1).bit_length()
    taus = np.arange(hi + 1)
    for block in range(0, len(starts), 512):
        index = starts[block:block + 512]
        segment = samples[index[:, None] + np.arange(span)]
        head = segment[:, :YIN_FRAME]
        cross = np.fft.irfft(np.fft.rfft(segment, n) * np.conj(np.fft.rfft(head, n)), n)[:, :hi + 1]
        square = np.concatenate([np.zeros((len(index), 1)), np.cumsum(segment ** 2, axis=1)], axis=1)
        shifted = square[:, taus + YIN_FRAME] - square[:, taus]
        diff = square[:, YIN_FRAME:YIN_FRAME + 1] + shifted - 2 * cross
        diff[:, 0] = 0
        running = np.cumsum(diff[:, 1:], axis=1)
        normal = np.ones_like(diff)
        normal[:, 1:] = diff[:, 1:] * taus[1:] / np.maximum(running, 1e-20)
        for row, curve in enumerate(normal):
            if not loud[block + row]:
                continue
            below = np.flatnonzero(curve[lo:hi] < YIN_THRESHOLD)
            if not len(below):
                continue
            tau = lo + below[0]
            while tau + 1 < hi and curve[tau + 1] < curve[tau]:
                tau += 1
            # Parabolic interpolation between neighbouring lags
            a, b, c = curve[tau - 1], curve[tau], curve[tau + 1] if tau + 1 <= hi else curve[tau]
            shift = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0.0
            out[block + row] = rate / (tau + shift)
    return out


def pitch_classes(frequencies: np.ndarray, tune: float = 0.0) -> np.ndarray:
    """The share of pitched frames on each pitch class, C first."""
    f = np.asarray(frequencies, dtype=float)
    f = f[np.isfinite(f) & (f > 0)]
    if not len(f):
        return np.zeros(12)
    classes = np.round(69 + 12 * np.log2(f / 440) - tune).astype(int) % 12
    return np.bincount(classes, minlength=12) / len(classes)


def scale(key: Key) -> set[int]:
    """The pitch classes of a key's scale, natural minor for a minor key."""
    steps = (0, 2, 3, 5, 7, 8, 10) if key.minor else (0, 2, 4, 5, 7, 9, 11)
    return {(key.pitch + step) % 12 for step in steps}


def in_scale(classes: np.ndarray, key: Key, shifts=range(-3, 4)) -> dict[int, float]:
    """For each shift in semitones, the share of a part's notes that land in the key's scale
    once shifted. A part already in the key scores highest at 0."""
    notes = scale(key)
    return {shift: round(float(sum(classes[pc] for pc in range(12) if (pc + shift) % 12 in notes)), 3)
            for shift in shifts}
