"""DSP primitives on (frames, channels) float arrays: filters, EQ, fades, curves, dynamics,
mid/side, saturation and reverb.

The defaults are the ones the pre-Supercut mashup builds settled on, where these were
rewritten in nearly every script. Filters are zero-phase, so a filtered copy lines up with
its source and the two can be subtracted to leave the rest of the band.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal


def _2d(audio) -> tuple[np.ndarray, bool]:
    audio = np.asarray(audio, dtype=np.float32)
    return (audio[:, None], True) if audio.ndim == 1 else (audio, False)


def _back(audio: np.ndarray, mono: bool) -> np.ndarray:
    return audio[:, 0] if mono else audio


# ---------------------------------------------------------------------- filters

def _butter(audio, rate: int, cutoff, kind: str, order: int) -> np.ndarray:
    audio, mono = _2d(audio)
    sos = signal.butter(order, cutoff, btype=kind, fs=rate, output="sos")
    return _back(signal.sosfiltfilt(sos, audio, axis=0).astype(np.float32), mono)


def highpass(audio, rate: int, cutoff: float, order: int = 4) -> np.ndarray:
    """Butterworth high pass, zero-phase."""
    return _butter(audio, rate, cutoff, "highpass", order)


def lowpass(audio, rate: int, cutoff: float, order: int = 4) -> np.ndarray:
    """Butterworth low pass, zero-phase."""
    return _butter(audio, rate, cutoff, "lowpass", order)


def bandpass(audio, rate: int, low: float, high: float, order: int = 3) -> np.ndarray:
    """Butterworth band pass, zero-phase."""
    return _butter(audio, rate, (low, high), "bandpass", order)


def _biquad(audio, sos) -> np.ndarray:
    audio, mono = _2d(audio)
    return _back(signal.sosfilt(np.asarray([sos]), audio, axis=0).astype(np.float32), mono)


def bell(audio, rate: int, freq: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    """A peaking EQ, as the RBJ cookbook gives it."""
    a = 10 ** (gain_db / 40)
    w = 2 * math.pi * freq / rate
    alpha = math.sin(w) / (2 * q)
    b = [1 + alpha * a, -2 * math.cos(w), 1 - alpha * a]
    den = [1 + alpha / a, -2 * math.cos(w), 1 - alpha / a]
    return _biquad(audio, [*(x / den[0] for x in b), *(x / den[0] for x in den)])


def shelf(audio, rate: int, freq: float, gain_db: float, high: bool = True, slope: float = 1.0) -> np.ndarray:
    """A high or low shelf, as the RBJ cookbook gives it."""
    a = 10 ** (gain_db / 40)
    w = 2 * math.pi * freq / rate
    cos, root = math.cos(w), 2 * math.sqrt(a) * math.sin(w) / 2 * math.sqrt((a + 1 / a) * (1 / slope - 1) + 2)
    sign = 1 if high else -1
    b = [a * ((a + 1) + sign * (a - 1) * cos + root), -2 * sign * a * ((a - 1) + sign * (a + 1) * cos),
         a * ((a + 1) + sign * (a - 1) * cos - root)]
    den = [(a + 1) - sign * (a - 1) * cos + root, 2 * sign * ((a - 1) - sign * (a + 1) * cos),
           (a + 1) - sign * (a - 1) * cos - root]
    return _biquad(audio, [*(x / den[0] for x in b), *(x / den[0] for x in den)])


def sweep(audio, rate: int, start_hz: float, end_hz: float, order: int = 2, block: float = 0.01) -> np.ndarray:
    """A low pass whose cutoff glides from start_hz to end_hz across the audio, moving
    evenly in pitch, a block at a time."""
    audio, mono = _2d(audio)
    size = max(1, round(block * rate))
    count = max(1, math.ceil(len(audio) / size))
    cutoffs = np.geomspace(start_hz, end_hz, count)
    out = np.empty_like(audio)
    state = None
    for i, cutoff in enumerate(cutoffs):
        sos = signal.butter(order, min(cutoff, rate * 0.49), btype="lowpass", fs=rate, output="sos")
        if state is None:
            state = signal.sosfilt_zi(sos)[:, :, None] * audio[0]
        out[i * size:(i + 1) * size], state = signal.sosfilt(sos, audio[i * size:(i + 1) * size], axis=0, zi=state)
    return _back(out, mono)


# ------------------------------------------------------------------- gain and fades

def db_gain(audio, db: float) -> np.ndarray:
    return np.asarray(audio, dtype=np.float32) * np.float32(10 ** (db / 20))


def fade(audio, rate: int, in_ms: float = 15.0, out_ms: float = 25.0) -> np.ndarray:
    """Raised-cosine fades in and out. The builds used 4 to 25 ms on cuts and 15 to 30 ms
    on vocal pickups."""
    out, mono = _2d(audio)
    out = out.copy()
    n_in = min(len(out), int(in_ms * 0.001 * rate))
    n_out = min(len(out), int(out_ms * 0.001 * rate))
    if n_in > 0:
        out[:n_in] *= (0.5 * (1 - np.cos(np.linspace(0, np.pi, n_in))))[:, None]
    if n_out > 0:
        out[-n_out:] *= (0.5 * (1 - np.cos(np.linspace(np.pi, 0, n_out))))[:, None]
    return _back(out, mono)


def curve(length: int, keyframes, *, times=None) -> np.ndarray:
    """A gain curve `length` samples long from (sample, gain) keyframes, joined by cosine
    ramps and held flat before the first and after the last. Pass `times` to place the
    keyframes by another measure, such as seconds times the rate."""
    keyframes = sorted(keyframes)
    out = np.ones(length, dtype=np.float32)
    if not keyframes:
        return out
    positions = [int(round(p)) for p, _ in keyframes]
    gains = [float(g) for _, g in keyframes]
    out[:max(0, min(length, positions[0]))] = gains[0]
    for (p0, g0), (p1, g1) in zip(zip(positions, gains), zip(positions[1:], gains[1:])):
        lo, hi = max(0, p0), min(length, p1)
        if hi > lo:
            t = (np.arange(lo, hi) - p0) / max(1, p1 - p0)
            out[lo:hi] = g0 + (g1 - g0) * 0.5 * (1 - np.cos(np.pi * t))
    out[max(0, positions[-1]):] = gains[-1]
    return out


# ----------------------------------------------------------------------- dynamics

# Envelopes and gain run at 1 ms frames, then are joined back up to the sample
FRAME = 0.001


def _frame_power(audio, rate: int) -> tuple[np.ndarray, int]:
    """Mean square per 1 ms frame, the channels averaged."""
    audio, _ = _2d(audio)
    size = max(1, round(FRAME * rate))
    count = math.ceil(len(audio) / size)
    padded = np.zeros((count * size, audio.shape[1]), dtype=np.float64)
    padded[:len(audio)] = audio
    return (padded ** 2).reshape(count, size, -1).mean(axis=(1, 2)), size


def _frame_level(audio, rate: int) -> tuple[np.ndarray, int]:
    """Peak level per 1 ms frame, the loudest channel, linear."""
    audio, _ = _2d(audio)
    size = max(1, round(FRAME * rate))
    count = math.ceil(len(audio) / size)
    padded = np.zeros((count * size, audio.shape[1]), dtype=np.float32)
    padded[:len(audio)] = np.abs(audio)
    return padded.reshape(count, size, -1).max(axis=(1, 2)), size


def _smooth(values: np.ndarray, attack_ms: float, release_ms: float) -> np.ndarray:
    """One-pole smoothing at 1 ms frames, faster rising than falling."""
    up = math.exp(-1 / max(attack_ms, 1e-3))
    down = math.exp(-1 / max(release_ms, 1e-3))
    out = np.empty_like(values)
    level = float(values[0]) if len(values) else 0.0
    for i, value in enumerate(values.tolist()):
        coeff = up if value > level else down
        level = coeff * level + (1 - coeff) * value
        out[i] = level
    return out


def _to_samples(frames: np.ndarray, size: int, length: int) -> np.ndarray:
    centres = (np.arange(len(frames)) + 0.5) * size
    return np.interp(np.arange(length), centres, frames).astype(np.float32)


def envelope(audio, rate: int, attack_ms: float = 25.0, release_ms: float = 185.0) -> np.ndarray:
    """A follower of the level, linear, one value per sample. 25 and 185 ms are what the
    builds keyed the Other stem's pocket to the vocal with."""
    level, size = _frame_level(audio, rate)
    return _to_samples(_smooth(level, attack_ms, release_ms), size, len(np.asarray(audio)))


def compress(audio, rate: int, threshold_db: float = -18.0, ratio: float = 3.0, attack_ms: float = 10.0,
             release_ms: float = 120.0, knee_db: float = 6.0, makeup_db: float = 0.0, key=None,
             detection: str = "peak") -> np.ndarray:
    """A feed-forward compressor with a soft knee. Pass `key` to compress one signal by
    another's level, as a de-esser or a duck does.

    `peak` reads each 1 ms frame's peak and smooths the gain reduction. `rms` smooths the
    signal's power at the attack and release and takes the gain from that, as FFmpeg's
    acompressor does. On a vocal, peak sits several dB over RMS, so at the same settings
    `peak` takes about 3 dB more: 7.7 dB against acompressor's 4.6 on the vocal bus of
    FNAF x Perfect Celebrity (mashup_work/build_v3.py) at -16 dB and 2.6:1, where `rms`
    takes 3.8. The rest is acompressor's own timing: it divides attack and release by 4,
    so its 12 ms attack acts as 3 ms.
    """
    source = audio if key is None else key
    if detection == "rms":
        power, size = _frame_power(source, rate)
        level = np.sqrt(_smooth(power, attack_ms, release_ms))
    elif detection == "peak":
        level, size = _frame_level(source, rate)
    else:
        raise ValueError("detection is peak or rms")
    db = 20 * np.log10(np.maximum(level, 1e-9))
    over = db - threshold_db
    half = knee_db / 2
    reduction = np.where(over <= -half, 0.0,
                         np.where(over >= half, over * (1 - 1 / ratio),
                                  (1 - 1 / ratio) * (over + half) ** 2 / (2 * max(knee_db, 1e-9))))
    # Gain reduction rises at the attack and falls at the release, unless the level it
    # came from was smoothed already
    smoothed = reduction if detection == "rms" else _smooth(reduction, attack_ms, release_ms)
    gain = 10 ** ((makeup_db - _to_samples(smoothed, size, len(np.asarray(audio)))) / 20)
    out, mono = _2d(audio)
    return _back(out * gain[:, None].astype(np.float32), mono)


def soft_clip(audio, threshold: float = 0.90, ceiling: float = 0.95) -> np.ndarray:
    """Leave everything under the threshold alone, and bend what is over it smoothly toward
    the ceiling, which it never passes."""
    audio = np.asarray(audio, dtype=np.float32)
    level = np.abs(audio)
    over = level > threshold
    out = audio.copy()
    out[over] = np.sign(audio[over]) * (threshold + (ceiling - threshold) * np.tanh(
        (level[over] - threshold) / (ceiling - threshold)))
    return out


def saturate(audio, drive_db: float = 0.0) -> np.ndarray:
    """tanh saturation, gain-matched for quiet signals."""
    drive = 10 ** (drive_db / 20)
    return (np.tanh(np.asarray(audio, dtype=np.float32) * drive) / drive).astype(np.float32)


# ------------------------------------------------------------------------ stereo

def mid_side(audio) -> tuple[np.ndarray, np.ndarray]:
    audio = np.asarray(audio, dtype=np.float32)
    return 0.5 * (audio[:, 0] + audio[:, 1]), 0.5 * (audio[:, 0] - audio[:, 1])


def left_right(mid: np.ndarray, side: np.ndarray) -> np.ndarray:
    return np.stack([mid + side, mid - side], axis=1).astype(np.float32)


def width(audio, mid: float = 1.0, side: float = 1.0) -> np.ndarray:
    """Scale the mid and side apart. Backing vocals went to mid 0.6, side 1.2."""
    m, s = mid_side(audio)
    return left_right(m * mid, s * side)


# ------------------------------------------------------------------------ reverb

# (length, decay constant, low, high): seconds, seconds and Hz
ROOM = (0.65, 0.14, 300.0, 5_200.0)
HALL = (2.1, 0.50, 280.0, 4_200.0)


def impulse(rate: int, length: float, decay: float, low: float, high: float, seed: int = 0) -> np.ndarray:
    """A stereo reverb impulse: seeded noise under an exponential decay, band passed, with
    unit energy per channel so the send level alone sets the wet level."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(length * rate)) / rate
    noise = rng.standard_normal((len(t), 2)) * np.exp(-t / decay)[:, None]
    shaped = bandpass(noise, rate, low, high, order=2)
    return (shaped / np.sqrt((shaped ** 2).sum(axis=0))).astype(np.float32)


def reverb(audio, rate: int, preset=ROOM, seed: int = 0) -> np.ndarray:
    """The wet signal alone, as long as the input. Mix it in at the send level."""
    audio, mono = _2d(audio)
    ir = impulse(rate, *preset, seed=seed)
    if mono:
        ir = ir[:, :1]
    wet = signal.fftconvolve(audio, ir, axes=0)[:len(audio)]
    return _back(wet.astype(np.float32), mono)
