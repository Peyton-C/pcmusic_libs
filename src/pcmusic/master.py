"""The master chain, and stems phase-locked to the master they were mixed into.

The chain is FFmpeg's, as the mashup builds ran it: a glue compressor, then a true-peak
limiter run at four times 44.1 kHz. The stem export follows export_fnaf_fd.py and the
Vroom Vroom build: the stems move by the latency the chain added, then take on its gain
moment to moment, so they sum to the master and not to the pre-master mix.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import signal

from . import dsp, ffmpeg as ff, loudness


@dataclass
class Settings:
    # Glue compressor
    threshold: float = -12.0
    ratio: float = 1.7
    attack: float = 20.0
    release: float = 145.0
    knee: float = 6.0
    # True-peak limiter, linear levels: 0.89 is -1.0 dBFS, so a 320 kbps MP3 never clips
    level_in: float = 1.18
    level_out: float = 0.89
    limit: float = 0.89
    limiter_attack: float = 5.0
    limiter_release: float = 58.0
    oversample: int = 176_400


def filters(settings: Settings, rate: int) -> str:
    s = settings
    return (f"acompressor=threshold={s.threshold}dB:ratio={s.ratio}:attack={s.attack}:release={s.release}"
            f":knee={s.knee},aresample={s.oversample},"
            f"alimiter=level_in={s.level_in}:level_out={s.level_out}:limit={s.limit}"
            f":attack={s.limiter_attack}:release={s.limiter_release}:asc=1,aresample={rate}")


def _run(audio: np.ndarray, rate: int, chain: str, ffmpeg: str | None) -> np.ndarray:
    audio = np.asarray(audio, dtype="<f4")
    channels = audio.shape[1] if audio.ndim == 2 else 1
    out = ff.run(["-f", "f32le", "-ar", str(rate), "-ac", str(channels), "-i", "-", "-af", chain,
                  "-f", "f32le", "-ar", str(rate), "-ac", str(channels), "-"],
                 ffmpeg=ffmpeg, input=np.ascontiguousarray(audio).tobytes())
    mastered = np.frombuffer(out, dtype="<f4").reshape(-1, channels).copy()
    return mastered[:, 0] if audio.ndim == 1 else mastered


def master(audio: np.ndarray, rate: int, settings: Settings | None = None, *, target: float | None = None,
           ceiling: float = -1.0, ffmpeg: str | None = None) -> tuple[np.ndarray, loudness.Loudness]:
    """The mastered audio and its loudness. With a target in LUFS, the input is turned up
    or down until the master lands within 0.1 LU of it. The builds aimed between -10.2
    for pop and -8.7 for heavier material.

    The limiter holds peaks at its oversampled rate, and coming back down to the
    recording's rate lets a few through by a tenth or two of a dB, so the master is then
    turned down to keep its true peak at the ceiling, -1.0 dBTP by default.
    """
    settings = settings or Settings()
    chain = filters(settings, rate)

    def attempt(gain_db):
        mastered = _run(dsp.db_gain(audio, gain_db), rate, chain, ffmpeg)
        peak = loudness.true_peak(mastered, rate)
        if ceiling is not None and peak > ceiling:
            mastered = dsp.db_gain(mastered, ceiling - peak)
        return mastered, loudness.measure(mastered, rate)

    gain_db = 0.0
    mastered, measured = attempt(gain_db)
    # Past the limiter's threshold a dB in gives about half a LU out, so each step is
    # sized by how far the last one moved it
    slope, last = 0.6, (gain_db, measured.integrated)
    for _ in range(6):
        if target is None or not math.isfinite(measured.integrated) or abs(target - measured.integrated) <= 0.1:
            break
        gain_db += (target - measured.integrated) / slope
        mastered, measured = attempt(gain_db)
        if gain_db != last[0]:
            slope = float(np.clip((measured.integrated - last[1]) / (gain_db - last[0]), 0.1, 1.5))
        last = (gain_db, measured.integrated)
    return mastered, measured


# Stem export
LAG_REACH = 1_000
WINDOW = 5.0
RMS_WINDOW = 0.015
SMOOTH = 0.025
# The nominal gain is read where the pre-master sits between these, clear of both the
# quiet tails and the peaks the limiter holds down
NOMINAL_RANGE = (-45.0, -18.0)
# Under the first, the gain is the nominal one, and it blends to the moment's own by the second
BLEND = (-55.0, -40.0)
GAIN_FLOOR = 0.10
GAIN_CEILING = 2.2


def _lag(reference: np.ndarray, moved: np.ndarray, start: int, end: int) -> int:
    """How many samples `moved` must shift later to line up with `reference`, within
    LAG_REACH."""
    a, b = np.mean(reference[start:end], axis=1), np.mean(moved[start:end], axis=1)
    scores = signal.correlate(a, b, mode="full")
    lags = signal.correlation_lags(len(a), len(b), mode="full")
    near = np.abs(lags) <= LAG_REACH
    return int(lags[near][np.argmax(scores[near])])


def _shift(audio: np.ndarray, lag: int) -> np.ndarray:
    out = np.zeros_like(audio)
    if lag > 0:
        out[lag:] = audio[:-lag]
    elif lag < 0:
        out[:lag] = audio[-lag:]
    else:
        out[:] = audio
    return out


def _fit(audio: np.ndarray, length: int) -> np.ndarray:
    out = np.zeros((length, 2), np.float32)
    out[:min(length, len(audio))] = audio[:length]
    return out


def lock_stems(stems: dict, mastered: np.ndarray, rate: int, *, window: tuple[float, float] | None = None
               ) -> tuple[dict, dict]:
    """Stems that sum to the master: moved by the chain's latency and carrying its gain.

    The latency is read from a drum-heavy stretch, `window` in seconds or else the five
    seconds where the Drums stem, or the whole mix, is loudest. Return the stems and a
    report: the lag in samples and ms, the nominal gain in dB, and the stem sum's
    loudness against the master's, which should be within 0.1 LU with no lag left.
    """
    length = len(mastered)
    stems = {name: _fit(audio, length) for name, audio in stems.items()}
    pre = np.sum(list(stems.values()), axis=0)
    if window is None:
        guide = stems.get("Drums", pre).mean(axis=1)
        size = int(WINDOW * rate)
        energy = np.concatenate([[0.0], np.cumsum(guide.astype(np.float64) ** 2)])
        starts = np.arange(0, max(1, length - size), rate // 2)
        best = int(starts[np.argmax(energy[np.minimum(starts + size, length)] - energy[starts])])
        start, end = best, min(length, best + size)
    else:
        start, end = int(window[0] * rate), int(window[1] * rate)
    lag = _lag(mastered, pre, start, end)
    stems = {name: _shift(audio, lag) for name, audio in stems.items()}
    pre = _shift(pre, lag)

    size = max(1, int(RMS_WINDOW * rate))
    kernel = np.ones(size) / size
    pre_rms = np.sqrt(np.convolve(np.mean(pre.astype(np.float64) ** 2, axis=1), kernel, "same") + 1e-16)
    master_rms = np.sqrt(np.convolve(np.mean(mastered.astype(np.float64) ** 2, axis=1), kernel, "same") + 1e-16)
    pre_db = 20 * np.log10(pre_rms + 1e-12)
    usable = (pre_db > NOMINAL_RANGE[0]) & (pre_db < NOMINAL_RANGE[1])
    ratio = master_rms / (pre_rms + 1e-12)
    nominal = float(np.median(ratio[usable] if usable.any() else ratio))
    raw = np.clip(ratio, GAIN_FLOOR, max(GAIN_CEILING, nominal * 1.35))
    blend = np.clip((pre_db - BLEND[0]) / (BLEND[1] - BLEND[0]), 0, 1)
    gain = blend * raw + (1 - blend) * nominal
    size = max(1, int(SMOOTH * rate))
    gain = np.convolve(gain, np.ones(size) / size, "same").astype(np.float32)
    # The edges average in zeros past the ends, so hold the gain a window in
    gain[:size], gain[-size:] = gain[size], gain[-size - 1]

    out = {}
    for name, audio in stems.items():
        audio = audio * gain[:, None]
        # Only a stem that peaks near full scale is touched, and only its transients
        out[name] = dsp.soft_clip(audio) if np.max(np.abs(audio)) > 0.94 else audio.astype(np.float32)
    total = np.sum(list(out.values()), axis=0)
    sum_lufs, master_lufs = loudness.integrated(total, rate), loudness.integrated(mastered, rate)
    report = {"lag_samples": lag, "lag_ms": round(lag / rate * 1000, 3),
              "nominal_db": round(20 * math.log10(nominal), 2) if nominal > 0 else None,
              "stem_sum_lufs": round(sum_lufs, 2), "master_lufs": round(master_lufs, 2),
              "difference": round(sum_lufs - master_lufs, 2),
              "remaining_lag": _lag(mastered, total, start, end)}
    return out, report
