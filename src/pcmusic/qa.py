"""Checks on a render: loudness, how tightly it keeps to its grid, weak joins, dead air and
empty beds, and listening chunks for a reviewer.

The checks measure and flag. What to do about a flag is the caller's to decide.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import ffmpeg as ff, loudness
from .grid import Grid

# Onsets are measured on frames of about 1 ms. A frame is a whole number of samples, 44 at
# 44.1 kHz, so times are counted in frames of that length, not in exact milliseconds, or
# they drift 4.6 ms a bar at 120 BPM.
FRAME = 0.001
# Frame power is averaged over 10 ms, centred. Unsmoothed, 1 ms RMS follows the cycles of a
# kick's low end, and the start found lands on a crest: on 1999's drum stem that spread the
# offsets over 39 ms between the 10th and 90th percentile, against 9 ms smoothed.
SMOOTH = 0.010
# Where a hit starts, as a share of the way from the quiet before it to its peak
RISE = 0.3


def loudness_report(mastered: np.ndarray, rate: int, stems: dict | None = None) -> dict:
    """The master's loudness, and the stem sum's when there are stems. Each is flagged
    `peak_over` where its true peak is over -1.0 dBTP, which a 320 kbps MP3 can clip."""
    report = {"master": loudness.measure(mastered, rate).to_dict()}
    if stems:
        report["stem_sum"] = loudness.measure(np.sum(list(stems.values()), axis=0), rate).to_dict()
    for entry in report.values():
        entry["peak_over"] = entry["true_peak"] is not None and entry["true_peak"] > -1.0
    return report


def _envelope(audio: np.ndarray, rate: int) -> tuple[np.ndarray, float]:
    """RMS per frame of about 1 ms, and the frame's length in seconds."""
    mono = np.asarray(audio, dtype=np.float64)
    mono = mono.mean(axis=1) if mono.ndim == 2 else mono
    size = max(1, round(FRAME * rate))
    count = len(mono) // size
    return np.sqrt((mono[:count * size].reshape(count, size) ** 2).mean(axis=1)), size / rate


def _onset_envelope(audio: np.ndarray, rate: int) -> tuple[np.ndarray, float]:
    env, step = _envelope(audio, rate)
    width = max(1, round(SMOOTH / step))
    return np.sqrt(np.convolve(env ** 2, np.ones(width) / width, mode="same")), step


def onset_near(env: np.ndarray, step: float, at: float, search: float = 0.06) -> float | None:
    """The start of the loudest hit within `search` seconds of a time, in an envelope with
    frames `step` seconds long,
    or None when nothing there stands 6 dB over the quiet before it.

    The start, not the peak: walking back from the peak to where the level falls under 30%
    of the way up from the quiet before it. The Runaway build placed its grid on kick
    peaks, about 40 ms late, which clipped the attack of the first downbeat after each
    switch of drums.

    In the smoothed envelope a sudden start rises across the smoothing window, centred on
    it, and reaches 30% a fifth of the window early, so that much is added back.
    """
    centre, reach = int(round(at / step)), int(round(search / step))
    lo, hi = max(0, centre - reach), min(len(env), centre + reach + 1)
    if hi - lo < 4:
        return None
    top = lo + int(np.argmax(env[lo:hi]))
    quiet = float(env[max(0, top - round(0.04 / step)):top + 1].min())
    peak = float(env[top])
    if peak <= 0 or peak < 2 * quiet:
        return None
    threshold = quiet + RISE * (peak - quiet)
    start = top
    while start > 0 and env[start - 1] >= threshold:
        start -= 1
    return start * step + (0.5 - RISE) * SMOOTH


def grid_lock(audio: np.ndarray, rate: int, grid: Grid, duration: float, *, search: float = 0.06) -> dict:
    """How far each bar's downbeat hit sits from its bar line, in ms, with the median and
    spread, and the local tempo over every eight bars. A bar with no clear hit is None."""
    env, step = _onset_envelope(audio, rate)
    bars, offsets, local = [], [], []
    first, last = max(1, grid.bar_at(0.0)), grid.bar_at(max(0.0, duration - 0.1))
    for bar in range(first, last + 1):
        line = grid.bar_time(bar)
        if line < 0 or line > duration:
            continue
        hit = onset_near(env, step, line, search)
        bars.append(bar)
        offsets.append(None if hit is None else round((hit - line) * 1000, 1))
    found = [(b, o) for b, o in zip(bars, offsets) if o is not None]
    for i in range(0, len(found), 8):
        span = found[i:i + 8]
        if len(span) >= 4:
            beats = np.array([(b - 1) * grid.beats_per_bar for b, _ in span], dtype=float)
            times = np.array([grid.bar_time(b) + o / 1000 for b, o in span])
            local.append({"bars": [span[0][0], span[-1][0]], "bpm": round(60 / float(np.polyfit(beats, times, 1)[0]), 2)})
    values = np.array([o for _, o in found]) if found else np.zeros(0)
    return {"bars": [{"bar": b, "offset_ms": o} for b, o in zip(bars, offsets)],
            "median_ms": round(float(np.median(values)), 1) if len(values) else None,
            "spread_ms": round(float(np.percentile(values, 90) - np.percentile(values, 10)), 1) if len(values) else None,
            "local_bpm": local}


def grid_jumps(lock: dict, *, around: int = 4, threshold: float = 20.0) -> list[dict]:
    """Bars of a `grid_lock` report whose hit departs from the bars around it by more than
    `threshold` ms. Each section keeps its own steady offset, set by where its kick's attack
    starts, so a jump away from the neighbours is the sign of a late splice or a dropped hit
    and an offset on its own is not. Each is {bar, offset_ms, around_ms}, the last being the
    median of up to `around` found bars either side."""
    found = [(b["bar"], b["offset_ms"]) for b in lock["bars"] if b["offset_ms"] is not None]
    out = []
    for i, (bar, offset) in enumerate(found):
        near = [o for _, o in found[max(0, i - around):i] + found[i + 1:i + 1 + around]]
        if len(near) < 2:
            continue
        median = float(np.median(near))
        if abs(offset - median) > threshold:
            out.append({"bar": bar, "offset_ms": offset, "around_ms": round(median, 1)})
    return out


def _attack(audio: np.ndarray, rate: int, at: float, length: float = 0.05) -> float:
    start = max(0, int(at * rate))
    part = np.asarray(audio[start:start + int(length * rate)], dtype=np.float64)
    rms = math.sqrt(float(np.mean(part ** 2))) if part.size else 0.0
    return 20 * math.log10(rms) if rms > 0 else -math.inf


def weak_joins(audio: np.ndarray, rate: int, grid: Grid, joins, *, threshold: float = -4.0) -> list[dict]:
    """Each join's downbeat attack, the first 50 ms of the bar in dB, against the median of
    the three downbeats either side, so one missing among them does not drag it down. A join more than 4 dB under them is weak: the hit
    that should land the new section is missing or late."""
    out = []
    for bar in joins:
        here = _attack(audio, rate, grid.bar_time(bar))
        around = [_attack(audio, rate, grid.bar_time(b)) for b in (*range(bar - 3, bar), *range(bar + 1, bar + 4))
                  if grid.bar_time(b) >= 0]
        around = [a for a in around if math.isfinite(a)]
        if not around:
            continue
        mean = float(np.median(around))
        difference = here - mean if math.isfinite(here) else -math.inf
        out.append({"bar": bar, "attack_db": round(here, 1) if math.isfinite(here) else None,
                    "around_db": round(mean, 1), "difference": round(difference, 1) if math.isfinite(difference) else None,
                    "weak": difference < threshold})
    return out


def dead_air(audio: np.ndarray, rate: int, *, floor: float = -50.0, shortest: float = 0.5) -> list[list[float]]:
    """[start, end] stretches at least `shortest` seconds long where the audio is under
    `floor` dBFS, measured over 10 ms."""
    env, step = _envelope(audio, rate)
    count = len(env) // 10
    level = np.sqrt((env[:count * 10].reshape(count, 10) ** 2).mean(axis=1))
    quiet = 20 * np.log10(np.maximum(level, 1e-12)) < floor
    edges = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0]))
    block = 10 * step
    end = len(audio) / rate
    # The last block runs to the end of the audio, past the whole blocks
    return [[round(float(s) * block, 2), round(end if e == count else float(e) * block, 2)]
            for s, e in edges.reshape(-1, 2) if (e - s) * block >= shortest]


def empty_beds(table: dict, *, vocals: str = "Vocals", drums: str = "Drums", sung: float = -35.0,
               silent: float = -50.0) -> list[int]:
    """Bars of an energy map with a vocal and no drums under it."""
    levels = table["levels"]
    return [int(bar) for bar, v, d in zip(table["bars"], levels[vocals], levels[drums]) if v >= sung and d < silent]


def listening_chunks(path, out_dir, *, seconds: float = 55.0, bitrate: str = "192k",
                     ffmpeg: str | None = None) -> list[str]:
    """The recording cut into AAC files of about `seconds` each, for a reviewer to hear in
    turn. The chunks share the length evenly, so none is a few seconds long."""
    from . import audio as audio_io
    duration = audio_io.streams(path, ffmpeg=ffmpeg)[0]["duration"]
    count = max(1, round(duration / seconds))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    paths = []
    for i in range(count):
        start, length = i * duration / count, duration / count
        paths.append(clip(path, os.path.join(out_dir, f"{stem} {i + 1:02d}.m4a"), start, start + length,
                          bitrate=bitrate, ffmpeg=ffmpeg))
    return paths


def clip(path, out, start: float, end: float, *, bitrate: str = "192k", ffmpeg: str | None = None) -> str:
    """A stretch of a recording as AAC, as around a fix for a reviewer to hear."""
    ff.run(["-y", "-ss", f"{max(0.0, start):.3f}", "-t", f"{end - max(0.0, start):.3f}", "-i", str(path),
            "-c:a", "aac", "-b:a", bitrate, str(out)], ffmpeg=ffmpeg)
    return str(out)
