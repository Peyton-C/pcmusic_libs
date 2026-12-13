"""Time-stretch and pitch-shift through the rubberband command-line tool, with a cache.

rubberband runs its R3 engine with --centre-focus always, and -F for formants on vocals,
as the mashup builds did. Install it with Homebrew, or set PCMUSIC_RUBBERBAND to it.
"""
from __future__ import annotations

import functools
import hashlib
import os
import shutil
import subprocess
import tempfile

import numpy as np
from scipy import signal

from . import audio as audio_io

# Peaks are brought to this before rubberband and restored after, so it never clips
# inside, where its output can overshoot the input
HEADROOM = 0.68


class StretchError(RuntimeError):
    pass


@functools.cache
def find_rubberband(explicit: str | None = None) -> str:
    for candidate in (explicit, os.environ.get("PCMUSIC_RUBBERBAND"), shutil.which("rubberband")):
        if candidate and os.path.isfile(candidate):
            return candidate
    raise StretchError("rubberband not found: install it, or set PCMUSIC_RUBBERBAND to it")


@functools.cache
def _version(binary: str) -> str:
    done = subprocess.run([binary, "--version"], capture_output=True, text=True)
    return (done.stdout or done.stderr).strip().splitlines()[-1] if (done.stdout or done.stderr) else "unknown"


def _key(samples: np.ndarray, rate: int, ratio: float, semitones: float, formant: bool, binary: str) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(samples, dtype="<f4").tobytes())
    digest.update(f"{samples.shape}|{rate}|{ratio!r}|{semitones!r}|{formant}|{_version(binary)}".encode())
    return digest.hexdigest()


def stretch(samples: np.ndarray, rate: int, *, ratio: float = 1.0, semitones: float = 0.0,
            formant: bool = False, cache: str | None = None, rubberband: str | None = None,
            ffmpeg: str | None = None) -> np.ndarray:
    """Audio stretched to `ratio` times its length and shifted by `semitones`. Pass
    formant=True for vocals. The result is exactly round(len * ratio) frames long.

    With `cache`, a folder, the result is kept there under a key of the audio, the
    settings and rubberband's version, and the same call later reads it back.
    """
    samples = np.asarray(samples, dtype=np.float32)
    mono = samples.ndim == 1
    if mono:
        samples = samples[:, None]
    if ratio <= 0:
        raise ValueError("the ratio must be positive")
    length = round(len(samples) * ratio)
    if ratio == 1.0 and semitones == 0.0:
        return samples[:, 0].copy() if mono else samples.copy()
    binary = find_rubberband(rubberband)
    path = None
    if cache:
        os.makedirs(cache, exist_ok=True)
        path = os.path.join(cache, _key(samples, rate, ratio, semitones, formant, binary) + ".npy")
        if os.path.exists(path):
            out = np.load(path)
            return out[:, 0] if mono else out

    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    scale = HEADROOM / peak if peak > 0 else 1.0
    with tempfile.TemporaryDirectory() as work:
        source, result = os.path.join(work, "in.wav"), os.path.join(work, "out.wav")
        audio_io.write(source, samples * scale, rate, ffmpeg=ffmpeg)
        args = [binary, "-q", "-3", "--centre-focus", "--time", repr(ratio), "--pitch", repr(semitones)]
        if formant:
            args.append("-F")
        done = subprocess.run([*args, source, result], capture_output=True, text=True)
        if done.returncode != 0:
            raise StretchError((done.stderr or done.stdout).strip()[-800:] or f"rubberband exit {done.returncode}")
        out = audio_io.read(result, rate=rate, channels=samples.shape[1], ffmpeg=ffmpeg) / scale
    # rubberband can run a few frames over or under, so trim or pad to the length asked for
    if len(out) >= length:
        out = out[:length]
    else:
        out = np.concatenate([out, np.zeros((length - len(out), out.shape[1]), np.float32)])
    out = out.astype(np.float32)
    if path:
        np.save(path, out)
    return out[:, 0] if mono else out


def resample(samples: np.ndarray, semitones: float) -> np.ndarray:
    """Audio shifted by `semitones` as a sampler does it, by playing it faster or slower,
    so a higher note is also shorter. It needs no rubberband, keeps an attack sharp, and
    holds up over far wider shifts than stretch, where a one-shot smears.

    The audio is taken to repeat, so fade its ends to silence first, as sampler.cut does.
    """
    samples = np.asarray(samples, dtype=np.float32)
    length = round(len(samples) / 2 ** (semitones / 12))
    if semitones == 0 or not len(samples):
        return samples.copy()
    return signal.resample(samples, max(1, length), axis=0).astype(np.float32)


def to_tempo(samples: np.ndarray, rate: int, source_bpm: float, target_bpm: float, **kwargs) -> np.ndarray:
    """Audio at source_bpm stretched to play at target_bpm."""
    return stretch(samples, rate, ratio=source_bpm / target_bpm, **kwargs)
