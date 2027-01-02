"""Hearing beats and downbeats with Beat This or PhaseIt, and fitting a grid to them.

Both trackers bring torch, so each is an extra. Everything after the tracker is
gridfit.py, which needs only numpy.
"""
from __future__ import annotations

import contextlib
import functools
import json
import os
import sys
from pathlib import Path

import numpy as np

from . import audio, stemfile
from .gridfit import Fit, better, fit

# Both trackers expect mono at this rate.
RATE = 22_050
DEFAULT_MODEL = "beat-this"
_PHASEIT_URL = "https://huggingface.co/alluja/PhaseIt/resolve/6ed1647904e22bc7502d96c67de0b237a782bf68"


@functools.cache
def _tracker(device: str, model: str = DEFAULT_MODEL):
    # Imported on first use: torch takes seconds to load, and nothing else needs it
    if model == "phaseit":
        return _phaseit(device)
    if model != "beat-this":
        raise ValueError(f"unknown beat model {model!r}, expected 'beat-this' or 'phaseit'")
    try:
        from beat_this.inference import Audio2Beats
    except ImportError as error:
        raise RuntimeError("tracking beats needs Beat This: add pcmusic with the grid extra, "
                           "pcmusic[grid]") from error
    return Audio2Beats(checkpoint_path="final0", device=device)


def _phaseit(device: str):
    try:
        import torch
        from phaseit.data.features import extract_multires_mel
        from phaseit.model.phaseit import PhaseItConfig, PhaseItModel
        from phaseit.predict import predict_from_mel
        from safetensors.torch import load_file
    except ImportError as error:
        raise RuntimeError("PhaseIt needs pcmusic[phaseit] on Python 3.12") from error

    cache = os.environ.get("PCMUSIC_CACHE")
    directory = (Path(cache) if cache else Path(torch.hub.get_dir()) / "checkpoints") / "phaseit-v1"

    def checkpoint(filename, sha256):
        path = directory / filename
        if not path.is_file():
            directory.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(f"{_PHASEIT_URL}/{filename}", str(path), hash_prefix=sha256)
        return path

    config = checkpoint("config.json", "796414538da19052b7c917b96950e9f4932cb67baa010fe12b989a3af2a1903c")
    weights = checkpoint("model.safetensors", "92e51bbb163cedc86bb3d5f223c76801b22fc5d27b5fbde0cf05f2670053240c")
    settings = json.loads(config.read_text(encoding="utf-8"))
    model = PhaseItModel(PhaseItConfig(**settings["model"]))
    model.load_state_dict(load_file(weights))
    model.to(device).eval()

    def predict(samples, rate):
        if rate != RATE:
            from scipy.signal import resample_poly
            samples = resample_poly(samples, RATE, rate)
        grid = predict_from_mel(model, extract_multires_mel(samples), torch.device(device), mode="auto")
        # The Rekordbox export rounds to milliseconds. Keep the decoder's full precision
        # and its bar labels, even where a segment boundary drops a beat, as on
        # !Franchesckaar! at 0:29. gridfit counts the steps across the gap.
        return ([b.time_sec for b in grid.beats],
                [b.time_sec for b in grid.beats if b.beat_number == 1])

    return predict


def track(samples: np.ndarray, rate: int = RATE, device: str = "cpu", *,
          model: str = DEFAULT_MODEL) -> tuple[np.ndarray, np.ndarray]:
    """Beat and downbeat times in seconds from mono or (frames, channels) audio."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    # An MCP server speaks JSON over stdout, so the first-run checkpoint download and any
    # library output must not reach it
    with contextlib.redirect_stdout(sys.stderr):
        beats, downbeats = _tracker(device, model)(samples, rate)
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)


def analyze(path, *, bpm: float | None = None, model: str = DEFAULT_MODEL, device: str = "cpu",
            ffmpeg: str | None = None) -> Fit:
    """Track a recording's mix and fit a grid to it, tempo changes and drift included. A
    supplied BPM is kept, and the grid then neither changes tempo nor follows drift.

    PhaseIt tracks the mix once. Beat This also tracks a stem file without its vocal
    and keeps the better fit. The mix is what Beat This was trained on, and the drum stem
    alone misses songs carried by other parts, such as Royals. But a voice can pull it off
    the pulse where little else plays: on Kaleidoscope, piano, strings and Chappell Roan,
    it counted half the song at double time with the grid 200 to 340 ms out, and without
    the vocal held 65 to 69 BPM throughout, within 14 ms.
    """
    mix = audio.read(path, rate=RATE, channels=1, ffmpeg=ffmpeg)[:, 0]
    duration = len(mix) / RATE
    automatic = bpm is None
    found = fit(*track(mix, device=device, model=model), duration, bpm, automatic)
    if not automatic or model == "phaseit":
        return found
    try:
        names = stemfile.stream_names(path, ffmpeg=ffmpeg)
    except ValueError:
        return found
    lowered = [name.lower() for name in names]
    if "vocals" not in lowered or len(names) < 3:
        return found
    instrumental = np.zeros(len(mix), dtype=np.float32)
    for index, name in enumerate(lowered[1:], start=1):
        if name != "vocals":
            stem = audio.read(path, stream=index, rate=RATE, channels=1, ffmpeg=ffmpeg)[:len(mix), 0]
            instrumental[:len(stem)] += stem
    try:
        other = fit(*track(instrumental, device=device, model=model), duration)
    except ValueError:
        return found
    other.source = "instrumental"
    return other if better(other, found) else found
