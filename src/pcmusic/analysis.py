"""pcmusic's analysis JSON: a recording's beat grid, key, loudness and singing.

The document is how programs outside Python read an analysis, so its layout is the
contract, written up in docs/analysis.md. A change to it bumps VERSION.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from . import audio, harmony, levels, loudness, stemfile, tracking
from .grid import Grid
from .gridfit import Fit

SCHEMA = "pcmusic.analysis"
VERSION = 2
# Version 2 only added fields, so a version 1 document still reads
READS = (1, 2)


def recording(path, duration: float) -> dict:
    """The file name, its SHA-256 and its length, so an analysis is matched to its file."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return {"file": os.path.basename(str(path)), "sha256": digest.hexdigest(), "duration": float(duration)}


def key_fields(estimate: harmony.KeyEstimate, tune: float, vocal_classes=None) -> dict:
    """The key as the document holds it, with the profiles a reader needs to check a part
    against another song's key without the audio."""
    def shares(vector):
        vector = np.asarray(vector, dtype=float)
        return np.round(vector / vector.sum(), 4).tolist() if vector.sum() > 0 else None
    runner_up = estimate.ranking[1][0]
    return {"key": estimate.key.name, "camelot": estimate.key.camelot, "score": round(estimate.score, 3),
            "runner_up": runner_up.name, "margin": round(estimate.margin, 3), "tuning": round(tune, 3),
            "profile": shares(estimate.profile),
            "vocal_pitch_classes": None if vocal_classes is None else shares(vocal_classes)}


def document(path, found: Fit, *, key: dict | None = None, loud: loudness.Loudness | None = None,
             vocals: list | None = None) -> dict:
    """The analysis document for a recording. Key, loudness and vocals are null when not
    measured, and vocals is null for a file without a vocal stem."""
    grid = found.grid.to_dict()
    grid["bpm"] = round(grid["bpm"], 6)
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "recording": recording(path, found.duration),
        "grid": grid,
        "key": key,
        "loudness": None if loud is None else loud.to_dict(),
        "vocals": vocals,
        "tracking": {
            "source": found.source,
            "downbeat_found": bool(found.downbeat_found),
            "beats": np.round(found.beats, 3).tolist(),
            "downbeats": np.round(found.downbeats, 3).tolist(),
            "off_grid": found.off_grid,
            "drift": found.drift,
        },
    }


def analyze(path, *, bpm: float | None = None, model: str = tracking.DEFAULT_MODEL,
            decoder: str = "auto", repair_gaps: bool = False, device: str = "cpu",
            ffmpeg: str | None = None) -> dict:
    """Analyze a recording or stem file into a document with its grid, key, loudness and,
    with a vocal stem, where it is sung. The model selects the beat tracker.

    The key is found in the stems without drums where there are stems, and in the mix
    where there are not. Loudness is the mix's."""
    found = tracking.analyze(path, bpm=bpm, model=model, decoder=decoder, repair_gaps=repair_gaps,
                             device=device, ffmpeg=ffmpeg)
    mix = audio.read(path, rate=48_000, ffmpeg=ffmpeg)
    loud = loudness.measure(mix, 48_000)
    try:
        names = [name.lower() for name in stemfile.stream_names(path, ffmpeg=ffmpeg)]
    except ValueError:
        names = ["mix"]

    def read(index):
        return audio.read(path, stream=index, rate=harmony.RATE, channels=1, ffmpeg=ffmpeg)[:, 0]

    harmonic = None
    for index, name in enumerate(names[1:], start=1):
        if name != "drums":
            stem = read(index)
            harmonic = stem if harmonic is None else harmonic[:len(stem)] + stem[:len(harmonic)]
    if harmonic is None:
        harmonic = read(0)
    tune = harmony.tuning(harmonic)
    estimate = harmony.estimate_key(harmony.chroma(harmonic, tune=tune))
    vocals = vocal_classes = None
    if "vocals" in names[1:]:
        voice = read(names.index("vocals"))
        vocals = levels.vocal_activity(voice, harmony.RATE)
        vocal_classes = harmony.pitch_classes(harmony.pitch(voice), tune)
    return document(path, found, key=key_fields(estimate, tune, vocal_classes), loud=loud, vocals=vocals)


def check(doc: dict) -> dict:
    """The document, if it is one this version of pcmusic reads."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError("not a pcmusic analysis")
    if doc.get("version") not in READS:
        raise ValueError(f"pcmusic analysis version {doc.get('version')}, this reads {', '.join(map(str, READS))}")
    return doc


def grid(doc: dict) -> Grid:
    return Grid.from_dict(check(doc)["grid"])


def write(path, doc: dict) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(check(doc), file, ensure_ascii=False)
        file.write("\n")


def read(path) -> dict:
    with open(path, encoding="utf-8") as file:
        return check(json.load(file))
