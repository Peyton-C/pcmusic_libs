"""pcmusic's analysis JSON: a recording's beat grid and the tracked beats behind it.

The document is how programs outside Python read an analysis, so its layout is the
contract, written up in docs/analysis.md. A change to it bumps VERSION. Key, loudness and
energy join it later as fields of their own.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from .grid import Grid
from .gridfit import Fit

SCHEMA = "pcmusic.analysis"
VERSION = 1


def recording(path, duration: float) -> dict:
    """The file name, its SHA-256 and its length, so an analysis is matched to its file."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return {"file": os.path.basename(str(path)), "sha256": digest.hexdigest(), "duration": float(duration)}


def document(path, found: Fit) -> dict:
    """The analysis document for a recording and the grid fitted to it."""
    grid = found.grid.to_dict()
    grid["bpm"] = round(grid["bpm"], 6)
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "recording": recording(path, found.duration),
        "grid": grid,
        "tracking": {
            "source": found.source,
            "downbeat_found": bool(found.downbeat_found),
            "beats": np.round(found.beats, 3).tolist(),
            "downbeats": np.round(found.downbeats, 3).tolist(),
            "off_grid": found.off_grid,
            "drift": found.drift,
        },
    }


def check(doc: dict) -> dict:
    """The document, if it is one this version of pcmusic reads."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError("not a pcmusic analysis")
    if doc.get("version") != VERSION:
        raise ValueError(f"pcmusic analysis version {doc.get('version')}, this reads {VERSION}")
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
