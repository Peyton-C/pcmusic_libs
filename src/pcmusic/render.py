"""MIDI to audio through a stock sound bank: Apple's DLS synth on macOS, or FluidSynth
with a General MIDI soundfont anywhere.

Apple's is the Housewife renderer: its lead synth turned out to be in Apple's bank, as
the patch or a close soundalike, so for a stock sound it can stand in for the original.
pcmusic builds the renderer from its Swift source the first time, with swiftc from the
Xcode command line tools, and keeps the build in its cache folder.
"""
from __future__ import annotations

import glob
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from importlib import resources

import numpy as np

from . import audio as audio_io
from . import midi

APPLE_BANK = "/System/Library/Components/CoreAudio.component/Contents/Resources/gs_instruments.dls"
# Seconds rendered past the last event, for releases and reverb to ring out
TAIL = 1.8
# Where General MIDI soundfonts are usually installed, for FluidSynth
SOUNDFONTS = (
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/soundfonts/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/default-GM.sf2",
    "/opt/homebrew/share/soundfonts/*.sf2",
    "/opt/homebrew/share/fluid-synth/sf2/*.sf2",
    "/usr/local/share/soundfonts/*.sf2",
    "/usr/local/share/fluid-synth/sf2/*.sf2",
)


class RenderError(RuntimeError):
    pass


def cache_dir() -> str:
    """PCMUSIC_CACHE, or the platform's cache folder."""
    if os.environ.get("PCMUSIC_CACHE"):
        return os.environ["PCMUSIC_CACHE"]
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Caches/pcmusic")
    return os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "pcmusic")


def apple_renderer() -> str:
    """The built Apple renderer, building it first if this source has not been built."""
    if sys.platform != "darwin":
        raise RenderError("Apple's DLS synth is only on macOS, render with FluidSynth instead")
    source = resources.files("pcmusic").joinpath("data/midi2wav.swift").read_bytes()
    built = os.path.join(cache_dir(), f"midi2wav-{hashlib.sha256(source).hexdigest()[:12]}")
    if os.path.isfile(built):
        return built
    swiftc = shutil.which("swiftc")
    if not swiftc:
        raise RenderError("building Apple's renderer needs swiftc, from xcode-select --install")
    os.makedirs(cache_dir(), exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        path = os.path.join(work, "midi2wav.swift")
        with open(path, "wb") as f:
            f.write(source)
        done = subprocess.run([swiftc, "-O", path, "-o", os.path.join(work, "midi2wav")],
                              capture_output=True, text=True)
        if done.returncode != 0:
            raise RenderError(f"swiftc failed: {done.stderr.strip()[-800:]}")
        # Moved in whole, so a build cut short never stands as the renderer
        shutil.move(os.path.join(work, "midi2wav"), built)
    return built


def find_soundfont(explicit: str | None = None) -> str:
    """`explicit`, then PCMUSIC_SOUNDFONT, then a General MIDI soundfont where one is
    usually installed."""
    for candidate in (explicit, os.environ.get("PCMUSIC_SOUNDFONT")):
        if candidate:
            if not os.path.isfile(candidate):
                raise RenderError(f"no soundfont at {candidate}")
            return candidate
    for pattern in SOUNDFONTS:
        found = sorted(glob.glob(pattern))
        if found:
            return found[0]
    raise RenderError("no General MIDI soundfont found, install one such as FluidR3_GM.sf2 "
                      "and pass it, or set PCMUSIC_SOUNDFONT to it")


def render(midi_path, out_path, *, engine: str | None = None, rate: int = 48_000, tail: float = TAIL,
           bank: str | None = None) -> str:
    """Render a MIDI file to a float WAV. `engine` is "apple" or "fluidsynth", Apple's
    by default on macOS. `bank` is the sound bank: a DLS for Apple's, Apple's own GS
    bank by default, or a soundfont for FluidSynth."""
    engine = engine or ("apple" if sys.platform == "darwin" else "fluidsynth")
    midi_path, out_path = str(midi_path), str(out_path)
    if engine == "apple":
        command = [apple_renderer(), midi_path, out_path, str(rate), str(tail), *([bank] if bank else [])]
    elif engine == "fluidsynth":
        binary = shutil.which("fluidsynth")
        if not binary:
            raise RenderError("FluidSynth is not installed")
        # FluidSynth stops at the file's last event, so the tail is written into a copy
        # as the end of its tracks
        song = midi.read(midi_path)
        end = max([n.end for p in song.parts for n in p.notes] + [0.0])
        last_bpm = song.tempos[-1][1] if song.tempos else 120.0
        length = song.seconds(end) + tail
        work = tempfile.mkdtemp()
        padded = os.path.join(work, "padded.mid")
        _pad(midi_path, padded, int(round((end + tail * last_bpm / 60) * song.ppq)))
        command = [binary, "-ni", "-q", "-F", out_path, "-r", str(rate), "-T", "wav", "-O", "float",
                   find_soundfont(bank), padded]
    else:
        raise ValueError(f"no renderer called {engine!r}, use apple or fluidsynth")
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0 or not os.path.isfile(out_path):
        raise RenderError(f"{engine} failed: {(done.stderr or done.stdout).strip()[-800:]}")
    if engine == "fluidsynth":
        shutil.rmtree(work, ignore_errors=True)
        # FluidSynth plays on a couple of seconds past the end, so its render is cut to
        # the length Apple's gives: the last note's end and the tail
        rendered = audio_io.read(out_path, rate=rate)[:int(round(length * rate))]
        audio_io.write(out_path, rendered, rate, codec="pcm_f32le")
    return out_path


def _pad(source: str, out: str, end_tick: int) -> None:
    """A copy of a MIDI file whose tracks all end no sooner than `end_tick`, every event
    kept as it is."""
    import struct
    with open(source, "rb") as f:
        data = f.read()
    size = struct.unpack(">I", data[4:8])[0]
    head, at, chunks = data[:8 + size], 8 + size, []
    while at + 8 <= len(data):
        kind, length = data[at:at + 4], struct.unpack(">I", data[at + 4:at + 8])[0]
        body = data[at + 8:at + 8 + length]
        if kind == b"MTrk":
            body = _pad_track(body, end_tick)
        chunks.append(kind + struct.pack(">I", len(body)) + body)
        at += 8 + length
    with open(out, "wb") as f:
        f.write(head + b"".join(chunks))


def _pad_track(body: bytes, end_tick: int) -> bytes:
    """A track's events up to its end, then its end moved to `end_tick` if that is later."""
    tick, at, status = 0, 0, 0
    while at < len(body):
        start = at
        delta, at = midi._read_vlq(body, at)
        tick += delta
        if body[at] & 0x80:
            status = body[at]
            at += 1
        if status == 0xFF:
            meta = body[at]
            length, after = midi._read_vlq(body, at + 1)
            if meta == 0x2F:
                return body[:start] + midi._vlq(max(delta, end_tick - (tick - delta))) + b"\xFF\x2F\x00"
            at = after + length
        elif status in (0xF0, 0xF7):
            length, at = midi._read_vlq(body, at)
            at += length
        else:
            at += 1 if status & 0xF0 in (0xC0, 0xD0) else 2
    return body + midi._vlq(max(0, end_tick - tick)) + b"\xFF\x2F\x00"


def render_parts(parts, tempo, *, start: float = 0.0, rate: int = 48_000, tail: float = TAIL,
                 engine: str | None = None, bank: str | None = None) -> np.ndarray:
    """Parts rendered straight to a (frames, 2) float array, with the first frame at
    song beat `start`."""
    with tempfile.TemporaryDirectory() as work:
        path, out = os.path.join(work, "parts.mid"), os.path.join(work, "parts.wav")
        midi.write(path, parts, tempo, start=start)
        render(path, out, engine=engine, rate=rate, tail=tail, bank=bank)
        return audio_io.read(out, rate=rate)
