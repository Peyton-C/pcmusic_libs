import shutil
import sys

import numpy as np
import pytest

from pcmusic import midi, render
from pcmusic.grid import Grid
from pcmusic.midi import Note, Part
from conftest import needs_ffmpeg

RATE = 48_000
GRID = Grid(120.0, 0.0)
PARTS = [Part("Lead", [Note(0, 1, 72, 110), Note(2, 1, 76, 110)], program=81), Part("Bass", [Note(0, 4, 40, 110)], program=38, channel=1)]


def soundfont():
    try:
        return render.find_soundfont()
    except render.RenderError:
        import glob
        found = glob.glob("/opt/homebrew/share/fluid-synth/sf2/*.sf2")
        return found[0] if found else None


needs_apple = pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("swiftc"), reason="needs macOS and swiftc")
needs_fluidsynth = pytest.mark.skipif(not shutil.which("fluidsynth") or not soundfont(), reason="needs FluidSynth and a soundfont")


@pytest.fixture
def cache(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("PCMUSIC_CACHE", str(tmp_path_factory.getbasetemp() / "pcmusic-cache"))


def check(audio):
    # Two seconds of notes, then the tail
    assert len(audio) == pytest.approx((2.0 + render.TAIL) * RATE, abs=RATE * 0.01)
    level = np.abs(audio).max(axis=1)
    assert level[:int(0.05 * RATE)].max() > 0.01
    # The lead's second note sounds a second in, its first is gone by then
    assert np.abs(audio[int(1.2 * RATE):int(1.8 * RATE)]).max() > 0.01


@needs_ffmpeg
@needs_apple
def test_apple(cache):
    check(render.render_parts(PARTS, GRID, engine="apple", rate=RATE))
    # Built once and kept
    assert render.apple_renderer() == render.apple_renderer()


@needs_ffmpeg
@needs_fluidsynth
def test_fluidsynth(tmp_path):
    check(render.render_parts(PARTS, GRID, engine="fluidsynth", rate=RATE, bank=soundfont()))


def test_padding_keeps_every_event(tmp_path):
    source, padded = tmp_path / "a.mid", tmp_path / "b.mid"
    midi.write(source, PARTS, 133.0)
    render._pad(str(source), str(padded), 480 * 10)
    a, b = midi.read(source), midi.read(padded)
    assert [p.notes for p in a.parts] == [p.notes for p in b.parts]
    assert [p.program for p in b.parts] == [81, 38]
    assert b.tempos == a.tempos


def test_unknown_engine(tmp_path):
    with pytest.raises(ValueError):
        render.render(tmp_path / "a.mid", tmp_path / "a.wav", engine="timidity")


def test_a_missing_soundfont_says_so(tmp_path):
    with pytest.raises(render.RenderError, match="no soundfont"):
        render.find_soundfont(str(tmp_path / "none.sf2"))
