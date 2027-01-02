import hashlib
import json

import numpy as np
import pytest

from pcmusic import analysis, tracking
from pcmusic.gridfit import fit

from conftest import RATE, make_stem_file, needs_ffmpeg, tone


def played(bpm, count, start=0.5):
    return start + np.arange(count) * 60 / bpm


def test_a_document_reads_back_to_its_grid(tmp_path):
    song = tmp_path / "song.wav"
    song.write_bytes(b"not really audio")
    beats = played(135, 400)
    found = fit(beats, beats[::4], 180)
    doc = analysis.document(song, found)
    assert doc["schema"] == "pcmusic.analysis" and doc["version"] == analysis.VERSION
    assert doc["recording"] == {"file": "song.wav", "duration": 180.0,
                                "sha256": hashlib.sha256(b"not really audio").hexdigest()}
    assert doc["tracking"]["source"] == "mix" and doc["tracking"]["downbeat_found"] is True
    path = tmp_path / "song.analysis.json"
    analysis.write(path, doc)
    again = analysis.read(path)
    assert again == json.loads(json.dumps(doc))
    grid = analysis.grid(again)
    assert grid.time_at(np.arange(0, 300, 7)) == pytest.approx(found.grid.time_at(np.arange(0, 300, 7)))


def test_other_documents_are_refused_and_version_1_still_reads():
    with pytest.raises(ValueError):
        analysis.check({"version": 1})
    with pytest.raises(ValueError):
        analysis.check({"schema": "pcmusic.analysis", "version": analysis.VERSION + 1})
    assert analysis.check({"schema": "pcmusic.analysis", "version": 1})


@needs_ffmpeg
@pytest.mark.parametrize("model, passes, options", [
    ("beat-this", 2, {}),
    ("phaseit", 1, {}),
    ("phaseit", 1, {"decoder": "constant"}),
    ("phaseit", 1, {"repair_gaps": True}),
])
def test_a_stem_file_is_analyzed_whole(tmp_path, monkeypatch, model, passes, options):
    # The conftest stem file holds tones: mix 220, drums 440, bass 660, other 880 and
    # vocals 1100 Hz, so the stems without drums are E, A and C#, an A major chord
    path = make_stem_file(tmp_path)
    calls = fake_tracker(monkeypatch, [played(120, 40, start=0.05)] * passes, expected=model, **options)
    doc = analysis.analyze(path, model=model, **options)
    assert len(calls) == passes and doc["tracking"]["source"] == "mix"
    assert doc["version"] == 2 and doc["grid"]["bpm"] == pytest.approx(120)
    # The mix is a sine at 0.5 and 0.4: -7.6 LUFS before K-weighting takes a little off 220 Hz
    assert doc["loudness"]["integrated"] == pytest.approx(-7.8, abs=0.1)
    assert doc["vocals"] == [[0.0, 1.0]]
    key = doc["key"]
    assert set(key) == {"key", "camelot", "score", "runner_up", "margin", "tuning", "profile",
                        "vocal_pitch_classes"}
    assert (key["key"], key["camelot"]) == ("A", "11B")
    assert set(np.argsort(key["profile"])[-3:]) == {1, 4, 9}
    assert sum(key["profile"]) == pytest.approx(1, abs=0.001)
    # 1100 Hz is a C#, a seventh of a semitone flat
    assert np.argmax(key["vocal_pitch_classes"]) == 1
    json.dumps(doc)


def fake_tracker(monkeypatch, results, expected="beat-this", **options):
    """Stand in for the selected tracker: each call returns the next (beats, downbeats)."""
    calls = []

    def track(samples, rate=tracking.RATE, device="cpu", *, model, decoder="auto", repair_gaps=False):
        assert model == expected
        assert decoder == options.get("decoder", "auto")
        assert repair_gaps == options.get("repair_gaps", False)
        calls.append(np.asarray(samples).copy())
        beats = results[len(calls) - 1]
        return beats, beats[::4]
    monkeypatch.setattr(tracking, "track", track)
    return calls


def test_constant_decoder_keeps_one_tempo_and_respects_a_supplied_bpm(monkeypatch):
    beats = played(120, 80)
    # Give the fitter a shift it would follow in automatic mode.
    beats[56:] += 0.1
    monkeypatch.setattr(tracking.audio, "read", lambda *args, **kwargs: np.zeros((41 * tracking.RATE, 1)))
    fake_tracker(monkeypatch, [beats, beats], expected="phaseit", decoder="constant")
    for bpm in (None, 121):
        found = tracking.analyze("song", model="phaseit", decoder="constant", bpm=bpm)
        assert found.grid.bpm == pytest.approx(bpm or 120)
        assert not found.grid.changes and not found.grid.varies


@needs_ffmpeg
def test_a_plain_file_is_tracked_once(tmp_path, monkeypatch):
    song = tmp_path / "song.wav"
    tracking.audio.write(song, tone(440, 2), RATE)
    calls = fake_tracker(monkeypatch, [played(120, 40, start=0.05)])
    found = tracking.analyze(song)
    assert len(calls) == 1 and len(calls[0]) == 2 * tracking.RATE
    assert found.duration == pytest.approx(2)
    assert found.grid.bpm == pytest.approx(120) and found.grid.beat_zero == pytest.approx(0.05)
    assert found.source == "mix"


@needs_ffmpeg
def test_a_stem_file_keeps_the_grid_without_its_vocal_when_that_fits_better(tmp_path, monkeypatch):
    path = make_stem_file(tmp_path)
    steady = played(70, 200)
    lost = steady.copy()
    lost[60:120] += np.random.default_rng(2).uniform(0.15, 0.35, 60) * 60 / 70
    calls = fake_tracker(monkeypatch, [np.sort(lost), steady])
    found = tracking.analyze(path)
    assert len(calls) == 2 and found.source == "instrumental" and found.off_grid == []
    # The instrumental is the mix's stems other than the vocal: 440, 660 and 880 Hz
    spectrum = np.abs(np.fft.rfft(calls[1]))
    freqs = np.fft.rfftfreq(len(calls[1]), 1 / tracking.RATE)
    loud = {int(round(f)) for f in freqs[spectrum > spectrum.max() / 4]}
    assert loud == {440, 660, 880}

    # The other way round, the mix's grid stands
    fake_tracker(monkeypatch, [steady, np.sort(lost)])
    assert tracking.analyze(path).source == "mix"
    # A supplied BPM is kept, so the mix is tracked once
    calls = fake_tracker(monkeypatch, [steady])
    assert tracking.analyze(path, bpm=70).grid.bpm == 70 and len(calls) == 1
