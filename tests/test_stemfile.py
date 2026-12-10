import numpy as np
import pytest

from conftest import RATE, make_stem_file, needs_ffmpeg
from pcmusic import audio, stemfile
from pcmusic.stems import NI_COLORS, NI_SLOTS

pytestmark = needs_ffmpeg


def _pitch(signal: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(signal[:, 0]))
    return np.argmax(spectrum) * RATE / len(signal)


def test_the_stem_box_names_and_colours_each_stream(tmp_path):
    path = make_stem_file(tmp_path, list(zip(NI_SLOTS, NI_COLORS)))
    assert stemfile.stream_names(path) == ("Mix", "Drums", "Bass", "Other", "Vocals")
    assert stemfile.stem_colors(path) == dict(zip(NI_SLOTS, NI_COLORS))
    stems = stemfile.read_stems(path)
    assert list(stems) == ["Mix", *NI_SLOTS]
    # Each stream is its own tone, 220 Hz apart, so the right one came back
    assert [round(_pitch(stems[name])) for name in stems] == [220, 440, 660, 880, 1100]


def test_any_number_of_stems_with_names_of_their_own(tmp_path):
    names = [("Drums", "#000000"), ("Bass", "#111111"), ("Sax", "#222222")]
    path = make_stem_file(tmp_path, names, streams=4)
    assert stemfile.stream_names(path) == ("Mix", "Drums", "Bass", "Sax")
    assert stemfile.manifest(path)["version"] == 1


def test_five_streams_without_a_stem_box_are_in_nis_order(tmp_path):
    path = make_stem_file(tmp_path)
    assert stemfile.manifest(path) is None and stemfile.stem_colors(path) == {}
    assert stemfile.stream_names(path) == ("Mix", *NI_SLOTS)


def test_a_plain_file_is_its_mix(tmp_path):
    path = audio.write(tmp_path / "plain.wav", np.zeros((100, 2)), RATE)
    assert stemfile.stream_names(path) == ("Mix",)


@pytest.mark.parametrize("names", [
    [("Drums", "#0"), ("Bass", "#0")],
    [("Drums", "#0"), ("drums", "#0"), ("Other", "#0"), ("Vocals", "#0")],
    [("Mix", "#0"), ("Bass", "#0"), ("Other", "#0"), ("Vocals", "#0")],
    [("Drums", "#0"), (" ", "#0"), ("Other", "#0"), ("Vocals", "#0")],
])
def test_a_stem_box_that_does_not_fit_the_streams_is_refused(tmp_path, names):
    path = make_stem_file(tmp_path, names)
    with pytest.raises(ValueError):
        stemfile.stream_names(path)


def test_three_streams_without_a_stem_box_are_not_guessed(tmp_path):
    path = make_stem_file(tmp_path, streams=3)
    with pytest.raises(ValueError, match="found 3 audio streams"):
        stemfile.stream_names(path)
