import pytest

from pcmusic.tempo import stretch_percent


@pytest.mark.parametrize("own, bpm, percent", [
    (120, 120, 0.0), (120, 126, 5.0), (70, 140, 0.0), (150, 75, 0.0), (90, 120, 33.3),
    (87, 112, 28.7), (119, 112, -5.9),
])
def test_stretch(own, bpm, percent):
    assert stretch_percent(own, bpm) == percent


def test_no_tempo_no_stretch():
    assert stretch_percent(None, 120) is None and stretch_percent(0, 120) is None
