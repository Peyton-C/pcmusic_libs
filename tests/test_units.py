import math

import numpy as np
import pytest

from pcmusic.units import db_to_gain, frames_to_seconds, gain_to_db, samples_to_seconds, seconds_to_samples


def test_decibels_and_gain_convert_both_ways():
    assert db_to_gain(0) == 1.0 and db_to_gain(-6) == pytest.approx(0.501, abs=0.001)
    assert gain_to_db(0.5) == pytest.approx(-6.02, abs=0.01) and gain_to_db(-0.5) == gain_to_db(0.5)
    assert gain_to_db(db_to_gain(np.array([-30.0, -3.5, 2.0]))) == pytest.approx([-30, -3.5, 2])


def test_silence_is_minus_infinity_unless_floored():
    assert gain_to_db(0) == -math.inf
    assert gain_to_db(0, floor=-120) == -120 and gain_to_db(1e-9, floor=-120) == -120
    assert list(gain_to_db(np.array([0.0, 1.0]), floor=-90)) == [-90, 0]


def test_samples_and_seconds_convert_both_ways():
    assert seconds_to_samples(1.0, 44_100) == 44_100 and isinstance(seconds_to_samples(1.0, 44_100), int)
    assert seconds_to_samples(0.00736, 44_100) == 325
    assert list(seconds_to_samples(np.array([0.0, 0.5]), 48_000)) == [0, 24_000]
    assert samples_to_seconds(22_050, 44_100) == 0.5


def test_a_hop_of_44_samples_is_not_a_millisecond():
    assert frames_to_seconds(1000, 44, 44_100) == pytest.approx(0.99773, abs=1e-5)
    assert frames_to_seconds(np.arange(3), 512, 22_050) == pytest.approx([0, 512 / 22_050, 1024 / 22_050])
