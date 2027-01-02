import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pcmusic import tracking


def test_phaseit_tracks_mono_at_its_own_rate_and_keeps_decoder_labels(tmp_path, monkeypatch, capsys):
    # A pickup and a dropped beat. Counting every fourth prediction would shift the bar.
    times = 0.12345 + np.arange(10) * 0.5
    entries = [SimpleNamespace(time_sec=t, beat_number=(i - 1) % 4 + 1)
               for i, t in enumerate(times) if i != 5]
    network = Mock()
    extract = Mock(return_value="mel")
    modes = []

    def predict(model, mel, device, mode):
        assert model is network and mel == "mel" and device == "cpu"
        modes.append(mode)
        print("model output")
        return SimpleNamespace(beats=entries, anchors_sec=[times[5]])

    monkeypatch.setenv("PCMUSIC_CACHE", str(tmp_path))
    cache = tmp_path / "phaseit-v1"
    cache.mkdir()
    (cache / "config.json").write_text('{"model": {"use_meter_head": true}}')
    (cache / "model.safetensors").touch()
    load = Mock()
    modules = {
        "torch": SimpleNamespace(device=str, Tensor=type("Tensor", (), {})),
        "phaseit.data.features": SimpleNamespace(extract_multires_mel=extract),
        "phaseit.model.phaseit": SimpleNamespace(PhaseItConfig=dict, PhaseItModel=Mock(return_value=network)),
        "phaseit.predict": SimpleNamespace(predict_from_mel=predict),
        "safetensors.torch": SimpleNamespace(load_file=load),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    samples = np.tile([0.25, 0.75], (44_100, 1))
    try:
        beats, downbeats = tracking.track(samples, 44_100, model="phaseit")
        assert np.array_equal(beats, np.delete(times, 5))
        assert np.array_equal(downbeats, times[[1, 9]])
        mono = extract.call_args.args[0]
        assert mono.shape == (22_050,) and mono.dtype == np.float32
        assert mono[100:-100] == pytest.approx(0.5)
        repaired, bars = tracking.track(mono, model="phaseit", repair_gaps=True)
        np.testing.assert_allclose(repaired, times, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(bars, downbeats)
        tracking.track(mono, model="phaseit", decoder="constant")
        assert modes == ["auto", "auto", "constant"]
        load.assert_called_once_with(cache / "model.safetensors")
        assert capsys.readouterr().out == ""
    finally:
        tracking._tracker.cache_clear()


def test_gap_repair_checks_each_original_interval_and_its_own_boundary():
    times = np.arange(22) * 0.5
    beats = np.delete(times, [4, 10, 16])
    repaired = tracking._repair_gaps(beats, [times[4] - 0.059, times[10] + 0.061, times[16]])
    np.testing.assert_array_equal(repaired, np.delete(times, 10))
    np.testing.assert_array_equal(beats, np.delete(times, [4, 10, 16]))


@pytest.mark.parametrize("gaps, anchors", [
    ([0.5] * 3 + [1.0] + [0.5] * 3, []),       # no decoder boundary
    ([0.5] * 3 + [1.0] + [0.5] * 2, [2.0]),    # too close to the end
    ([0.5] * 3 + [1.0, 0.54, 0.5, 0.5], [2.0]),  # unsteady neighbours
    ([0.5] * 3 + [1.06] + [0.5] * 3, [2.03]),  # longer than a double interval
])
def test_gap_repair_leaves_uncertain_gaps_alone(gaps, anchors):
    beats = np.cumsum([0, *gaps])
    np.testing.assert_array_equal(tracking._repair_gaps(beats, anchors), beats)


@pytest.mark.parametrize("options", [
    {"decoder": "constant"},
    {"repair_gaps": True},
    {"model": "phaseit", "decoder": "constant", "repair_gaps": True},
    {"model": "phaseit", "decoder": "unknown"},
])
def test_incompatible_options_are_rejected_before_loading_a_model(options):
    with pytest.raises(ValueError):
        tracking.track(np.zeros(100), **options)


def test_missing_phaseit_names_the_extra_and_python_version(monkeypatch):
    monkeypatch.setitem(sys.modules, "phaseit.data.features", None)
    with pytest.raises(RuntimeError, match=r"pcmusic\[phaseit\].*3\.12"):
        tracking.track(np.zeros(100), model="phaseit")


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="beat-this.*phaseit"):
        tracking.track(np.zeros(100), model="unknown")
