import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pcmusic import tracking


def test_phaseit_tracks_mono_at_its_own_rate_and_keeps_decoder_labels(tmp_path, monkeypatch, capsys):
    # A pickup and a dropped beat. Counting every fourth prediction would shift the bar.
    times = [0.12345, 0.62345, 1.12345, 2.12345, 2.62345]
    entries = [SimpleNamespace(time_sec=t, beat_number=n) for t, n in zip(times, [4, 1, 2, 4, 1])]
    network = Mock()
    extract = Mock(return_value="mel")

    def predict(model, mel, device, mode):
        assert model is network and mel == "mel" and device == "cpu" and mode == "auto"
        print("model output")
        return SimpleNamespace(beats=entries)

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
        assert np.array_equal(beats, times)
        assert np.array_equal(downbeats, [times[1], times[4]])
        mono = extract.call_args.args[0]
        assert mono.shape == (22_050,) and mono.dtype == np.float32
        assert mono[100:-100] == pytest.approx(0.5)
        tracking.track(mono, model="phaseit")
        load.assert_called_once_with(cache / "model.safetensors")
        assert capsys.readouterr().out == ""
    finally:
        tracking._tracker.cache_clear()


def test_missing_phaseit_names_the_extra_and_python_version(monkeypatch):
    monkeypatch.setitem(sys.modules, "phaseit.data.features", None)
    with pytest.raises(RuntimeError, match=r"pcmusic\[phaseit\].*3\.12"):
        tracking.track(np.zeros(100), model="phaseit")


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="beat-this.*phaseit"):
        tracking.track(np.zeros(100), model="unknown")
