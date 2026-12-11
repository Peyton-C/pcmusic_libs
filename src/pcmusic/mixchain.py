"""The mix chain the mashup builds ended with nearly every time, as one function.

Buses go in, the four export stems come out, and the stems sum exactly to the pre-master
mix: every send folds into the stem it came from. The defaults are the builds' own, and a
project overrides any of them in Settings. Supercut holds its mashup preset; this holds
the chain.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import dsp

STEMS = ("Drums", "Bass", "Other", "Vocals")


@dataclass
class Settings:
    # High pass on the drum and bass buses
    low_cut: float = 28.0
    # The bass under this ducks under the kick, keyed from the drums under it
    duck_below: float = 110.0
    duck_db: float = 3.0
    duck_smooth: float = 15.0
    # Vocal bus
    vocal_low_cut: float = 95.0
    presence: tuple[float, float, float] = (3_700.0, 1.25, 1.0)   # Hz, dB, Q
    harshness: tuple[float, float, float] = (5_600.0, -1.5, 1.2)
    de_ess: tuple[float, float] = (6_200.0, 8_800.0)
    de_ess_threshold: float = -30.0
    de_ess_ratio: float = 4.0
    vocal_threshold: float = -18.0
    vocal_ratio: float = 2.75
    vocal_attack: float = 11.0
    vocal_release: float = 125.0
    # The builds' vocal compressors read RMS: build_v5's simple_comp and build_v3's
    # acompressor. Their makeup ran 0.9 to 1.5 dB; none here, so a preset sets its own.
    vocal_detection: str = "rms"
    vocal_makeup: float = 0.0
    # Sends, in dB: a short room under the vocals, and halls for throws. Drum Throws is
    # for hits that ring out, such as stomps in a bridge, so their hall stays in Drums.
    room_db: float = -17.0
    hall_db: float = 0.0
    # The pocket on Other: the mid ducks in this band, keyed to the vocal
    pocket: tuple[float, float] = (1_300.0, 3_800.0)
    pocket_db: float = 4.5
    pocket_side_db: float = 0.6
    other_low_cut: float = 90.0
    key_attack: float = 25.0
    key_release: float = 185.0
    # Backing vocals sit wide
    backing_width: tuple[float, float] = (0.6, 1.2)
    # The vocal bus follows the section curve at this exponent, so it moves less
    vocal_follow: float = 0.6
    seed: int = 0
    extra: dict = field(default_factory=dict)


def _key(signal_: np.ndarray, rate: int, settings: Settings) -> np.ndarray:
    """A 0 to 1 envelope of a signal, 1 at its loud passages."""
    env = dsp.envelope(signal_, rate, settings.key_attack, settings.key_release)
    loud = np.percentile(env, 95)
    return np.clip(env / loud, 0, 1) if loud > 0 else np.zeros_like(env)


def _band_gain(audio: np.ndarray, rate: int, low: float, high: float | None, gain: np.ndarray) -> np.ndarray:
    """Audio with one band scaled by a gain curve. The band is a zero-phase filter, so the
    rest is the audio less the band."""
    band = dsp.lowpass(audio, rate, low) if high is None else dsp.bandpass(audio, rate, low, high)
    g = gain[:, None] if audio.ndim == 2 else gain
    return (audio - band + band * g).astype(np.float32)


def chain(buses: dict, rate: int, settings: Settings | None = None, *, curve: np.ndarray | None = None,
          vocal_curve: np.ndarray | None = None) -> dict:
    """The four export stems from stereo buses.

    Buses are named Drums, Bass, Other and Vocals, with Backing for backing vocals, and
    Vocal Throws, Other Throws and Drum Throws for what goes to the halls. Any may be left out. `curve`
    is the section volume curve, a gain per sample on every stem, and `vocal_curve` the
    vocal's own section gain on top.
    """
    s = settings or Settings()
    length = max(len(b) for b in buses.values())

    def bus(name):
        audio = buses.get(name)
        out = np.zeros((length, 2), np.float32)
        if audio is not None:
            out[:len(audio)] = audio
        return out

    drums = dsp.highpass(bus("Drums"), rate, s.low_cut)
    bass = dsp.highpass(bus("Bass"), rate, s.low_cut)
    # Bass ducks under the kick
    kick = np.abs(dsp.lowpass(drums, rate, s.duck_below)).max(axis=1)
    kick = dsp.lowpass(kick, rate, s.duck_smooth, order=2)
    loud = np.percentile(kick, 99)
    duck = 10 ** (-s.duck_db * np.clip(kick / loud, 0, 1) / 20) if loud > 0 else np.ones(length)
    bass = _band_gain(bass, rate, s.duck_below, None, duck.astype(np.float32))

    vocals = bus("Vocals") + dsp.width(bus("Backing"), *s.backing_width)
    vocals = dsp.highpass(vocals, rate, s.vocal_low_cut)
    vocals = dsp.bell(vocals, rate, s.presence[0], s.presence[1], s.presence[2])
    vocals = dsp.bell(vocals, rate, s.harshness[0], s.harshness[1], s.harshness[2])
    sibilance = dsp.bandpass(vocals, rate, *s.de_ess)
    vocals = vocals - sibilance + dsp.compress(sibilance, rate, s.de_ess_threshold, s.de_ess_ratio, 2.0, 60.0)
    vocals = dsp.compress(vocals, rate, s.vocal_threshold, s.vocal_ratio, s.vocal_attack, s.vocal_release,
                          makeup_db=s.vocal_makeup, detection=s.vocal_detection)

    # The pocket: Other's mid makes room in the vocal's band while the vocal sings
    other = dsp.highpass(bus("Other"), rate, s.other_low_cut)
    mid, side = dsp.mid_side(other)
    key = _key(vocals, rate, s)
    mid = _band_gain(mid, rate, *s.pocket, (10 ** (-s.pocket_db * key / 20)).astype(np.float32))
    other = dsp.left_right(mid, side * 10 ** (s.pocket_side_db / 20))

    if vocal_curve is not None:
        vocals = vocals * vocal_curve[:length, None]
    room = dsp.reverb(vocals, rate, dsp.ROOM, seed=s.seed) * 10 ** (s.room_db / 20)
    vocal_hall = dsp.reverb(bus("Vocal Throws"), rate, dsp.HALL, seed=s.seed + 1) * 10 ** (s.hall_db / 20)
    other_hall = dsp.reverb(bus("Other Throws"), rate, dsp.HALL, seed=s.seed + 2) * 10 ** (s.hall_db / 20)
    drum_hall = dsp.reverb(bus("Drum Throws"), rate, dsp.HALL, seed=s.seed + 3) * 10 ** (s.hall_db / 20)
    stems = {"Drums": drums + drum_hall, "Bass": bass, "Other": other + other_hall, "Vocals": vocals + room + vocal_hall}
    if curve is not None:
        section = curve[:length, None].astype(np.float32)
        for name in ("Drums", "Bass", "Other"):
            stems[name] = stems[name] * section
        stems["Vocals"] = stems["Vocals"] * np.sign(section) * np.abs(section) ** s.vocal_follow
    return {name: stems[name].astype(np.float32) for name in STEMS}


def premaster(stems: dict) -> np.ndarray:
    """The pre-master mix, which the stems sum to exactly."""
    return np.sum([stems[name] for name in STEMS if name in stems], axis=0).astype(np.float32)
