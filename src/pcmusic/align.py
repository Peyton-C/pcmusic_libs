"""Lining audio up: two versions of a recording, a part against its mix, a downbeat on a sample.

numpy only. Taken from bejeweled's combine.py, where grafting, extending and assembling
line stems up against other versions of a song, unchanged in what it finds.
"""
from __future__ import annotations

import numpy as np

# The coarse search runs on audio averaged down by this much, which finds the offset
# to within a few samples in a fraction of a second, and the chunks below finish it
DECIMATE = 8
CHUNK_SECONDS = 10.0
REFINE_SAMPLES = 64

# A chunk only votes on the offset when the two correlate this well in it. On Work Bitch
# the chunks over 0.3 all landed within 5 samples of each other, while those under it,
# mostly hooks where the words differ, strayed by up to 470.
CHUNK_CONFIDENCE = 0.3
MIN_CHUNKS = 3

# Chunks further than this from the common offset mean the two versions are different
# edits or run at different speeds, and one offset cannot line them up
STEP_TOLERANCE = 0.002
STEP_AGREEMENT = 0.8

# Every offset another edit lines up at is found from chunks of it this long, each
# searched for across the whole of the first. One offset needs this many chunks behind
# it, since a chorus heard again elsewhere in the song wins the odd chunk on its own.
EXTEND_CHUNK_SECONDS = 5.0
OFFSET_SUPPORT = 2
# Chunks that land within this of each other are one offset, found to the sample after.
# HOT TO GO's chunks strayed by up to 30 ms either way of the true offset, from beats
# that line up a little either side of it too.
CLUSTER_SECONDS = 0.05

# Levels are compared in bands across the range a voice occupies
FFT_SAMPLES = 4096
HOP_SAMPLES = 1024
BAND_EDGES = (100.0, 12000.0)
BANDS = 24


def _mono(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio)
    return audio.mean(axis=1) if audio.ndim == 2 else audio


def _averaged(x: np.ndarray) -> np.ndarray:
    usable = len(x) - len(x) % DECIMATE
    return x[:usable].reshape(-1, DECIMATE).mean(axis=1)


def find_offset(reference: np.ndarray, other: np.ndarray, rate: int) -> int:
    """How many samples the other version runs ahead: reference[t] lines up with
    other[t + offset].

    One offset has to hold for the whole recording. Chunks that disagree mean a different
    edit or a different speed, which is refused rather than lined up out of step.
    """
    a, b = _mono(reference), _mono(other)
    low_a, low_b = _averaged(a), _averaged(b)
    size = 1 << (len(low_a) + len(low_b)).bit_length()
    found = np.fft.irfft(np.conj(np.fft.rfft(low_a, size)) * np.fft.rfft(low_b, size), size)
    lag = int(np.argmax(found))
    coarse = (lag if lag < size // 2 else lag - size) * DECIMATE

    chunk, reach = int(CHUNK_SECONDS * rate), REFINE_SAMPLES
    # Padded so the first and last chunks of two versions that start together still have
    # room to be searched either side
    b = np.pad(b, reach)
    lags = []
    for start in range(0, len(a) - chunk + 1, chunk):
        first = start + coarse
        if first < 0 or first + chunk + 2 * reach > len(b):
            continue
        x, y = a[start:start + chunk], b[first:first + chunk + 2 * reach]
        scores = np.correlate(y, x, mode="valid")
        best = int(np.argmax(scores))
        scale = np.linalg.norm(x) * np.linalg.norm(y[best:best + chunk])
        if scale and scores[best] / scale >= CHUNK_CONFIDENCE:
            lags.append(coarse - reach + best)

    if len(lags) < MIN_CHUNKS:
        raise ValueError("the two versions do not line up, they may not be the same recording")
    offset = int(np.median(lags))
    in_step = sum(abs(lag - offset) <= STEP_TOLERANCE * rate for lag in lags)
    if in_step < STEP_AGREEMENT * len(lags):
        raise ValueError("the two versions drift apart, they are different edits or run at "
                         "different speeds")
    return offset


def candidate_offsets(reference: np.ndarray, other: np.ndarray, rate: int) -> list[int]:
    """Every offset another edit lines up with the reference at, to the sample:
    other[t] is reference[t - offset] wherever that offset holds. An extended mix with a
    repeated chorus has two."""
    a, b = _mono(reference), _mono(other)
    low_a, low_b = _averaged(a), _averaged(b)
    chunk = int(EXTEND_CHUNK_SECONDS * rate / DECIMATE)
    if len(low_a) < chunk or len(low_b) < chunk:
        return []
    size = 1 << (len(low_a) + chunk).bit_length()
    spectrum = np.fft.rfft(low_a, size)
    # The reference's level under every chunk-long window, to score each lag on its own
    energy = np.concatenate([[0.0], np.cumsum(low_a.astype(np.float64) ** 2)])
    window_norm = np.sqrt(np.maximum(energy[chunk:] - energy[:-chunk], 0))

    found = []  # (offset, chunk start), at the full rate
    for start in range(0, len(low_b) - chunk + 1, chunk // 2):
        x = low_b[start:start + chunk]
        norm = np.linalg.norm(x)
        if not norm:
            continue
        scores = np.fft.irfft(np.conj(np.fft.rfft(x, size)) * spectrum, size)
        scores = scores[:len(window_norm)] / (window_norm * norm + 1e-12)
        best = int(np.argmax(scores))
        if scores[best] >= CHUNK_CONFIDENCE:
            found.append(((start - best) * DECIMATE, start * DECIMATE))

    found.sort()
    clusters, tolerance = [], CLUSTER_SECONDS * rate
    for offset, start in found:
        if clusters and offset - clusters[-1][-1][0] <= tolerance:
            clusters[-1].append((offset, start))
        else:
            clusters.append([(offset, start)])

    offsets, reach, full = [], int(tolerance) + DECIMATE, chunk * DECIMATE
    for cluster in clusters:
        if len(cluster) < OFFSET_SUPPORT:
            continue
        middle = int(np.median([offset for offset, _ in cluster]))
        total = np.zeros(2 * reach + 1)
        for _, start in cluster:
            x = b[start:start + full]
            y = place(a, start - middle - reach, len(x) + 2 * reach)
            n = len(x) + len(y)
            total += np.fft.irfft(np.conj(np.fft.rfft(x, n)) * np.fft.rfft(y, n), n)[:2 * reach + 1]
        offset = middle + reach - int(np.argmax(total))
        if not any(abs(offset - o) <= DECIMATE for o in offsets):
            offsets.append(offset)
    return offsets


def place(audio: np.ndarray, offset: int, length: int) -> np.ndarray:
    """Audio on another timeline `length` samples long, where its sample `offset` lands on
    the timeline's first, silent wherever it has nothing. Mono or (frames, channels)."""
    audio = np.asarray(audio)
    out = np.zeros((length, *audio.shape[1:]), dtype=np.float32)
    source, target = max(offset, 0), max(-offset, 0)
    count = min(length - target, len(audio) - source)
    if count > 0:
        out[target:target + count] = audio[source:source + count]
    return out


def start_at(audio: np.ndarray, rate: int, seconds: float, lead: float = 0.0) -> np.ndarray:
    """Audio trimmed or padded at the front so the moment at `seconds`, such as bar 1's
    downbeat, lands `lead` seconds in, to the sample. The end is kept."""
    offset = round((seconds - lead) * rate)
    return place(audio, offset, len(audio) - offset)


def band_power(audio: np.ndarray, rate: int, edges=None) -> np.ndarray:
    """Power per band per frame, bands by frames, in BANDS bands from 100 Hz to 12 kHz
    unless `edges` gives others."""
    audio = np.asarray(audio)
    mono = np.pad(_mono(audio), FFT_SAMPLES // 2)
    frames = np.lib.stride_tricks.sliding_window_view(mono, FFT_SAMPLES)[::HOP_SAMPLES]
    window = np.hanning(FFT_SAMPLES).astype(np.float32)
    freqs = np.fft.rfftfreq(FFT_SAMPLES, 1 / rate)
    if edges is None:
        edges = np.geomspace(*BAND_EDGES, BANDS + 1)
    member = np.stack([(freqs >= low) & (freqs < high)
                       for low, high in zip(edges[:-1], edges[1:])]).astype(np.float32)

    out = np.empty((len(member), len(frames)), dtype=np.float32)
    # A few hundred frames at a time, the whole spectrogram at once is gigabytes
    for start in range(0, len(frames), 256):
        spectrum = np.fft.rfft(frames[start:start + 256] * window, axis=1) / window.sum()
        out[:, start:start + 256] = member @ (np.abs(spectrum) ** 2).T
    return out


def fit_gain(mix: np.ndarray, part: np.ndarray) -> float:
    """The gain at which an aligned part comes out of the mix most completely.

    Parts are often released louder than they sit in the mix, an instrumental having more
    room under its limiter. Whatever else is in the mix does not correlate with the part
    over a whole song, so it does not pull the fit. Neither does whatever of the part
    itself fails to line up, so this is the gain to subtract at, and reads under the level
    the part sits at wherever the two are not one waveform.
    """
    power = float(np.vdot(part, part))
    return float(np.vdot(mix, part)) / power if power else 1.0


def fit_levels(mix: np.ndarray, parts: dict[str, np.ndarray], rate: int) -> dict[str, float]:
    """The gain that brings each aligned stereo part to the level it sits at in the mix.

    The fit is on power in bands and not on the waveform, since a part from another
    master, or one that creeps a few samples against the mix over the song, stops
    correlating long before it stops being the same sound at the same level. Hot N Cold's
    acapella wanders 30 samples either way of its mix and correlates with it at 0.05,
    which fit_gain read as 21.5 dB down where this reads 2.7, and the vocal came out 19 dB
    under two separations of the same mix. Its instrumental, 7 samples out at either end,
    read 3.3 dB down and 2.0 here, which is also what the intro measures with nobody
    singing over it.

    Both parts account for the whole mix between them. One alone leaves the rest of the
    song, which is taken as a level of its own in each band, or all of it would count
    towards the part. What of the rest still rises and falls with the part reads as the
    part, 0.2 dB of Hot N Cold's acapella and 0.3 of its instrumental.
    """
    def power(audio):
        # A channel at a time, a part out of phase between the sides is still there
        return sum(band_power(audio[:, [side]], rate) for side in (0, 1)).astype(np.float64)

    m = power(mix)
    p = [power(part) for part in parts.values()]
    # Every band counts alike, or the fit is of the bass alone
    weight = 1 / (m.mean(axis=1, keepdims=True) + 1e-20)
    if len(p) == 1:
        m, p = m - m.mean(axis=1, keepdims=True), [p[0] - p[0].mean(axis=1, keepdims=True)]
    squared = np.linalg.lstsq(np.stack([(x * weight).ravel() for x in p], axis=1),
                              (m * weight).ravel(), rcond=None)[0]
    # A part whose power the mix does not follow at all has no level to find this way
    return {name: float(np.sqrt(g)) if g > 0 else abs(fit_gain(mix, part))
            for (name, part), g in zip(parts.items(), squared)}
