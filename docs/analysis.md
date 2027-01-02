# Analysis JSON
pcmusic writes a recording's analysis as one JSON document, so a program in any language reads the grid, key, loudness and singing without running Python. `pcmusic.analysis` builds, writes and reads it, and `analyze(path)` makes one from a file. Add `pcmusic[grid]` for Beat This or, on Python 3.12, add `pcmusic[phaseit]` and pass `model="phaseit"` for PhaseIt. See [grid.md](grid.md#phaseit) for constant tempo and gap repair.

## Document
Version 2. A change to the layout bumps the version, and a reader refuses a version it does not know. Version 2 added `key`, `loudness` and `vocals`, so pcmusic still reads version 1.

```json
{
  "schema": "pcmusic.analysis",
  "version": 2,
  "recording": {"file": "YES GODDD (RF AT).stem.mp4", "sha256": "…", "duration": 159.691},
  "grid": {
    "bpm": 105.988545,
    "beat_zero": 2.4786,
    "beats_per_bar": 4,
    "tempo_changes": [{"time": 119.44, "bpm": 115.97}],
    "markers": [[0.2142, -4], [2.4786, 0], [119.095, 206], …]
  },
  "key": {
    "key": "Dm", "camelot": "7A", "score": 0.456, "runner_up": "F", "margin": 0.034, "tuning": -0.057,
    "profile": [0.0785, 0.0804, 0.0811, …],
    "vocal_pitch_classes": [0.0529, 0.0162, 0.0205, …]
  },
  "loudness": {"integrated": -19.55, "range": 2.84, "true_peak": -5.42, "sample_peak": -5.45},
  "vocals": [[3.25, 40.4], [42.3, 44.75], [46.55, 49.8], …],
  "tracking": {
    "source": "mix",
    "downbeat_found": true,
    "beats": […],
    "downbeats": […],
    "off_grid": [[113.38, 115.76]],
    "drift": [{"seconds": [151.02, 156.35], "bpm": [112.42, 113.74]}]
  }
}
```

## Fields
All times are seconds into the recording.

| Field | What |
| --- | --- |
| `recording.file` | The file's name, without its folder |
| `recording.sha256` | The file's SHA-256, so an analysis is matched to its file after a rename |
| `recording.duration` | The recording's length |
| `grid.bpm` | The main tempo, the one the song holds longest |
| `grid.beat_zero` | The time of beat 0, the first downbeat. Bar 1 starts there |
| `grid.beats_per_bar` | Beats in a bar |
| `grid.tempo_changes` | `{"time", "bpm"}` for each change, with `"bar": true` when it starts a bar. Empty for one tempo |
| `grid.markers` | `[time, beat]` pairs, or null when the grid does not follow the music |
| `key.key`, `key.camelot` | The key, as `Abm` and as Camelot `1A`. See [harmony.md](harmony.md) for how far to trust it |
| `key.score`, `key.runner_up`, `key.margin` | How well the key fits, the next best key, and how far ahead the key is. Under about 0.05, the two are a toss-up |
| `key.tuning` | How far the music sits from A440, in semitones |
| `key.profile` | The share of pitched energy on each pitch class, C first, in the stems without drums or in the mix |
| `key.vocal_pitch_classes` | The share of the vocal's pitched moments on each pitch class, C first, or null without a vocal stem |
| `loudness.integrated` | EBU R128 integrated loudness in LUFS, or null for silence |
| `loudness.range` | Loudness range in LU |
| `loudness.true_peak`, `loudness.sample_peak` | In dBTP and dBFS |
| `vocals` | `[start, end]` stretches where the vocal stem is singing, or null without a vocal stem |
| `tracking.source` | What was tracked: `mix`, or `instrumental` for the stems without the vocal |
| `tracking.downbeat_found` | Whether beat 0 is a downbeat the tracker heard, rather than a guess at the phase |
| `tracking.beats`, `tracking.downbeats` | The tracked times, to the millisecond. With gap repair, `beats` includes inserted beats and `downbeats` keeps the original detections |
| `tracking.off_grid` | `[start, end]` ranges where tracked beats leave the grid |
| `tracking.drift` | Where a following grid moves from the main tempo, with its tempo at each end |

## Reading the grid
Without markers, beat `b` falls at `beat_zero + b * 60 / bpm`, and each tempo change starts a new piece as [grid.md](grid.md) describes. With markers, the markers are the grid: between two markers the time runs in a straight line from one beat to the other, and past the last it runs at the tempo of the last piece. Before the first marker it runs at the first piece's tempo.
