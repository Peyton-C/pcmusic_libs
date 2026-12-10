# Analysis JSON
pcmusic writes a recording's analysis as one JSON document, so a program in any language reads the grid without running Python. `pcmusic.analysis` builds, writes and reads it. Key, loudness and energy join it later.

## Document
Version 1. A change to the layout bumps the version, and a reader refuses a version it does not know.

```json
{
  "schema": "pcmusic.analysis",
  "version": 1,
  "recording": {"file": "YES GODDD (RF AT).stem.mp4", "sha256": "…", "duration": 159.691},
  "grid": {
    "bpm": 105.981231,
    "beat_zero": 2.4764,
    "beats_per_bar": 4,
    "tempo_changes": [{"time": 119.46, "bpm": 115.93}],
    "markers": [[0.2118, -4], [2.4764, 0], …]
  },
  "tracking": {
    "source": "mix",
    "downbeat_found": true,
    "beats": [1.38, 1.92, …],
    "downbeats": [1.38, 2.5, …],
    "off_grid": [[113.38, 115.76]],
    "drift": [{"seconds": [151.55, 155.3], "bpm": [111.99, 112.23]}]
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
| `tracking.source` | What was tracked: `mix`, or `instrumental` for the stems without the vocal |
| `tracking.downbeat_found` | Whether beat 0 is a downbeat the tracker heard, rather than a guess at the phase |
| `tracking.beats`, `tracking.downbeats` | The tracked times, to the millisecond |
| `tracking.off_grid` | `[start, end]` ranges where tracked beats leave the grid |
| `tracking.drift` | Where a following grid moves from the main tempo, with its tempo at each end |

## Reading the grid
Without markers, beat `b` falls at `beat_zero + b * 60 / bpm`, and each tempo change starts a new piece as [grid.md](grid.md) describes. With markers, the markers are the grid: between two markers the time runs in a straight line from one beat to the other, and past the last it runs at the tempo of the last piece. Before the first marker it runs at the first piece's tempo.
