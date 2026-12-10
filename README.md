# pcmusic_libs
Various shared libraries used across my music related projects

## Install
From a sibling project managed with uv:

```
uv add --editable ../pcmusic_libs
```

pcmusic needs Python 3.11 or newer and numpy. Reading and writing audio needs FFmpeg on your PATH, or set `PCMUSIC_FFMPEG` to its path. Tests run with `uv run pytest`, and the audio tests skip without FFmpeg.

## Modules
| Module | What |
| --- | --- |
| `pcmusic.grid` | Beat grids: seconds to beats and bars and back, across tempo changes. Bars count from 1, and beat 0 is the first downbeat |
| `pcmusic.key` | Keys as Ab, Abm or Camelot 8A, how two keys relate, and the shift that matches one to another |
| `pcmusic.tempo` | How far a song is stretched to another tempo, allowing half and double time |
| `pcmusic.units` | Samples, seconds, analysis frames and decibels |
| `pcmusic.audio` | Audio files to float32 arrays and back |
| `pcmusic.stemfile` | NI stem files: each stream's name and colour, and the streams as arrays |
| `pcmusic.stems` | `StemSet`, a song as stems on disk with its metadata, folded to NI's four slots when written |
| `pcmusic.multitrack` | Folders of stems or whole multitracks as a `StemSet`, each file placed in its slot by its name, and the slots summed |
| `pcmusic.markers` | Source markers such as `(FN)` and `(RF AT)`, ranked by how clean the stems are. See [docs/markers.md](docs/markers.md) |
