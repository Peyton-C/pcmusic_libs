# pcmusic_libs
Various shared libraries used across my music related projects

## Install
From a sibling project managed with uv:

```
uv add --editable ../pcmusic_libs
```

pcmusic needs Python 3.11 or newer and numpy. Tests run with `uv run pytest`.

## Modules
| Module | What |
| --- | --- |
| `pcmusic.grid` | Beat grids: seconds to beats and bars and back, across tempo changes. Bars count from 1, and beat 0 is the first downbeat |
| `pcmusic.key` | Keys as Ab, Abm or Camelot 8A, how two keys relate, and the shift that matches one to another |
| `pcmusic.tempo` | How far a song is stretched to another tempo, allowing half and double time |
| `pcmusic.units` | Samples, seconds, analysis frames and decibels |
