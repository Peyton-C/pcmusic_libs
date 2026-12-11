# Serato
`pcmusic.serato` reads and writes Serato's BeatGrid and Markers2 tags, the base64 payloads Serato keeps in an MP4's freeform atoms under `com.serato.dj`. Mixxx reads both when it first imports a file, which makes them the way to give Mixxx a grid and cues without touching its database. Write them with `pcmusic.mp4tags`.

| Function | What |
| --- | --- |
| `grid_tag(grid)`, `read_grid(text)` | A pcmusic `Grid` to a BeatGrid tag and back |
| `beatgrid(markers, bpm)`, `read_beatgrid(text)` | The same from Serato's own markers: (time, beats until the next), the last with None and the tempo |
| `markers2(cues, bpm_lock, existing)`, `read_markers2(text)` | Hotcues and the BPM lock |
| `entries_of(text)` | Every raw entry in a Markers2 tag |

A BeatGrid holds a marker wherever the tempo moves, each saying how many beats run until the next. Positions and the tempo are 32-bit floats, which drift a few microseconds over a song. Markers start at or after zero, so `grid_tag` starts a steady grid that begins before the recording at its first bar line in it. A grid with tempo changes has to start inside the recording.

`read_grid` takes the first marker as beat 0. pcmusic and bejeweled start a grid on a downbeat, but a grid set in Serato may start on any beat, so bar numbers from one need checking.

Markers2 holds hotcues 1 to 8 as `Cue`s, index 0 to 7, since Mixxx imports no more. Pass the tag a file already has as `existing` and everything else in it stays as it was: loops, the track colour, and its cues unless `cues` is given. Set the BPM lock with a grid, or Mixxx may analyse the track again over it.
