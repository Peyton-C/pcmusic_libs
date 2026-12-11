# Mixxx
`pcmusic.mixxx` reads Mixxx's library and writes beat grids and section cues into it. It needs numpy. Mixxx takes a grid from a file's tags only when it first imports the file, so a track already in the library gets its grid here instead.

## Finding the library
`find_database(path)` takes `mixxxdb.sqlite` or the folder holding it, and without one looks where each kind of Mixxx build keeps it, the Mac App Store sandbox first. Reading the sandbox needs Full Disk Access for whatever app runs the reading.

## Reading
`Library(database).playlist(name)` gives a playlist's tracks in its own order, missing files included, each with its title, artist, length, tempo, `grid` and `first_sound`, where Mixxx's analyser found the sound start.

| Function | What |
| --- | --- |
| `read_grid(version, blob, rate)` | A steady grid as (bpm, first beat in seconds), or None |
| `read_beats(version, blob, rate, duration)` | Every beat time, for a steady grid or one with tempo changes |
| `same_beats(a, b)` | Whether two lists of beat times are the same grid where both run |

The beats column is a BeatGrid, a tempo and a first beat, or a BeatMap, every beat listed, for a grid with tempo changes. A BeatGrid's first beat is wherever the analyser started, which need not be a downbeat, so placing bar 1 is the caller's.

## Writing
Open the library with `backup_dir` to write. `write(path, grid, duration, cues)` sets the track's grid and locks its BPM, and puts section cues on hotcues 9 to 32, leaving 1 to 8, the ones skins and controllers show, to cues set by hand.

| Rule | Why |
| --- | --- |
| Nothing is written while Mixxx is open | It keeps tracks in memory and writes its own over them |
| The database is copied into `backup_dir` before the first write | So the library before pcmusic touched it is always there |
| A locked grid is kept, unless `replace_grid` or it is one of `ours` | A lock means someone wanted that grid. Pass the beat times of grids you wrote to the file as `ours`, since Mixxx locks a grid it imported |
| Other cues on 9 to 32 keep all section cues out, unless `replace_cues` | They are someone's |
| A file not in the library is left alone | Its tags reach Mixxx when it is imported |

A grid at one tempo is written as a BeatGrid and one with changes as a BeatMap.
