# MIDI
`pcmusic.midi` holds notes and writes and reads standard MIDI files. It needs nothing beyond Python.

## Notes
A `Note` has a `start` and `length` in beats, a `pitch` as a MIDI number with C4 at 60, and a `velocity`. Beats are song beats, beat 0 the first downbeat, as everywhere in pcmusic. A `Part` is one track of notes on one `channel`, with its General MIDI `program`, and any `controls` (beat, controller, value) and `bends` (beat, -8192 to 8191).

| Function | What |
| --- | --- |
| `note_number("F#5")`, `note_name(78)` | Note names to numbers and back |
| `transpose(notes, semitones)` | Every note moved |
| `snap_to_key(notes, key)` | Notes outside a key's scale moved to the nearest in it, down where two are as near |
| `quantize(notes, step)` | Starts and ends moved to the nearest step, a sixteenth by default |

## Files
`write(path, parts, tempo, start, end)` writes a format 1 file at 480 ticks a beat: a tempo track, then one track per part. Pass a `Grid` as `tempo` and its changes become tempo events, so the file plays in time with the recording. Its first tick is song beat `start`, and notes before it are left out. Pass `end` to hold every track open past the last note, so a renderer lets it ring.

`read(path)` gives back the parts that have notes, with their programs, controllers and bends, and the tempo map as (beat, BPM). Its beats count from the file's first tick, and `seconds(beat)` converts through the tempo map.
