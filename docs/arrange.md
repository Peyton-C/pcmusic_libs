# Arrange
`pcmusic.arrange` places bars of songs' stems onto a mashup's grid and renders them as buses for `pcmusic.mixchain`. It needs numpy, and rubberband for a source at another tempo or key.

An `Arrangement` takes the mashup's `Grid`, a sample rate and its sources by name. A `Source` is a song's stems as arrays, the shape `stemfile.read_stems` and `multitrack.sum_slots` return, on its own grid, with an optional shift in `semitones`.

| Method | What |
| --- | --- |
| `place(bus, source, stem, at, start, bars)` | `bars` bars of a stem from its bar `start`, at mashup bar `at` |
| `loop(bus, source, stem, at, start, bars, repeats)` | The same bars placed back to back |
| `window(buses, start, end, gain_db)` | A gain on buses between two mashup bars, to duck or gate them |
| `at(bar)` | The placements sounding at a mashup bar |
| `curve(keyframes)` | A section curve from (bar, dB) keyframes, for `mixchain.chain` |
| `render()` | Each bus as an array, the mashup's length |

Bars count from 1 on both sides and may be fractional, so bar 2.75 is the last beat of bar 2. A placement has 10 ms and 15 ms raised-cosine fades by default, and takes a `gain_db` and an `effect`, a function of the cut audio and the rate, applied before the fades. Name the buses as `mixchain.chain` does: Drums, Bass, Other, Vocals, Backing, Vocal Throws, Other Throws and Drum Throws.

A source on the mashup's tempo is cut sample for sample. One on another tempo or key goes through rubberband a placement at a time, stretched to fill exactly the bars it is given. Pass `cache` to keep those results.

Events render in the order you give them. A window changes only what was placed on its buses before it, so a hit placed after a gate plays through the gate.
