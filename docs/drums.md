# Drums
`pcmusic.drums` finds drum hits in audio, lane by lane, and places them on a beat grid. It needs numpy and scipy.

`split(drums, rate)` cuts a drum stem into lanes by band, kick below 150 Hz and snare above 1.5 kHz. Pass your own `lanes` for other bands. A multitrack's own kick or snare file is a cleaner lane than either band, so pass those in directly when you have them.

| Function | What |
| --- | --- |
| `hits(audio, rate, grid, start, end, lane)` | One lane's hits from beat `start` to `end` |
| `transcribe(lanes, rate, grid, start, end)` | Every lane's hits in time order |
| `apart(hits, other)` | The hits not landing on any of `other`'s |
| `feel(hits, step)` | A groove: the median offset from the grid at each step of the bar |
| `quantize(hits, step, groove)` | Hits moved onto the grid, then by a groove |
| `offset(hit, step)` | How far a hit sits from the grid, in beats |
| `shift(hits, beats)` | Hits moved, as from a source song's bars to a mashup's |
| `to_part(hits)` | A MIDI drum part on channel 10, each lane on its General MIDI note |

A `Hit` has its `lane`, the song `beat` where it starts, its `level` in dBFS and a `velocity`. A hit is a jump of 6 dB over the 40 ms before it, timed at the start of the jump, not the peak. Velocity is relative to the passage's loudest hit in that lane, 127 for the loudest and 40 for 30 dB under it, the `threshold` below which hits are dropped. Hits closer than 50 ms read as one, so a flam is one hit.

Pass the unfiltered stem as `timing` when the lanes were split from it. The low band loses a kick's click and starts up to 11 ms late without it.

A bright or distorted kick also sounds above 1.5 kHz and shows up in the snare lane. Use `apart` to drop the snare hits that land on a kick, at the cost of any snare that really does. A clap's second burst is part of the same hit and is not found separately.
