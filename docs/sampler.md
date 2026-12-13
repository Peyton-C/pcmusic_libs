# Sampler
`pcmusic.sampler` cuts one-shots from a song's stems and plays hits or notes with them along a grid, so a stomp or a stab from one song can be played to another's beat. It needs numpy and SciPy, and rubberband to shift a pitched shot without changing its length.

| Function | What |
| --- | --- |
| `cut(audio, rate, at, length, pitch)` | A `Shot`, `length` seconds from `at`, with a 1 ms fade in and 28 ms out |
| `find(audio, rate, grid, start, end, others, longest)` | The places in a stem to cut from, best first |
| `harvest(audio, rate, grid, hits, lane, others)` | An `Instrument` cut from a stem at its hits |
| `play(instruments, events, grid, rate, start, end)` | Hits or notes played to an array, its first frame at song beat `start` |

`find` returns a `Found` for each sound worth cutting, up to `count` of them, leaving out repeats of one already found. `at` is the start of its attack and `length` runs to the next onset, or `longest`.

| Field | What |
| --- | --- |
| `level` | Its peak in dBFS |
| `clear` | How many dB the stem is over `others`, the song's other stems summed. A separated stem bleeds where they play, so higher is cleaner |
| `bands` | How much of its energy is under 150 Hz, in the middle and over 2.5 kHz, in dB of the whole. A kick is nearly all low, a hat nearly all high, and a snare has more of both the others than a kick |
| `pitch` | The MIDI note it holds, if any, fractional. A chord may read as none, or as a note under it |

`harvest` takes hits from `pcmusic.drums`. Each cut runs to the next hit of any lane, half a second at most, and keeps only the hits nothing else starts on. It sorts those by level into `layers` and keeps the longest `robins` of each. Cut from the unfiltered stem or a multitrack's file, not a band lane, which has lost the rest of the sound.

An `Instrument` picks a shot by velocity: 127 plays at its loudest shot's level, 40 plays 30 dB under it, and shots of one level take turns. Give `pitch` to a pitched shot such as an 808. A fractional pitch tunes a shot that sits between notes. A note then plays from the nearest pitch, shifted up to 2 semitones through rubberband. Pass `resample=True` to the `Instrument` to play the shot faster or slower instead, as a hardware sampler does, up to 24 semitones, with higher notes shorter. A note further away raises `ValueError`. Unpitched shots play any note as it is.

`play` takes one `Instrument` or a dict keyed by lane, and `drums.Hit`s or `midi.Note`s. A hit chokes the last one in its lane, as a drum machine does, unless you pass `choke=False`. A note is cut off at its end. `gains` in dB and `pans` from -1 to 1 hold one value an event. Panning turns the far side down and leaves the near one.

A shot keeps its own decay, so a long kick played in a fast roll stays loud into the next hit where the song's own kick died away. For rolls, harvest with a smaller `longest`, or cut a shorter shot.
