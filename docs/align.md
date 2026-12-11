# Alignment
`pcmusic.align` lines audio up to the sample: two versions of one recording, a part against its mix, or a downbeat on a fixed sample. It needs numpy alone, and finds what bejeweled's grafting and assembling found before it.

| Function | What |
| --- | --- |
| `find_offset(reference, other, rate)` | How many samples `other` runs ahead, so `reference[t]` lines up with `other[t + offset]` |
| `candidate_offsets(reference, other, rate)` | Every offset another edit lines up at, as for an extended mix that repeats a section |
| `place(audio, offset, length)` | Audio on another timeline, its sample `offset` on the timeline's first, silent where it has nothing |
| `start_at(audio, rate, seconds, lead)` | Audio trimmed or padded so a moment, such as bar 1's downbeat, lands `lead` seconds in |
| `fit_gain(mix, part)` | The gain to subtract an aligned part from its mix at |
| `fit_levels(mix, parts, rate)` | The gain that brings each aligned part to the level it sits at in the mix |

`find_offset` wants one offset to hold for the whole recording. It refuses two recordings that do not line up, and two versions that drift apart, which are different edits or run at different speeds. Use `candidate_offsets` for different edits.

`candidate_offsets` finds a repeated chorus at each place it lines up, so a song with many repeats gives many offsets. Decide which holds where by scoring each stretch against them.

`fit_gain` reads low for a part from another master, or one that creeps a few samples over the song, since the waveforms stop matching. `fit_levels` compares power in bands instead, and holds for those.
