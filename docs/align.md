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
| `gcc_phat_delay(reference, other, rate)` | Sub-sample delay and peak-to-sidelobe ratio via band-limited regularized GCC-PHAT |
| `track_alignment(reference, other, rate)` | Local 2 s GCC-PHAT delay tracking, discontinuity splitting, piecewise-affine warping and coherence gating |
| `alignment_coherence(reference, aligned, rate)` | Absolute spectral coherence and global-vs-2 s coherence ratio over 1 to 7 kHz |
| `warp_segment(audio, start, end, segment)` | Resample audio onto `[start, end)` with a segment's affine delay model using Kaiser-windowed sinc |
| `warp_audio(audio, length, segments)` | Warp audio across a list of piecewise-affine segments |

`find_offset` wants one offset to hold for the whole recording. It refuses two recordings that do not line up, and two versions that drift apart, which are different edits or run at different speeds. Use `candidate_offsets` for different edits, or `track_alignment` when clock drift or mid-track jumps need piecewise-affine warping.

`track_alignment` returns `(alignment, warped)` without raising when audio fails to line up. Check `alignment.coherent`, which requires absolute coherence of at least 0.32 and a global-vs-2 s coherence ratio of at least 0.90, and `alignment.coverage`, which gives the fraction of active candidate time inside coherent segments. Unlocked segments leave `offset_samples`, `offset_ms` and `drift_ppm` as `None`.

`candidate_offsets` finds a repeated chorus at each place it lines up, so a song with many repeats gives many offsets. Decide which holds where by scoring each stretch against them.

`fit_gain` reads low for a part from another master, or one that creeps a few samples over the song, since the waveforms stop matching. `fit_levels` compares power in bands instead, and holds for those.
