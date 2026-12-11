# Pairs
`pcmusic.pairs` finds pairs of songs from a catalog that could be mashed up together, and ranks them. It needs nothing beyond the catalog.

`pairs(songs_a, songs_b)` pairs each song in one list with each in the other, or within one list when there is no second. A pair fits when:

| Test | Default |
| --- | --- |
| Tempo | Within 2.2 BPM, or within 3.0 at half or double time |
| Key | The same key or its relative, with no shift |
| Artist | Not the same first artist |

Pass `max_shift` to also pair keys one song could be shifted to, in semitones, `relative=False` for the same key alone, and `tolerance` and `half_double` to change the tempo test. A song with no tempo or key tag is left out.

Each `Pair` says how the two fit: `relation` (same or relative), `shift` (the semitones that move b to sit with a), `factor` (b's tempo is compared at 1, 0.5 or 2 times) and `bpm_apart`. Pairs come best first by `score`, which adds up cleaner stems, keys that already agree, and tempos that already meet. Stems count the most, so two official sets a BPM apart outrank two separations at the same tempo.

`spread(found, per_song)` keeps each song to a few pairs, so a list shows range rather than one song against everything in its key.

Which tempo a pair meets at, and which song moves, is left to the caller. `pcmusic.tempo` and `pcmusic.key` say how far each would go.
