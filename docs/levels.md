# Levels
`pcmusic.levels` measures RMS level along the beat grid, and finds where a vocal stem is singing. It needs numpy alone. Levels are dB, and silence reads as -90 so a table holds only numbers.

## Energy map
`energy_map(stems, rate, grid, duration)` gives one row per bar and one column per stem, which is what an arrangement is planned from. Bars count from 1, and the pickup is bar 0.

| Field | What |
| --- | --- |
| `bars` | Each bar's number, from the bar playing at zero to the one playing at the end |
| `start` | Each bar's start in seconds, which can be negative for the pickup |
| `levels` | Each stem's RMS per bar, to a tenth of a dB |

`grid_levels` steps along the grid at any size in beats, a sixteenth for a close look at a splice, and `spans_db` measures between any times.

## Singing
`vocal_activity(vocals, rate)` gives `[start, end]` stretches where a vocal stem is singing: within 20 dB of its loud passages, joined across gaps under 0.6 s, and at least 0.3 s long. It needs a vocal stem, and a full mix will not do. The stretches agree closely with the word timings of Apple's lyrics, but ad-libs that lyrics leave out still count as singing.
