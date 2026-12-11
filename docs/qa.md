# QA
`pcmusic.qa` checks a render and flags what a listener should check. It measures and leaves the fixing to the caller. It needs numpy and SciPy, and the listening chunks need FFmpeg.

| Function | What |
| --- | --- |
| `loudness_report(master, rate, stems)` | Loudness, range and true peak of the master and the stem sum, each with `peak_over` above -1.0 dBTP |
| `grid_lock(audio, rate, grid, duration)` | How far each bar's downbeat hit sits from its bar line in ms, the median and the spread, and the tempo over every eight bars |
| `grid_jumps(lock)` | The bars of a `grid_lock` report whose hit departs from the four found bars either side by more than 20 ms |
| `weak_joins(audio, rate, grid, joins)` | Each join's downbeat attack against the three downbeats either side, `weak` where it is 4 dB under |
| `dead_air(audio, rate)` | Stretches of at least 0.5 s under -50 dBFS |
| `empty_beds(table)` | Bars of an energy map where the vocal sings over no drums |
| `listening_chunks(path, out_dir)` | The render as AAC files of about 55 s, to hear in turn |
| `clip(path, out, start, end)` | One stretch as AAC, such as around a fix |

`grid_lock` times where a hit starts, not its peak, since a grid on peaks lands tens of ms late and cuts the attack of the first downbeat after a splice. A bar with no clear hit within 60 ms of its line is `None`, which is expected in a breakdown. A positive median means the music runs behind the grid. Each section holds its own steady offset, set by where its kick's attack starts, so check a section's bars against each other with `grid_jumps` rather than against a fixed limit.

`weak_joins` takes the bars where sections were spliced. It also flags a downbeat that is quiet on purpose, as at a drop into a breakdown, so read a flag as something to hear.
