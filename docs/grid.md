# Beat grids
A grid maps recording seconds to song beats and bars and back. pcmusic fits one to the beats Beat This or PhaseIt hears, finds tempo changes, and follows the music where a band or a tracker drifts from one tempo. The fitting is Red Wine Supernova's, which bejeweled shares, and gives the grids it gave there.

## Counting
Beat 0 is the first downbeat and starts bar 1. The pickup before it is bar 0, and both beats and bars may be fractional. Lengths and shifts in bars are unaffected. A project that counts from 0 converts at its own edge.

## Modules
| Module | Needs | What |
| --- | --- | --- |
| `pcmusic.grid` | numpy | `Grid`, the conversions, Serato-style beat markers, and the dict the analysis JSON holds |
| `pcmusic.gridfit` | numpy | Fitting a grid to tracked beats, tempo changes, drift, and doubling or halving a grid |
| `pcmusic.tracking` | the `grid` or `phaseit` extra | `track` for beat and downbeat times in seconds, `analyze` for a file's fitted grid |

## Tracking
Pass `model=` to `tracking.track(samples, rate)`, `tracking.analyze(path)` or `analysis.analyze(path)`. Both trackers bring torch. If you have beat times already, leave both extras out.

| Model | Install | Audio |
| --- | --- | --- |
| `"beat-this"` (default) | `pcmusic[grid]` | The mix and, on a stem file with vocals, the instrumental |
| `"phaseit"` | `pcmusic[phaseit]` on Python 3.12 | The mix alone |

With Beat This, pcmusic keeps the grid that fits its own beats better. The mix wins a tie or a disagreement on the count. Pass `bpm=` to either analyzer to keep one tempo and track only the mix.

## PhaseIt
pcmusic downloads [PhaseIt v1](https://huggingface.co/alluja/PhaseIt) on first use and caches it in `phaseit-v1` under `PCMUSIC_CACHE` or torch's checkpoints folder.

Pass these options with `model="phaseit"` to `track` or either analyzer. `track` returns the decoded times. Both analyzers fit a grid to those times.

| Option | What |
| --- | --- |
| `decoder="auto"` (default) | PhaseIt can change tempo between segments. It sometimes misses a beat at a join. |
| `decoder="constant"` | PhaseIt estimates one tempo for the whole recording. pcmusic keeps the grid at one tempo, with no drift or changes. A supplied BPM takes precedence. |
| `repair_gaps=True` (experimental, auto only) | pcmusic inserts a beat at the midpoint of a gap near a join. It leaves existing beats and downbeat labels untouched. |

Repair requires a segment boundary within 60 ms of the midpoint. The gap must span more than 1.9 and less than 2.1 times the median of the three intervals on either side. All six must differ from that median by less than 6%. Repair can fill an intentional pause.

## The grid
A grid holds pieces, each at one tempo from its time and beat until the next, which is how Serato and Mixxx store one too. A plain grid is one piece: a BPM and `beat_zero`, the time of beat 0.

A tempo change is `{"time", "bpm"}`, with `"bar": true` when it starts a bar. It gives the time of the first beat at the new tempo, and beats count on across it, so a bar keeps its number when a change is added later in the song. A change lands on the old grid's nearest beat, or nearest bar line when it starts a bar, and the beat before it stretches to meet it.

Markers replace the pieces with ones that follow the music: `[time, beat]` pairs moving forward in time and in whole beats, each piece running at the tempo that reaches the next, and the last at the tempo before it. A grid with markers keeps its BPM, changes and bar numbers, so `varies` is the only sign it moves.

## Fitting
`gridfit.fit(beats, downbeats, duration)` returns a `Fit`, in five steps.

| Step | What |
| --- | --- |
| Tempo | One tempo and phase from medians weighted by time, so a stretch where the tracker loses the pulse does not outvote the song |
| Bar | The beat of the bar most tracked downbeats agree on, and the bar length they space out |
| Changes | Each passage off the grid that holds a steady tempo of its own, two percent or more from the last, up to eight |
| Following | Markers where the tracked beats sit more than 25 ms off the fitted grid, smoothed over 16 beats |
| Bar 1 | Moved to the first tracked downbeat where following reaches back past the fitted grid's |

A `Fit` holds the grid, the `model` it followed from, the tracked beats, whether beat 0 is a downbeat the tracker heard, `off_grid` ranges the grid still misses, and `drift` stretches where it moves more than 1.5% from the fitted tempo.

Pass a BPM with `automatic=False` to keep it. The grid then neither changes tempo nor follows.

`gridfit.rescale` doubles or halves a grid with its downbeats kept. Beat This counts half-time hip-hop at its slow pulse, where a DJ counts double.

## Fixtures
`tests/fixtures/grids` holds tracked beats from real songs and the grid each must give, as JSON. A port of the fitting to another language checks against the same files.

| Field | What |
| --- | --- |
| `beats`, `downbeats` | Seconds, as Beat This or PhaseIt heard them |
| `duration` | The recording's length in seconds |
| `expected` | `bpm`, `beat_zero`, `beats_per_bar`, `tempo_changes`, `markers`, `downbeat_found`, `off_grid` and `drift` |
