# pcmusic_libs
Various shared libraries used across my music related projects

## Install
With uv:

```sh
uv add "pcmusic @ git+https://github.com/Peyton-C/pcmusic_libs"
```

For local co-development from a sibling checkout, use `uv add --editable ../pcmusic_libs`.

pcmusic needs Python 3.11 or newer, numpy and SciPy. Reading and writing audio needs FFmpeg on your PATH, or set `PCMUSIC_FFMPEG` to its path. Stretching needs rubberband on your PATH (`brew install rubberband` on macOS, `apt install rubberband-cli` on Debian/Ubuntu), or set `PCMUSIC_RUBBERBAND`. Rendering MIDI needs `swiftc` on macOS or FluidSynth. Tests run with `uv run pytest`, and the audio tests skip without FFmpeg or rubberband.

Both beat trackers bring torch. Add the extra for the one you use.

| Tracker | Install |
| --- | --- |
| Beat This (default) | `uv add "pcmusic[grid] @ git+https://github.com/Peyton-C/pcmusic_libs"` |
| PhaseIt (Python 3.12 only) | `uv add "pcmusic[phaseit] @ git+https://github.com/Peyton-C/pcmusic_libs"` |

## Modules
| Module | What |
| --- | --- |
| `pcmusic.grid` | Beat grids: seconds to beats and bars and back, across tempo changes. Bars count from 1, and beat 0 is the first downbeat. See [docs/grid.md](docs/grid.md) |
| `pcmusic.gridfit` | Fitting a grid to tracked beats, with tempo changes and drift, in numpy alone |
| `pcmusic.tracking` | Beats, downbeats and a fitted grid from Beat This or PhaseIt. See [docs/grid.md](docs/grid.md#tracking) |
| `pcmusic.analysis` | The analysis JSON other languages read, and `analyze`, which makes one from a file. See [docs/analysis.md](docs/analysis.md) |
| `pcmusic.harmony` | A song's key from its audio, and how much of a part sits in a key at each shift. See [docs/harmony.md](docs/harmony.md) |
| `pcmusic.loudness` | EBU R128 loudness, loudness range and true peak. See [docs/loudness.md](docs/loudness.md) |
| `pcmusic.levels` | The energy map, one row per bar and one column per stem, and where a vocal stem is singing. See [docs/levels.md](docs/levels.md) |
| `pcmusic.align` | Lining up two versions of a recording, a part against its mix, or a downbeat on a sample. See [docs/align.md](docs/align.md) |
| `pcmusic.dsp` | Filters, EQ, fades, gain curves, compression, clipping, mid/side and reverb. See [docs/dsp.md](docs/dsp.md) |
| `pcmusic.stretch` | Time-stretching and pitch-shifting through rubberband, with a cache. See [docs/stretch.md](docs/stretch.md) |
| `pcmusic.arrange` | Bars of songs' stems placed on a mashup's grid, with gain windows, rendered as buses. See [docs/arrange.md](docs/arrange.md) |
| `pcmusic.mixchain` | The mashup mix chain: buses in, four stems out that sum to the mix. See [docs/mixchain.md](docs/mixchain.md) |
| `pcmusic.master` | The master chain to a loudness target, and stems locked to the master. See [docs/master.md](docs/master.md) |
| `pcmusic.qa` | Checks on a render: loudness, grid lock, weak joins, dead air, empty beds and listening chunks. See [docs/qa.md](docs/qa.md) |
| `pcmusic.provenance` | Stem separation detection across standalone stems, loose or muxed pairs and `.stem.mp4` sets. See [docs/provenance.md](docs/provenance.md) |
| `pcmusic.lyrics` | Timed lyrics in one model, from Apple's TTML and to each format they are stored in. See [docs/lyrics.md](docs/lyrics.md) |
| `pcmusic.sections` | Section cues from the parts lyrics label, moved to bar lines. See [docs/sections.md](docs/sections.md) |
| `pcmusic.structure` | Audio-based song structure analysis from four stems with allin1 in plain PyTorch. Needs the `grid` extra. See [docs/structure.md](docs/structure.md) |
| `pcmusic.catalog` | A stem collection's files grouped into songs, each song's copies ranked cleanest first. See [docs/catalog.md](docs/catalog.md) |
| `pcmusic.pairs` | Pairs of songs whose keys and tempos fit, ranked, for mashups. See [docs/pairs.md](docs/pairs.md) |
| `pcmusic.mp4tags` | The MP4 tags FFmpeg drops, BPM and key, and freeform tags such as Serato's. See [docs/mp4tags.md](docs/mp4tags.md) |
| `pcmusic.serato` | Serato's beat grid and hotcue tags, which Mixxx imports. See [docs/serato.md](docs/serato.md) |
| `pcmusic.mixxx` | Mixxx's library: playlists and grids read, grids and section cues written. See [docs/mixxx.md](docs/mixxx.md) |
| `pcmusic.midi` | Notes and standard MIDI files, with tempo maps from a beat grid. See [docs/midi.md](docs/midi.md) |
| `pcmusic.transcribe` | Notes read from audio a grid step at a time, a lead or a bass line or chords. See [docs/transcribe.md](docs/transcribe.md) |
| `pcmusic.render` | MIDI to audio through Apple's DLS synth or FluidSynth. See [docs/render.md](docs/render.md) |
| `pcmusic.drums` | Drum hits by lane, kick and snare split by band, with grooves and MIDI drum parts. See [docs/drums.md](docs/drums.md) |
| `pcmusic.sampler` | One-shots cut from a song's stems, and hits or notes played with them on a grid. See [docs/sampler.md](docs/sampler.md) |
| `pcmusic.key` | Keys as Ab, Abm or Camelot 8A, how two keys relate, and the shift that matches one to another |
| `pcmusic.tempo` | How far a song is stretched to another tempo, allowing half and double time |
| `pcmusic.units` | Samples, seconds, analysis frames and decibels |
| `pcmusic.audio` | Audio files to float32 arrays and back |
| `pcmusic.stemfile` | NI stem files: each stream's name and colour, and the streams as arrays |
| `pcmusic.stems` | `StemSet`, a song as stems on disk with its metadata, folded to NI's four slots when written |
| `pcmusic.multitrack` | Folders of stems or whole multitracks as a `StemSet`, each file placed in its slot by its name, and the slots summed |
| `pcmusic.markers` | Source markers such as `(FN)` and `(RF AT)`, ranked by how clean the stems are. See [docs/markers.md](docs/markers.md) |
