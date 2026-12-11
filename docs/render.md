# Render
`pcmusic.render` plays MIDI through a stock sound bank to a float WAV: Apple's DLS synth on macOS, or FluidSynth with a General MIDI soundfont anywhere. A stock patch can stand in for a part that was itself a stock sound, as Housewife's lead turned out to be in Apple's bank.

| Function | What |
| --- | --- |
| `render(midi_path, out_path, engine, rate, tail, bank)` | A MIDI file to a WAV |
| `render_parts(parts, tempo, start)` | `Part`s straight to an array, its first frame at song beat `start` |

`engine` is `apple` or `fluidsynth`, Apple's by default on macOS. Both render the notes and then `tail` seconds, 1.8 by default, for releases to ring out, faster than real time.

| Engine | Needs | `bank` |
| --- | --- | --- |
| `apple` | macOS and `swiftc`, from `xcode-select --install` | A DLS file, Apple's GS bank by default |
| `fluidsynth` | FluidSynth | A soundfont, or `PCMUSIC_SOUNDFONT`, or one installed where they usually are |

pcmusic builds Apple's renderer from its Swift source the first time, which takes a few seconds, and keeps it in its cache folder: `PCMUSIC_CACHE`, or the platform's own. The two engines' instruments differ, so pick one and keep it for a project.
