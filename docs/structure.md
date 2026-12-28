# Structure
pcmusic predicts section boundaries and functional labels directly from a stem file's four stems using allin1's model in plain PyTorch, with no allin1, natten or madmom install. Spectrograms and postprocessing run in numpy alone; inference uses PyTorch from the `grid` extra (`pcmusic[grid]`).

## Models
`analyze(path)` reads a `.stem.mp4`'s drums, bass, other and vocals stems at 44.1 kHz, predicts labelled segments and returns `pcmusic.sections.Section` objects ready for `pcmusic.sections.to_cues`. `predict(stems)` accepts a dictionary of four 44.1 kHz arrays directly and returns raw `Segment` objects.

| Model | What |
| --- | --- |
| `harmonix-all` (default) | 8-fold ensemble averaging logits across `harmonix-fold0` through `harmonix-fold7` |
| `harmonix-fold0`..`harmonix-fold7` | Single fold, faster when an ensemble is not needed |

Checkpoints are downloaded from Hugging Face on first use and cached under `PCMUSIC_CACHE/allin1` (or the platform cache folder under `pcmusic/allin1`). Pass `cache=` to override the folder.

## Labels
`to_sections` maps Harmonix functional labels onto `pcmusic.sections` parts, dropping leading and trailing silence (`start`, `end`), edge slivers shorter than two seconds, and short non-intro lead-ins directly before an `intro`.

| Harmonix label | `pcmusic.sections` part |
| --- | --- |
| `intro` | Intro |
| `outro` | Outro |
| `verse` | Verse |
| `chorus` | Chorus |
| `bridge` | Bridge |
| `inst`, `solo`, `break` | Instrumental |
| `start`, `end` | Dropped |
