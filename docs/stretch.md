# Stretch
`pcmusic.stretch` time-stretches and pitch-shifts through the rubberband command-line tool. Put `rubberband` on your PATH (`brew install rubberband` on macOS, `apt install rubberband-cli` on Debian/Ubuntu), or set `PCMUSIC_RUBBERBAND` to it. It also needs FFmpeg.

| Function | What |
| --- | --- |
| `stretch(samples, rate, ratio, semitones, formant, cache)` | Audio `ratio` times as long and `semitones` higher |
| `to_tempo(samples, rate, source_bpm, target_bpm)` | Audio at one tempo played at another |
| `resample(samples, semitones)` | Audio shifted by playing it faster or slower, without rubberband. Fade its ends first |

rubberband runs its R3 engine with centre focus. Pass `formant=True` for vocals, so a shifted voice keeps its character. The result is exactly `round(len * ratio)` frames, and its level is the input's, since pcmusic scales peaks down before rubberband and back after.

Pass a folder as `cache` to keep each result, keyed by the audio, the settings and rubberband's version. The same call reads it back without running rubberband, and upgrading rubberband starts the cache afresh. A ratio of 1 with no shift returns a copy without needing rubberband at all.

Deciding the tempo two songs meet at is the caller's. `pcmusic.tempo` says how far each would stretch.
