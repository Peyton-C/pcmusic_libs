# Transcribe
`pcmusic.transcribe` reads notes from audio along a beat grid. It needs numpy.

`notes(audio, rate, grid, start, end)` reads the passage from beat `start` to `end` a step at a time, a sixteenth by default. Each step's strongest semitones are its notes, and a pitch held over several steps is one note. It returns `Note`s, ready for `pcmusic.midi`.

| Argument | What |
| --- | --- |
| `low`, `high` | The MIDI notes to look between. Keep to the part's own range, since a wider one lets in other parts and harmonics |
| `voices` | How many notes a step may hold, 1 for a lead or a bass line |
| `before` | How many beats earlier the same music plays without the part, to subtract |
| `reference` | Or audio on the same timeline holding the music without the part |
| `period` | How often the part repeats within the passage, in beats, to read every repeat averaged |
| `threshold` | How far under the passage's loudest note a note still counts, -30 dB by default |
| `reattack` | How far a held pitch's level must jump between steps to count as struck again, 9 dB by default, or None for never |
| `tune` | The recording's tuning in semitones, as `harmony.tuning` finds it |

In a full mix, other parts outvote a quiet one. Subtracting a repeat without the part is what makes a lead readable: Housewife's second chorus less its first, 32 beats earlier. Even then, expect a draft rather than a finished part. On Housewife it found the hook's notes with their onsets up to a sixteenth late, missed one short note, and wrote a pitch bend as the notes it passes through. Listen, then fix the notes by hand.

Two notes of one pitch back to back at a steady level read as one note. Velocities are relative to the passage, not to the original performance.
