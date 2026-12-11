# Harmony
`pcmusic.harmony` finds a song's key from its audio, and checks how much of a part sits in a key at each pitch shift. It needs numpy alone.

## Key
`detect_key` folds a long STFT into 12 pitch classes after correcting for tuning, then picks the major or minor key whose scale fits best. Pass the stems without drums summed where there are stems, since drums blur the profile.

Expect about seven keys in ten exactly right. Most misses are the relative key, so a `KeyEstimate` carries the `ranking` of all 24 keys and the `margin` to the runner-up. Under about 0.05, check the runner-up before relying on the key. A key tag from a reliable source, such as a game's own metadata, beats detection.

## Parts in a key
`pitch` follows a single voice by YIN and `pitch_classes` counts its notes. `in_scale` gives, for each shift from -3 to +3 semitones, the share of those notes that land in a key's scale.

| Function | What |
| --- | --- |
| `tuning` | How far the music sits from A440, in semitones |
| `chroma` | Pitch-class energy per frame, C first |
| `estimate_key`, `detect_key` | The key from a profile, chroma or audio |
| `pitch` | A voice's fundamental every 256 samples, NaN where it is silent or unpitched |
| `pitch_classes` | The share of pitched moments on each pitch class |
| `scale`, `in_scale` | A key's scale, and how much of a part sits in it at each shift |

A sung vocal already in the key scores highest at no shift. A rapped vocal scores about the same at every shift, since rapping has no steady pitch, so read a flat table as no answer rather than a choice of shift.
