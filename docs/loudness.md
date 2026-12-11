# Loudness
`pcmusic.loudness` measures loudness as EBU R128 does, following ITU-R BS.1770-4, and reads the same as FFmpeg's ebur128 filter. It takes mono or stereo audio at any sample rate.

| Function | What |
| --- | --- |
| `integrated` | Gated loudness of the whole recording, in LUFS. Silence is -inf |
| `loudness_range` | The spread of short-term loudness from the 10th to the 95th percentile, in LU |
| `momentary`, `short_term` | Loudness over 400 ms or 3 s windows, every 100 ms |
| `true_peak` | The highest level between samples as well as on them, in dBTP |
| `sample_peak` | The highest sample, in dBFS |
| `measure` | All four as a `Loudness` |

`Loudness.gain(target, ceiling)` is the gain that plays a recording at a target loudness, -16 LUFS by default as Apple's Sound Check does. A boost stops where the true peak would reach the ceiling, so a quiet, dynamic recording stays a little under the target rather than clipping.
