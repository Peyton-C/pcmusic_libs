# DSP
`pcmusic.dsp` holds the building blocks a mix is made from, on mono or `(frames, channels)` float arrays at any rate. It needs numpy and SciPy. The defaults are the ones the mashup builds settled on.

| Function | What |
| --- | --- |
| `highpass`, `lowpass`, `bandpass` | Butterworth filters, zero-phase |
| `bell`, `shelf` | Peaking and shelving EQ from the RBJ cookbook |
| `sweep` | A low pass whose cutoff glides from one frequency to another across the audio |
| `db_gain` | Gain in dB |
| `fade` | Raised-cosine fades, 15 ms in and 25 ms out by default |
| `curve` | A gain per sample from keyframes, joined by cosine ramps |
| `envelope` | A level follower, 25 ms attack and 185 ms release |
| `compress` | A soft-knee compressor on peak level, or on RMS with `detection="rms"`, keyed from another signal if `key` is given |
| `soft_clip` | Leaves samples under 0.90 alone and bends the rest toward 0.95 |
| `saturate` | tanh saturation |
| `mid_side`, `left_right`, `width` | Mid and side apart and back, and the two scaled |
| `impulse`, `reverb` | A seeded noise reverb, `ROOM` or `HALL`, returning the wet signal alone |

The Butterworth filters are zero-phase, so a filtered band lines up with its source and subtracting it leaves the rest. Each one reads the whole signal, so they suit a render, not a live stream. The EQ and `sweep` are ordinary causal filters.

On a vocal, peak detection takes about 3 dB more than RMS at the same settings. RMS lands within a dB of FFmpeg's `acompressor`, which reads RMS too but runs its attack and release four times faster than their values say.

`reverb` is seeded, so the same call gives the same tail every time. The impulse has unit energy, so the send level alone sets how loud the wet signal is.
