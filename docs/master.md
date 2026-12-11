# Master
`pcmusic.master` masters a mix through FFmpeg and gives back stems that sum to the master. It needs FFmpeg.

## Mastering
`master(audio, rate, settings, target, ceiling)` runs a glue compressor, then a true-peak limiter at 176.4 kHz, and returns the master with its `Loudness`. Pass `target` in LUFS and pcmusic turns the input up or down until the master lands within 0.1 LU of it, which takes a few passes of the chain. Pop sits near -10.2 and heavier material near -8.7.

The limiter holds -1.0 dBFS at its oversampled rate, but coming back down lets a few peaks through by a tenth or two of a dB. The master is turned down after to hold its true peak at `ceiling`, -1.0 dBTP by default, so a 320 kbps MP3 made from it does not clip.

| Setting | Default |
| --- | --- |
| `threshold`, `ratio` | -12 dB, 1.7 |
| `attack`, `release`, `knee` | 20 ms, 145 ms, 6 dB |
| `level_in`, `level_out`, `limit` | 1.18, 0.89, 0.89 |
| `limiter_attack`, `limiter_release` | 5 ms, 58 ms |
| `oversample` | 176400 |

`filters(settings, rate)` is the FFmpeg filter string, to run the chain elsewhere.

## Stems
`lock_stems(stems, mastered, rate)` returns the stems moved by the chain's latency and carrying its gain moment to moment, so they sum to the master rather than to the mix before it. The latency is read from the five seconds where the drums are loudest, or pass `window` in seconds. A stem that peaks near full scale is soft clipped there.

The report says how well it worked: `lag_samples` and `lag_ms`, `nominal_db` for the master's gain over the mix, and `stem_sum_lufs` against `master_lufs` with their `difference`. Expect a difference within 0.1 LU and a `remaining_lag` of 0. The locked stems carry the limiter's gain but not its peak control, so their sum can peak over the ceiling where the master does not.
