# MP4 tags
`pcmusic.mp4tags` writes the tags FFmpeg's MP4 muxer drops, BPM and key above all, and reads freeform tags back. It needs nothing beyond Python.

| Function | What |
| --- | --- |
| `write_tags(path, freeform, bpm, mean)` | Writes `tmpo` and freeform tags under `mean`, replacing any of the same name |
| `read_freeform(path, mean)` | Every freeform tag under `mean`, by name |

Freeform tags sit in `moov/udta/meta/ilst` as `----` atoms, each filed under a `mean` and a name. Under `com.apple.iTunes`, the default, `initialkey` and `BPM` are where TagLib, and so Mixxx and Traktor, read the key and an exact tempo. `tmpo` holds only a whole number, so write the exact tempo as a freeform `BPM` too. Serato's tags go under `com.serato.dj`.

The file is rewritten in place. It needs a `meta` box already, so write ordinary tags such as the title with FFmpeg first. A file with `moov` before `mdat`, as `-movflags +faststart` writes it, is refused, since growing `moov` would move the audio its offsets point to. Remux it without faststart.
