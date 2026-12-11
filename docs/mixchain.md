# Mix chain
`pcmusic.mixchain` is the chain a mashup is mixed through, as one function. Buses go in and NI's four stems come out, and the stems sum exactly to the mix that goes to the master.

| Bus | What happens to it | Lands in |
| --- | --- | --- |
| Drums | High pass at 28 Hz | Drums |
| Bass | High pass at 28 Hz, and under 110 Hz ducks 3 dB under the kick | Bass |
| Other | High pass at 90 Hz, and the mid ducks 4.5 dB from 1.3 to 3.8 kHz while the vocal sings | Other |
| Vocals | High pass at 95 Hz, presence and harshness EQ, de-essing, compression on RMS, and a short room | Vocals |
| Backing | Widened, then mixed into the vocal bus | Vocals |
| Vocal Throws | A hall | Vocals |
| Other Throws | A hall | Other |
| Drum Throws | A hall, for hits that ring out | Drums |

Pass stereo arrays by bus name to `chain(buses, rate, settings)`, leaving out any you do not have. Every value above is a field of `Settings`, so a project keeps its own preset and passes it in. `premaster(stems)` is their sum. The vocal compressor has no makeup unless `vocal_makeup` sets one in dB.

`curve` is a gain per sample on every stem, the section volume curve. The vocal follows it at an exponent of 0.6, so a quieter section turns the vocal down less than the beat under it. `vocal_curve` is a gain on the vocal alone, and its room follows it.
