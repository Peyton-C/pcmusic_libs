# Sections
pcmusic turns the parts lyrics label into section cues: a label, a start and a colour for each section of the song. They come from Apple's labels, which are timed to the word and can be trusted, but cover only what is sung.

## Cues
`to_cues(sections_of(lyrics), grid, duration)` gives one cue per section.

| Rule | What |
| --- | --- |
| Blocks | Apple splits a section into blocks of a few lines. Blocks in a row with one label are one cue, or with `phrases=True` a cue each, lettered: Verse 1a, Verse 1b |
| Numbering | A part that comes back is numbered: Chorus 1, Chorus 2 |
| Bar lines | With a grid, each cue moves to the nearest bar line, since a sung part often starts on a pickup |
| Intro | With a grid, an Intro is added when more than a bar plays before anything is sung |
| Labels | A part pcmusic does not know is a `Section`. `is_section_label` recognises every label it gives, so a cue it made can be found and replaced |
| Colours | Mixxx's default hotcue colours, so section cues look like ones set by hand |

`fit_cues` keeps a song to a format's number of cues, dropping build-ups such as Pre-Chorus first and intros, choruses and outros last.

## Tag
`sections_tag` writes bejeweled's sections tag, version 1, and `from_sections_tag` reads it back.

| Field | What |
| --- | --- |
| `version` | 1 |
| `on_grid` | Whether the starts were moved to bar lines |
| `sections` | Each section's `label`, Apple's `part`, `start`, `end` and `color`. Each ends where the next starts, and the last at the end of the file |
