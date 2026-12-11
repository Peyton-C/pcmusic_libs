# Lyrics
pcmusic reads timed lyrics into one model, and writes the model out to each format a project stores them in. A new source or storage format converts to and from the model, never to another format directly.

pcmusic's own JSON is the complete copy. A storage format that holds less is written from the model and never replaces it, so keep the JSON wherever you keep a smaller copy.

Lyrics are licensed text. Keep files with them in your own library, and use made-up lines in tests.

## Formats
| Format | Read | Write | Holds |
| --- | --- | --- | --- |
| pcmusic JSON | `read`, `from_dict` | `write`, `to_dict` | Everything |
| Apple TTML | `from_ttml` | | Everything but translations and songwriters, which pcmusic leaves out |
| Saved lyrics JSON | `read_saved`, `from_saved` | | Apple's TTML parsed to JSON, with the track's title, artist and ISRC, as bejeweled finds it in a lyrics folder |
| bejeweled tag, version 1 | `from_bejeweled_tag` | `bejeweled_tag` | No syllables, offsets, title, artist or leading silence |

`find_saved` looks through a folder of saved lyrics for a song by artist and title, ignoring a source marker such as `(RF AT)` on the title.

## The model
A `Lyrics` holds lines, parts and agents, and what the source says about the recording.

| Field | What |
| --- | --- |
| `timing` | `word`, `line` or `none`: how finely the lyrics are timed |
| `lines` | Each line's `text`, `begin`, `end`, `agent`, and its `words` when timed to the word |
| `parts` | Labelled stretches such as `Verse` or `Chorus`, timed to the singing rather than the bar |
| `agents` | The singers, each an `id` and a `type` such as `person` or `group` |
| `duration` | The length of the recording the lyrics are timed to |
| `language`, `isrc`, `title`, `artist` | From the source, when it has them |
| `leading_silence` | Apple's silence before the first line |
| `offsets` | Seconds to add for another mix, by name |

A word has its `text`, `begin`, `end`, whether it is a `background` vocal, and `syllables` when it is sung over several timed spans, as `sun-` `lit`. Background vocals can overlap the lead's words.

Lyrics fit one edit of a song. `fits` and `check` refuse lyrics whose duration is more than a second from the recording's, which is what a Festival cut or an extended mix looks like.

Offsets are kept, never applied. Apple's `spatial` offset is how far its Atmos mix runs from the stereo one, so stems separated from the Atmos mix need `lyrics.shifted(lyrics.offsets["spatial"])`.

## JSON
Version 1. A reader refuses a version it does not know. Times are seconds to the millisecond, and null where the source gives none.

```json
{
  "schema": "pcmusic.lyrics",
  "version": 1,
  "title": "Lamp", "artist": "Nobody", "isrc": null, "language": "en",
  "duration": 70.0, "timing": "word", "leading_silence": 0.25,
  "offsets": {"spatial": -0.195},
  "agents": [{"id": "v1", "type": "person"}],
  "parts": [{"part": "Chorus", "begin": 0.25, "end": 65.0}],
  "lines": [{"begin": 0.25, "end": 7.5, "agent": "v1", "text": "Lamp, it's sun-lit", "words": [
    {"text": "Lamp,", "begin": 0.25, "end": 0.7, "background": false},
    {"text": "sun-lit", "begin": 2.4, "end": 3.1, "background": false,
     "syllables": [{"text": "sun-", "begin": 2.4, "end": 2.6}, {"text": "lit", "begin": 2.6, "end": 3.1}]}
  ]}]
}
```

`words` is empty for lines timed only as lines, and `syllables` is there only for a word with more than one.
