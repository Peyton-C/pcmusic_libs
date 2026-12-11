# Catalog
`pcmusic.catalog` reads every stem file in a collection, groups the files into songs, and ranks each song's copies by how clean their stems are. It needs FFmpeg to read tags. A song here is the same song pink diamond sees.

## Scanning
`scan(folders, cache)` returns a `File` for every `.stem.mp4` in the folders and their subfolders, with its title, artist, BPM, key, genre, year and length from its tags. An untagged file is named by its file name. Pass a JSON path as `cache` and a later scan reads only the files that changed, so a collection of 1800 files takes seconds the first time and a moment after.

## Songs
`songs(files)` groups files into `Song`s. Files are one song when they share a first artist and a title without its marker, ignoring case, accents and punctuation. The first artist alone, since games credit features differently, but the whole title, so a feature or version named in the title is a different recording.

| `Song` | What |
| --- | --- |
| `copies` | Every file, cleanest first by source marker, longest first among equals |
| `best` | The cleanest copy, whatever its length |
| `album_cut` | The cleanest copy that is the album cut |
| `title`, `artist` | From the cleanest copy |
| `bpm`, `tonality` | From the cleanest copy that has the tag |

Anything written after a file's marker, as in `Sexxx Dreams (Official) BAD!!!`, is the file's `note`. It leaves the song and the rank alone, and shows with the copy, so a caller can weigh it.

A game cuts a song to fit itself, so a Fortnite Festival or Rock Band copy only counts as the album cut within 5 s of the longest copy that is not a game's. With only game copies, each counts. Use `album_cut` when the whole song matters and `best` when a section will do.

`bpm` and `tonality` are the tags, which are a starting point. Set them from an analysis where you have one.

## Format
The cache is a JSON document, schema `pcmusic.catalog`, version 1, which other programs may read.

| Field | What |
| --- | --- |
| `schema`, `version` | `pcmusic.catalog`, 1 |
| `files` | One object a file: `path`, `title`, `artist`, `bpm`, `key` as `Dm`, `genre`, `year`, `duration` in seconds, and `file_key`, which changes when the file does |
