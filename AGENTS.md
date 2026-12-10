# Working in this repo

## Naming
The project is always written `pcmusic`, fully lowercase, everywhere: prose, headings, code comments, commit messages, and the start of a sentence. Never `PCMusic` or `PC Music`. The repo is `pcmusic_libs`, and that is the only exception.

The name is a pun on the record label PC Music and on the author's initials, PC. The label is written `PC Music`, as it writes itself. Where both could be meant, say "the label", so it never reads as the project. Nothing here borrows the label's artwork, logos or artist names.

The sibling projects are `bejeweled`, `Blank Space`, `Crystalize`, `pink diamond`, `Rhinestone Heart`, `Red Wine Supernova`, `Supercut`, `Track 10` and `QEngine`, each written as its own AGENTS.md says.

## What goes where
`README.md` is what someone needs to add a pcmusic library to their project and find the one they want, nothing more. It does not carry the depth.

`docs/`, when it exists, holds one file per library, and those files own it. A project may use one library and never touch the rest, so a doc should stand on its own rather than assume the reader came through another one.

Technical detail is welcome in `docs/`, more so than in the README. Formats, layouts and how a thing works belong there.

That is mechanism, not evidence, and the distinction matters. Which atom a field is written to is mechanism and can be documented. The files and players that proved it are evidence, and stay out under the rule below.

## Documentation voice
The house style is pink diamond's, the same as bejeweled's and Red Wine Supernova's. The docs follow it, and a new one should too.

**Be short.** Roughly half the length of a first draft. State what a library does and, if it is not obvious, why. Then stop.

**Cut the evidence, keep the consequence.** The test is whether it changes what the reader does. Measurements, worked examples and the reasoning that justifies a decision come out. A caveat that would change someone's choice stays in, even when it is unflattering.

**Name the library as the subject.** "pcmusic reads...", "the stem writer keeps...". Prefer that to passive voice or an abstract subject.

**Address the reader directly** for anything they do: "add the package", "pass the path". A reference section is mostly descriptive and will barely use it, which is fine, do not manufacture instructions to satisfy the rule.

**Use a table for any fixed set a reader might look up**: the libraries, the projects that use them, supported formats, the source layout. Prose gets trimmed; tables do not.

### Mechanics
- No hard wrapping. One long line per paragraph, however wide it runs.
- No blank line between a heading and the text under it.
- Commas where a dash would be tempting. No em-dashes.
- No bold or italics in prose. Emphasis comes from sentence structure.
- Headings are short noun phrases: "Stems", "Tags", "Analysis".

### Common corrections
Drafts written without this file in mind tend to need the same fixes: they run about twice the necessary length, wrap lines, lean on em-dashes for asides, and explain the reasoning behind a decision where stating the decision would do.

Once a doc has been rewritten to this style, it is right where it contradicts this file, and this file should be updated.

## Code
pcmusic holds the libraries shared across the sibling projects, so a format or an analysis is written once and read the same way everywhere. There is no code yet.

Supercut is the first project to use pcmusic, so its needs come first when a library's interface is being decided. Most of what goes in here already exists in a sibling and is taken from it:

| Project | What it is |
| --- | --- |
| Supercut | Agent-driven mashup tool, the first user of pcmusic |
| bejeweled | Stem and general audio multitool |
| Blank Space | Audio metadata editor |
| Track 10 | NI stem player for macOS and Linux |
| pink diamond | Agent-driven DJ software built on Apple Music's AutoMix |
| Rhinestone Heart | pink diamond for Mixxx |
| Crystalize | MCP server for FUSER |
| Red Wine Supernova | Agentic light shows designed from music tracks |
| QEngine | inMusic Engine OS emulator, further from the rest, but code may come from it |

pcmusic is Python, managed with uv. Tests run with `uv run pytest`. Analysis, DSP and fetching lyrics stay in Python, since every project that needs them is Python already.

Projects in other languages reach pcmusic through files, not bindings. Analysis results and lyrics are written as JSON with a versioned schema documented in `docs/`, and a Swift or C program reads that file or runs pcmusic to get it. A change to a schema bumps its version.

A C library will hold what C and Swift programs need from a file: the stem manifest, pcmusic's JSON tags and the lyrics storage formats. It is not written yet and is expected to come out of Blank Space's core. Keep it to file metadata.

Lyrics go through one model. Each source format, Apple's TTML first, converts into it, and each storage format converts to and from it. The model's JSON tag is the complete copy; LRC, `SYLT` and the other storage formats hold less, so they are written from it and never replace it.

Beats count from 0 and bars from 1. Beat 0 is the first downbeat and starts bar 1, the pickup before it is bar 0, and both may be fractional. This is how musicians and the models driving these tools speak, so a bar named in a prompt is the bar in the data. Lengths and shifts in bars are unaffected. A sibling that counts from 0 converts at its own edge.

Beat This is an optional extra, since it brings torch. Keep the model apart from the grid fitting: fitting takes beats, downbeats and a duration and returns a grid, using numpy and nothing else. Its test fixtures are JSON, beats in and the expected grid out, so a port to another language can be checked against the same files.

Code taken from a sibling keeps its behaviour, so the sibling can switch to pcmusic without its output changing. Where two siblings disagree on a format, ask before picking one. A library depends on nothing from a sibling at runtime; the dependency runs the other way.

Code comments are the place for the reasoning the docs leave out. Explain why something is done a particular way, especially where the obvious approach fails, and cite the file, track or player that proves it.

## Commits
The user commits their own work. Leave changes in the working tree and suggest the `git add` and `git commit` commands.

Commit messages, when suggested, are short and plain: a subject line in the imperative, then a sentence or two on why, only when the why is not obvious from the diff. No essays, and no restating the diff as a list of touched files.
