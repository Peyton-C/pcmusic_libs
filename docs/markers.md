# Source markers
A source marker is the bracket at the end of a stem file's title that says where its stems came from: `Work Work (FN)`, `Runaway (RF IN SX)`. bejeweled writes them, and pcmusic and pink diamond read them to rank one copy of a song against another. Two copies of the same song from different sources can differ a lot, so the marker stops one quietly standing in for the other.

A marker is read by the grammar below, not matched against a list. Only a bracket that parses comes off a title, so `(feat. SZA)` and `(Taylor's Version)` stay part of it.

## Grammar
A marker is tokens separated by spaces, in one of two forms.

| Form | Tokens | Examples |
| --- | --- | --- |
| Real stems | `Official`, `FN` or `RB`, then any grafts | `(Official)`, `(FN)`, `(FN +RF)`, `(FN +RF +HY)` |
| Real stems, graft only | Grafts alone, on official stems | `(+RF)` |
| Separation | A separator, then any two-capital tokens | `(RF)`, `(RF AT)`, `(DE AC IN)`, `(RF IN SX)` |

| Token | Meaning |
| --- | --- |
| `Official` | Real stems with no part separated: official stem releases, multitracks, and any other source that guarantees it |
| `FN` | Fortnite Festival |
| `RB` | Rock Band |
| `RF`, `HY`, `DE` | Separated by roformer, hybrid or demucs, best first |
| `SFS`, `SFL` | Stem Fission Small or Large |
| `+RF`, `+HY`, `+DE`, `+SFS`, `+SFL` | A graft: real stems with a part separated by that separator added |
| `SR`, `AT` | The separation's input was a surround or an Atmos mix, not stereo |
| `AC`, `IN` | An acapella or an instrumental of the song helped the separation |
| Any other two capitals | A model of its own for one stem, such as `SX` for saxophone |

A new separation replaces the previous marker. A graft adds its separator once. A marker names its input, never its output. Parts are never single letters, since `A` and `I` side by side read as AI.

## Ranking
Lower is cleaner. The order is a judgement of how clean each source's stems are to pull apart, and the gaps leave room for new letters. `s` is the separator's place: 0 for `RF`, `SFS` and `SFL`, 1 for `HY`, 2 for `DE`. A token beyond `SR`, `AT`, `AC` and `IN` is an extra.

| Source | Rank |
| --- | --- |
| Official | 0 |
| Official with a graft | 10 + s |
| Fortnite Festival with a graft | 20 + s |
| Fortnite Festival | 30 |
| Separation helped by an acapella and an instrumental | 40 + 2s, 1 less with an extra |
| Separation helped by one of them, with an extra | 50 + 2s |
| Rock Band with a graft | 60 + s |
| Rock Band | 65 |
| Separation helped by one of them | 70 + 2s |
| Separation of an Atmos mix | 80 + 2s, 1 less with an extra |
| Separation of a surround mix | 90 + 2s, 1 less with an extra |
| Separation of a stereo mix | 100 + 2s, 1 less with an extra |
| Stem file with no marker | 110 |
| Audio file with no stems | 120 |

A graft is only ever built on real stems, so it ranks with them, ahead of every separation. Grafted twice, the weaker separator sets the rank. Rock Band's files are real multitracks for most stems and a poor separation for the rest, and nothing in the file says which, so Rock Band sits below the best assembled separations.

## Game cuts
`FN` and `RB` stems are a game's own cut of the song, which can run a different length from the release: Therefore I Am runs 80 s in Rock Band and 171 s in Fortnite Festival. A game's cut never replaces another cut of a different length on its own.

## Joining markers
Adding to stems that already carry a marker joins the two rather than adding a second bracket: `Work Work (FN)` grafted by roformer becomes `Work Work (FN +RF)`. Letters already present are not repeated. A suffix without brackets is the user's own and is appended as it is.
