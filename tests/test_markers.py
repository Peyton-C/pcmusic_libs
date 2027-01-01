import pytest

from pcmusic.markers import AUDIO, UNMARKED, mark_title, parse_marker, source_of, split_title


@pytest.mark.parametrize("marker, rank, game_cut", [
    ("Official", 0, False), ("+RF", 10, False), ("Official +HY", 11, False),
    ("FN +RF", 20, True), ("FN +DE", 22, True), ("FN", 30, True),
    ("RF AC IN", 40, False), ("RF AC IN SX", 39, False), ("HY AC IN", 42, False),
    ("RF IN SX", 50, False), ("RB +RF", 60, True), ("RB", 65, True), ("RF AC", 70, False),
    ("DE IN", 74, False), ("RF AT", 80, False), ("RF SR", 90, False), ("RF", 100, False),
    ("HY", 102, False), ("DE", 104, False), ("RF SX", 99, False),
    # Grafted twice, the weaker separator decides
    ("FN +RF +HY", 21, True),
])
def test_markers_rank_by_how_clean_their_stems_are(marker, rank, game_cut):
    source = parse_marker(marker)
    assert (source.label, source.rank, source.game_cut) == (marker, rank, game_cut)


@pytest.mark.parametrize("marker", [
    "", "Remix", "feat. SZA", "Taylor's Version", "RF A", "RF sx", "FN RF", "FN +XX", "+", "RF AC+",
    "ENGINE",
])
def test_what_is_not_a_marker(marker):
    assert parse_marker(marker) is None


@pytest.mark.parametrize("title, name, label", [
    ("Work Work (FN)", "Work Work", "FN"),
    ("Runaway (RF IN SX)", "Runaway", "RF IN SX"),
    ("Cheap Thrills (feat. Sean Paul) (FN)", "Cheap Thrills (feat. Sean Paul)", "FN"),
    ("Cheap Thrills (feat. Sean Paul)", "Cheap Thrills (feat. Sean Paul)", None),
    ("All Too Well (Taylor's Version)", "All Too Well (Taylor's Version)", None),
    ("Song (Remix)", "Song (Remix)", None),
])
def test_only_a_marker_comes_off_a_title(title, name, label):
    found, source = split_title(title)
    assert found == name and (source.label if source else None) == label


def test_the_source_is_in_the_title_or_else_the_file_name():
    assert source_of("Work Work (FN)", "/m/Work Work.stem.mp4").label == "FN"
    assert source_of("Work Work", "/m/Work Work (RF).stem.mp4").label == "RF"
    assert source_of("Work Work", "/m/Work Work.stem.mp4") == UNMARKED
    assert source_of("Work Work (FN)", "/m/Work Work.m4a") == AUDIO


@pytest.mark.parametrize("title, marker, carry, expected", [
    ("Work Work (FN)", "(+RF)", None, "Work Work (FN +RF)"),
    ("Work Bitch", "(+RF)", "Work Work (FN)", "Work Bitch (FN +RF)"),
    ("Song", "(+HY)", None, "Song (+HY)"),
    ("Song", "(+RF)", "Song", "Song (+RF)"),
    # Not a marker, so it is part of the title
    ("Song (Remix)", "(+RF)", None, "Song (Remix) (+RF)"),
    ("Work Work (FN)", None, None, "Work Work (FN)"),
    ("Work Bitch", None, "Work Work (FN)", "Work Bitch (FN)"),
    ("Work Work (FN)", "explicit", None, "Work Work (FN) explicit"),
    # A second pass by the same separator adds nothing to the marker
    ("HOT TO GO! (demo version) (FN +RF)", "(+RF)", None, "HOT TO GO! (demo version) (FN +RF)"),
    ("HOT TO GO! (Extended)", "(FN +RF)", "HOT TO GO! (demo version) (FN +RF)",
     "HOT TO GO! (Extended) (FN +RF)"),
    ("Work Work (FN +RF)", "(+HY)", None, "Work Work (FN +RF +HY)"),
])
def test_the_marker_joins_one_the_stems_already_had(title, marker, carry, expected):
    assert mark_title(title, marker, carry_from=carry) == expected


def test_a_joined_marker_still_parses():
    assert split_title(mark_title("Work Work (FN +RF)", "(+HY)"))[1].rank == 21


@pytest.mark.parametrize("code", ["SFS", "SFL"])
@pytest.mark.parametrize("suffix", ["", " SR", " AT", " IN", " AC", " AC IN", " IN SX"])
def test_fission_separations(code, suffix):
    marker = code + suffix
    title = mark_title("Song (Remix) (RF)", f"({marker})")
    assert title == f"Song (Remix) ({marker})"
    assert split_title(title) == ("Song (Remix)", parse_marker(marker))
    assert source_of("Song", title + ".stem.mp4").rank == parse_marker("RF" + suffix).rank
    assert mark_title(title, "(DE SR)") == "Song (Remix) (DE SR)"


@pytest.mark.parametrize("code", ["SFS", "SFL"])
def test_fission_grafts(code):
    graft = f"(+{code})"
    assert mark_title("Song", graft) == f"Song {graft}"
    title = mark_title("Song", graft, carry_from="Old (FN)")
    assert title == mark_title(title, graft) == f"Song (FN +{code})"
    assert split_title(title)[1].game_cut
    assert parse_marker(f"FN +{code} +DE").rank == 22
    assert parse_marker(f"{code} XYZ") is None
    assert parse_marker("SFX") is None
