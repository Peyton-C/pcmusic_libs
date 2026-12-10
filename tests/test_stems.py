import pytest

from pcmusic.stems import NI_SLOTS, Stem, StemSet


@pytest.fixture
def festival(tmp_path):
    stems = []
    for name in ("Drums", "Bass", "Lead", "Other", "Vocals"):
        path = tmp_path / f"{name}.wav"
        path.write_bytes(b"")
        stems.append(Stem(name, str(path)))
    return StemSet("Work Work (FN)", stems, artist="Britney Spears", bpm=143.297, key="Abm",
                   source="festival")


def test_a_stem_must_exist(tmp_path):
    with pytest.raises(FileNotFoundError):
        Stem("Drums", str(tmp_path / "nowhere.wav"))


def test_stems_are_found_ignoring_case(festival):
    assert festival.get("vocals").name == "Vocals" and festival.get("Sax") is None
    with pytest.raises(KeyError, match="Sax"):
        festival.require("Sax")


def test_tags_keep_the_bpms_decimals(festival):
    assert festival.tags() == {"title": "Work Work (FN)", "artist": "Britney Spears", "BPM": "143.297",
                               "initial_key": "Abm"}
    assert festival.describe_source("bejeweled 1.4") == "bejeweled 1.4 | source: festival"


def test_five_stems_fold_into_nis_four_with_a_merge_rule(festival):
    with pytest.raises(ValueError, match="Lead"):
        festival.to_ni_slots()
    groups = festival.to_ni_slots({"Lead": "Other"}).extra["ni_groups"]
    assert list(groups) == list(NI_SLOTS)
    assert [s.name for s in groups["Other"]] == ["Lead", "Other"]


def test_every_ni_slot_needs_a_stem(festival):
    festival.stems = festival.stems[:2]
    with pytest.raises(ValueError, match="Other, Vocals"):
        festival.to_ni_slots()
