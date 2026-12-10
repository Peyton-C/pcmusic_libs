import pytest

from pcmusic.key import Key, parse_key, relation, shift

ALL_KEYS = [Key(pitch, minor) for pitch in range(12) for minor in (False, True)]


@pytest.mark.parametrize("key, expected", [
    (Key(0), "8B"), (Key(7), "9B"), (Key(5), "7B"), (Key(2), "10B"),
    (Key(9, True), "8A"), (Key(4, True), "9A"), (Key(8, True), "1A"), (Key(11), "1B"),
])
def test_camelot(key, expected):
    assert key.camelot == expected


@pytest.mark.parametrize("text, expected", [
    ("Ab", Key(8)), ("Abm", Key(8, True)), ("F#m", Key(6, True)), ("A minor", Key(9, True)),
    ("C major", Key(0)), ("Cmaj", Key(0)), ("bb", Key(10)), ("G♯m", Key(8, True)), ("E♭", Key(3)),
    ("Cb", Key(11)), (" 8A ", Key(9, True)), ("12B", Key(4)), ("1a", Key(8, True)),
])
def test_parse_key(text, expected):
    assert parse_key(text) == expected


@pytest.mark.parametrize("text", ["", "H", "13A", "0B", "Am7", "A dorian"])
def test_parse_key_refuses_what_is_not_a_key(text):
    with pytest.raises(ValueError):
        parse_key(text)


@pytest.mark.parametrize("key", ALL_KEYS, ids=str)
def test_names_and_camelot_numbers_read_back(key):
    assert parse_key(key.name) == key and parse_key(key.camelot) == key
    assert key.relative.relative == key and key.relative.camelot[:-1] == key.camelot[:-1]


def test_keys_are_written_with_flats():
    assert [Key(p).name for p in (1, 3, 6, 8, 10)] == ["Db", "Eb", "Gb", "Ab", "Bb"]
    assert str(Key(9, True)) == "Am"


@pytest.mark.parametrize("pitch", [-1, 12, 1.0, True])
def test_a_pitch_is_a_pitch_class(pitch):
    with pytest.raises(ValueError):
        Key(pitch)


@pytest.mark.parametrize("a, b, expected", [
    (Key(0), Key(0), "same"), (Key(0), Key(9, True), "relative"), (Key(0), Key(7), "fifth"),
    (Key(0), Key(5), "fifth"), (Key(0), Key(2), "clash"), (Key(0), Key(0, True), "clash"),
    (Key(9, True), Key(4, True), "fifth"), (Key(11), Key(6), "fifth"),
])
def test_relation(a, b, expected):
    assert relation(a, b) == expected


@pytest.mark.parametrize("source, target, semitones", [
    (Key(9, True), Key(0), 0), (Key(9), Key(9, True), 3), (Key(0), Key(7), -5),
    (Key(0), Key(5), 5), (Key(0), Key(6), -6), (Key(2), Key(0), -2), (Key(0), Key(1), 1),
])
def test_shift(source, target, semitones):
    assert shift(source, target) == semitones


@pytest.mark.parametrize("source", ALL_KEYS, ids=str)
def test_a_shift_lands_on_the_target_notes(source):
    for target in ALL_KEYS:
        moved = Key((source.pitch + shift(source, target)) % 12, source.minor)
        assert relation(moved, target) in ("same", "relative")
