import json
import subprocess

import pytest

from pcmusic import mp4tags, serato
from pcmusic.grid import Grid
from conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


@pytest.fixture
def song(tmp_path):
    """A tagged MP4, laid out as bejeweled writes one, moov after mdat."""
    path = tmp_path / "Toxic (RF AT).stem.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                    "-ac", "2", "-c:a", "aac", "-metadata", "title=Toxic (RF AT)", "-metadata", "artist=Britney Spears",
                    "-movflags", "-faststart", str(path)], check=True)
    return str(path)


def format_tags(path):
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", path],
                           capture_output=True, text=True, check=True)
    return json.loads(probe.stdout)["format"]["tags"]


def test_tags_ffmpeg_drops_are_written(song):
    mp4tags.write_tags(song, freeform={"initialkey": "Ab", "BPM": "143.297"}, bpm=143)
    tags = format_tags(song)
    assert (tags["initialkey"], tags["BPM"], tags["title"]) == ("Ab", "143.297", "Toxic (RF AT)")
    assert mp4tags.read_freeform(song) == {"initialkey": "Ab", "BPM": "143.297"}


def test_writing_again_replaces(song):
    mp4tags.write_tags(song, freeform={"initialkey": "Ab"}, bpm=120)
    mp4tags.write_tags(song, freeform={"initialkey": "Bbm"}, bpm=121)
    with open(song, "rb") as f:
        data = f.read()
    assert data.count(b"initialkey") == 1 and data.count(b"tmpo") == 1
    assert mp4tags.read_freeform(song) == {"initialkey": "Bbm"}


def test_tags_are_filed_by_mean(song):
    tag = serato.grid_tag(Grid(120, 0.5))
    mp4tags.write_tags(song, freeform={serato.BEATGRID: tag}, mean=serato.MEAN)
    mp4tags.write_tags(song, freeform={"BPM": "120"})
    assert mp4tags.read_freeform(song, serato.MEAN) == {serato.BEATGRID: tag}
    assert mp4tags.read_freeform(song) == {"BPM": "120"}
    # The audio still plays
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=index", "-of", "json", song],
                           capture_output=True, text=True, check=True)
    assert len(json.loads(probe.stdout)["streams"]) == 1


def test_a_faststart_file_is_refused(tmp_path):
    path = tmp_path / "fast.m4a"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1", "-c:a", "aac",
                    "-metadata", "title=x", "-movflags", "+faststart", str(path)], check=True)
    with pytest.raises(mp4tags.TagError, match="faststart"):
        mp4tags.write_tags(path, freeform={"BPM": "1"})
    assert mp4tags.read_freeform(path) == {}
