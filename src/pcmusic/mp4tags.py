"""Tags in an MP4's moov/udta/meta/ilst that FFmpeg will not write: the tempo, the key,
and freeform atoms such as Serato's.

From bejeweled's stem writer. FFmpeg's MP4 muxer silently drops BPM and musical key,
the two tags DJ software most wants, so they go in directly: BPM as the standard `tmpo`
atom, and anything else as a freeform `----` atom under a `mean`. Under
com.apple.iTunes is where TagLib, and so Mixxx and Traktor, looks for `initialkey`.
"""
from __future__ import annotations

import struct

ITUNES = "com.apple.iTunes"

# `data` box payload types, from the QuickTime metadata spec
_TYPE_UTF8 = 1
_TYPE_INT = 21


class TagError(RuntimeError):
    """The file has no place for tags, or one that cannot be grown safely."""


def write_tags(path, freeform: dict[str, str] | None = None, bpm: int | None = None,
               mean: str = ITUNES) -> None:
    """Write `tmpo` and freeform tags under `mean` into the file in place. A tag already in
    the file under the same name is replaced, so writing again never leaves two. Empty
    values are skipped."""
    mean_bytes = mean.encode("utf-8")
    boxes = b""
    replaced: set[bytes] = set()
    if bpm:
        boxes += _box(b"tmpo", _data_box(struct.pack(">H", int(bpm)), _TYPE_INT))
        replaced.add(b"tmpo")
    names = set()
    for name, value in (freeform or {}).items():
        if value:
            boxes += _freeform_box(name, str(value), mean_bytes)
            names.add(name.encode("utf-8"))
    if not boxes:
        return

    with open(path, "rb") as f:
        data = f.read()

    ilst_path = _ilst(data, path)
    ilst_start, ilst_size = ilst_path[-1]

    kept = b""
    pos = ilst_start + 8
    while pos + 8 <= ilst_start + ilst_size:
        size, kind = struct.unpack_from(">I4s", data, pos)
        if size < 8:
            break
        child = data[pos:pos + size]
        drop = kind in replaced or (kind == b"----" and _freeform_key(child) in
                                    {(mean_bytes, n) for n in names})
        if not drop:
            kept += child
        pos += size
    body = kept + boxes
    delta = len(body) - (ilst_size - 8)
    data = data[:ilst_start + 8] + body + data[ilst_start + ilst_size:]
    for start, size in ilst_path:
        data = _set_size(data, start, size + delta)

    with open(path, "wb") as f:
        f.write(data)


def read_freeform(path, mean: str = ITUNES) -> dict[str, str]:
    """Every freeform tag under `mean`, by name."""
    with open(path, "rb") as f:
        data = f.read()
    try:
        ilst_start, ilst_size = _ilst(data, path, create=False)[-1]
    except TagError:
        return {}
    found = {}
    pos = ilst_start + 8
    while pos + 8 <= ilst_start + ilst_size:
        size, kind = struct.unpack_from(">I4s", data, pos)
        if size < 8:
            break
        if kind == b"----":
            child = data[pos:pos + size]
            key = _freeform_key(child)
            if key and key[0] == mean.encode("utf-8"):
                value = _child(child, 8, len(child), b"data")
                if value:
                    # data carries type and locale ahead of the value
                    found[key[1].decode("utf-8")] = child[value[0] + 16:value[0] + value[1]].decode("utf-8")
        pos += size
    return found


def _freeform_key(box: bytes):
    """The (mean, name) a freeform `----` box is filed under."""
    mean = _child(box, 8, len(box), b"mean")
    name = _child(box, 8, len(box), b"name")
    if not mean or not name:
        return None
    # Both carry a 4-byte version/flags field ahead of the text
    return (box[mean[0] + 12:mean[0] + mean[1]], box[name[0] + 12:name[0] + name[1]])


def _ilst(data: bytes, path, create: bool = True):
    """The boxes from moov down to ilst, as (start, size), outermost first."""
    moov_start, moov_size = _top_level(data, b"moov")
    if moov_start is None:
        raise TagError(f"{path}: no moov box")
    mdat_start, _ = _top_level(data, b"mdat")
    if create and mdat_start is not None and mdat_start > moov_start:
        # Sample offsets point into mdat, and growing a moov ahead of it moves mdat
        raise TagError(f"{path}: moov precedes mdat, so growing it would invalidate sample offsets, "
                       "remux without +faststart")
    udta = _child(data, moov_start + 8, moov_start + moov_size, b"udta")
    if udta is None:
        raise TagError(f"{path}: no udta box to hold metadata")
    udta_start, udta_size = udta
    meta = _child(data, udta_start + 8, udta_start + udta_size, b"meta")
    if meta is None:
        raise TagError(f"{path}: no meta box, write standard tags first")
    meta_start, meta_size = meta
    # meta carries a 4-byte version/flags field ahead of its children
    ilst = _child(data, meta_start + 12, meta_start + meta_size, b"ilst")
    if ilst is None:
        raise TagError(f"{path}: no ilst box")
    return [(moov_start, moov_size), udta, meta, ilst]


def _box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def _data_box(payload: bytes, type_code: int) -> bytes:
    # version/flags carry the payload type, then a 4-byte locale field
    return _box(b"data", struct.pack(">II", type_code, 0) + payload)


def _freeform_box(name: str, value: str, mean: bytes = ITUNES.encode()) -> bytes:
    return _box(b"----",
                _box(b"mean", struct.pack(">I", 0) + mean)
                + _box(b"name", struct.pack(">I", 0) + name.encode("utf-8"))
                + _data_box(value.encode("utf-8"), _TYPE_UTF8))


def _top_level(data: bytes, wanted: bytes):
    pos = 0
    while pos + 8 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, pos)
        if size == 1:
            size = struct.unpack_from(">Q", data, pos + 8)[0]
        elif size == 0:
            size = len(data) - pos
        if size < 8:
            return None, None
        if kind == wanted:
            return pos, size
        pos += size
    return None, None


def _child(data: bytes, start: int, end: int, wanted: bytes):
    pos = start
    while pos + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, pos)
        if size < 8:
            return None
        if kind == wanted:
            return pos, size
        pos += size
    return None


def _set_size(data: bytes, offset: int, size: int) -> bytes:
    return data[:offset] + struct.pack(">I", size) + data[offset + 4:]
