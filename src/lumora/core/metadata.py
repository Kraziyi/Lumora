"""Metadata for exported files: EXIF (capture settings, optional GPS) and an sRGB ICC profile.

Exports carry the capture settings of their source (camera, lens, exposure, date, and GPS
unless stripped) and an sRGB profile, so Lightroom, Photos or a web browser show and sort
them like any camera file. Pixels are always written upright (orientation 1).

AI previews never go through here: they stay metadata-free (see lumora.ai.request).
No dependency beyond NumPy: the TIFF/EXIF structures and the ICC profile are built by hand.
"""

from __future__ import annotations

import struct
import zlib
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

SOFTWARE = "Lumora"

# ---- TIFF IFD building -------------------------------------------------------------------
ASCII, SHORT, LONG, RATIONAL, BYTE = 2, 3, 4, 5, 1
_SIZE = {BYTE: 1, ASCII: 1, SHORT: 2, LONG: 4, RATIONAL: 8}


def _rational(x: float, den: int = 10000) -> tuple[int, int]:
    x = float(x)
    if x <= 0:
        return 0, 1
    if x < 1:  # exposure times: 1/250 stays 1/250
        inv = 1 / x
        if abs(inv - round(inv)) < 1e-6:
            return 1, int(round(inv))
    return int(round(x * den)), den


def _entry(tag: int, typ: int, value: Any) -> tuple[int, int, int, bytes]:
    if typ == ASCII:
        raw = str(value).encode("utf-8", "replace") + b"\0"
        return tag, typ, len(raw), raw
    vals = value if isinstance(value, (list, tuple)) and typ != RATIONAL else [value]
    if typ == RATIONAL:
        pairs = value if isinstance(value, list) else [value]
        raw = b"".join(struct.pack("<II", *p) for p in pairs)
        return tag, typ, len(pairs), raw
    fmt = {BYTE: "B", SHORT: "H", LONG: "I"}[typ]
    return tag, typ, len(vals), struct.pack("<" + fmt * len(vals), *vals)


def _ifd(entries: list[tuple[int, int, int, bytes]], start: int) -> bytes:
    """One little-endian IFD placed at absolute offset `start`, its out-of-line values right
    after it. Offsets in a TIFF are counted from the start of the TIFF header."""
    entries = sorted(entries)
    data_off = start + 2 + 12 * len(entries) + 4
    head, tail = struct.pack("<H", len(entries)), b""
    for tag, typ, count, raw in entries:
        if len(raw) <= 4:
            field = raw.ljust(4, b"\0")
        else:
            field = struct.pack("<I", data_off + len(tail))
            tail += raw + (b"\0" if len(raw) % 2 else b"")
        head += struct.pack("<HHI", tag, typ, count) + field
    return head + b"\0\0\0\0" + tail


def _ifd_size(entries: list[tuple[int, int, int, bytes]]) -> int:
    return len(_ifd(entries, 0))


# ---- what goes in --------------------------------------------------------------------------
def read_gps(path: Path | str | None) -> dict[int, Any]:
    """GPS tags of a source file as {tag: value} ready to write back, or {} (needs exifread)."""
    if path is None or not Path(path).is_file():
        return {}
    try:
        import exifread

        from lumora.core.exif import exif_stream

        fh = exif_stream(Path(path))
        if fh is None:
            return {}
        with fh:
            tags = exifread.process_file(fh, details=False)
    except Exception:  # noqa: BLE001 - unreadable metadata must not break an export
        return {}
    out: dict[int, Any] = {}
    for key, tag in (("GPSLatitudeRef", 1), ("GPSLatitude", 2), ("GPSLongitudeRef", 3),
                     ("GPSLongitude", 4), ("GPSAltitudeRef", 5), ("GPSAltitude", 6)):
        v = tags.get(f"GPS {key}")
        if v is None:
            continue
        vals = v.values
        if tag in (1, 3):
            out[tag] = str(vals).strip()[:1]
        elif tag == 5:
            out[tag] = int(vals[0]) if isinstance(vals, list) else int(vals)
        else:
            vals = vals if isinstance(vals, list) else [vals]
            out[tag] = [(int(r.num), int(r.den) or 1) for r in vals]
    return out if 2 in out and 4 in out else {}


def exif_tiff(meta: dict[str, Any] | None, gps: dict[int, Any] | None = None) -> bytes:
    """A complete little-endian TIFF structure holding IFD0, the EXIF IFD and (if given) the
    GPS IFD: the payload of a JPEG APP1 'Exif' segment."""
    ifd0, exif, gps_entries = _entries(meta or {}, gps or {})
    # pointers do not change sizes, so lay out with placeholders first
    ifd0_full = ifd0 + [_entry(0x8769, LONG, 0)] + ([_entry(0x8825, LONG, 0)] if gps_entries
                                                    else [])
    off0 = 8
    off_exif = off0 + _ifd_size(ifd0_full)
    off_gps = off_exif + _ifd_size(exif)
    ifd0_full = ifd0 + [_entry(0x8769, LONG, off_exif)] + (
        [_entry(0x8825, LONG, off_gps)] if gps_entries else [])
    out = b"II*\0" + struct.pack("<I", off0) + _ifd(ifd0_full, off0) + _ifd(exif, off_exif)
    if gps_entries:
        out += _ifd(gps_entries, off_gps)
    return out


def _entries(meta: dict[str, Any], gps: dict[int, Any]):
    ifd0 = [_entry(0x0112, SHORT, 1), _entry(0x0131, ASCII, SOFTWARE),
            _entry(0x0132, ASCII, datetime.now().strftime("%Y:%m:%d %H:%M:%S"))]
    if meta.get("make"):
        ifd0.append(_entry(0x010F, ASCII, meta["make"]))
    if meta.get("camera"):
        ifd0.append(_entry(0x0110, ASCII, meta["camera"]))
    for tag, key in ((0x013B, "author"), (0x8298, "copyright")):
        if meta.get(key):
            ifd0.append(_entry(tag, ASCII, meta[key]))
    exif = [(0x9000, 7, 4, b"0231")]  # ExifVersion, type UNDEFINED
    if meta.get("exposure_time"):
        exif.append(_entry(0x829A, RATIONAL, _rational(meta["exposure_time"])))
    if meta.get("f_number"):
        exif.append(_entry(0x829D, RATIONAL, _rational(meta["f_number"], 100)))
    if meta.get("iso"):
        exif.append(_entry(0x8827, SHORT, min(int(meta["iso"]), 65535)))
    when = meta.get("captured_at")
    if when:
        s = when.strftime("%Y:%m:%d %H:%M:%S") if isinstance(when, datetime) else str(when)
        exif.append(_entry(0x9003, ASCII, s))
    if meta.get("focal_length"):
        exif.append(_entry(0x920A, RATIONAL, _rational(meta["focal_length"], 100)))
    if meta.get("lens"):
        exif.append(_entry(0xA434, ASCII, meta["lens"]))
    gps_entries = []
    if gps:
        gps_entries.append((0x0000, BYTE, 4, bytes((2, 2, 0, 0))))  # GPSVersionID
        for tag, val in gps.items():
            if tag in (1, 3):
                gps_entries.append(_entry(tag, ASCII, val))
            elif tag == 5:
                gps_entries.append((5, BYTE, 1, bytes((val,))))
            else:
                gps_entries.append(_entry(tag, RATIONAL, val))
    return ifd0, exif, gps_entries


# ---- writing into files -------------------------------------------------------------------
def xmp_packet(credit, extra: str = "") -> bytes:
    """An XMP packet (Dublin Core, Photoshop and IPTC Core fields) for a
    `lumora.core.export.Credit`. extra: more rdf:Description elements."""
    from xml.sax.saxutils import escape

    # characters XML cannot hold at all would make the whole packet unreadable
    def text(v: str) -> str:
        return escape("".join(c for c in v if c in "\t\n" or c >= " "))

    def alt(tag: str, v: str) -> str:
        return (f'<{tag}><rdf:Alt><rdf:li xml:lang="x-default">{text(v)}</rdf:li></rdf:Alt>'
                f"</{tag}>") if v else ""

    from lumora.core.export import Credit

    c = credit or Credit()
    body = alt("dc:title", c.title) + alt("dc:description", c.caption)
    body += alt("dc:rights", c.copyright)
    if c.author:
        body += f"<dc:creator><rdf:Seq><rdf:li>{text(c.author)}</rdf:li></rdf:Seq></dc:creator>"
    if c.keywords:
        items = "".join(f"<rdf:li>{text(k)}</rdf:li>" for k in c.keywords)
        body += f"<dc:subject><rdf:Bag>{items}</rdf:Bag></dc:subject>"
    if c.copyright:
        body += "<xmpRights:Marked>True</xmpRights:Marked>"
    if c.contact:
        kind = ("CiEmailWork" if "@" in c.contact and "/" not in c.contact else "CiUrlWork")
        body += ('<Iptc4xmpCore:CreatorContactInfo rdf:parseType="Resource">'
                 f"<Iptc4xmpCore:{kind}>{text(c.contact)}</Iptc4xmpCore:{kind}>"
                 "</Iptc4xmpCore:CreatorContactInfo>")
    if c.note:
        body += f"<photoshop:Instructions>{text(c.note)}</photoshop:Instructions>"
    own = (f'<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" '
           'xmlns:xmpRights="http://ns.adobe.com/xap/1.0/rights/" '
           'xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" '
           'xmlns:Iptc4xmpCore="http://iptc.org/std/Iptc4xmpCore/1.0/xmlns/">'
           f"{body}</rdf:Description>") if body else ""
    return ('<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            f'{own}{extra}</rdf:RDF></x:xmpmeta><?xpacket end="w"?>').encode()


def read_note(path: Path | str) -> str:
    """The note (`Credit.note`) Lumora wrote into a file, for example that star trails were
    extended; "" when there is none. It goes on into every export of that file."""
    import re
    from xml.sax.saxutils import unescape

    path = Path(path)
    try:
        if path.suffix.lower() in (".tif", ".tiff"):
            import tifffile

            with tifffile.TiffFile(str(path)) as tf:
                tag = tf.pages[0].tags.get(700)
                block = bytes(tag.value) if tag else b""
        else:
            with open(path, "rb") as fh:
                block = fh.read(1 << 18)
    except Exception:  # noqa: BLE001 - unreadable metadata must not break an export
        return ""
    if b"<photoshop:Instructions>" not in block:
        return ""
    m = re.search(rb"<photoshop:Instructions>(.*?)</photoshop:Instructions>", block, re.S)
    return unescape(m[1].decode("utf-8", "replace")) if m else ""


def jpeg_add(jpeg: bytes, exif: bytes | None, icc: bytes | None,
             xmp: bytes | None = None) -> bytes:
    """Insert APP1 Exif, APP1 XMP and APP2 ICC_PROFILE segments right after the JPEG's SOI
    marker."""
    if jpeg[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG stream")
    segs = b""
    if exif:
        payload = b"Exif\0\0" + exif
        if len(payload) + 2 > 0xFFFF:
            raise ValueError("EXIF block too large for one APP1 segment")
        segs += b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    if xmp:
        payload = b"http://ns.adobe.com/xap/1.0/\0" + xmp
        if len(payload) + 2 > 0xFFFF:
            raise ValueError("caption and keywords are too long for a JPEG")
        segs += b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    if icc:
        chunk = 0xFFFF - 2 - 14
        parts = [icc[i:i + chunk] for i in range(0, len(icc), chunk)]
        for i, part in enumerate(parts, 1):
            payload = b"ICC_PROFILE\0" + bytes((i, len(parts))) + part
            segs += b"\xff\xe2" + struct.pack(">H", len(payload) + 2) + payload
    return jpeg[:2] + segs + jpeg[2:]


def png_add(png: bytes, icc: bytes, xmp: bytes | None = None) -> bytes:
    """Insert iCCP and (for XMP) iTXt chunks right after the PNG's header chunk."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    head = 8 + 25  # signature, IHDR
    add = chunk(b"iCCP", b"ICC Profile\0\0" + zlib.compress(icc))
    if xmp:
        add += chunk(b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + xmp)
    return png[:head] + add + png[head:]


# tifffile will not write the ExifIFD / GPSInfo pointer tags itself, so it writes these
# neighbouring tag numbers (same sort position) and `tiff_append_exif` renames them.
_PLACEHOLDER = {34665: 34664, 34853: 34852}


def tiff_extratags(meta: dict[str, Any] | None, gps: bool = False,
                   xmp: bytes | None = None) -> list[tuple]:
    """IFD0 tags for tifffile.imwrite: make, model, orientation and placeholder pointers to
    the EXIF (and GPS) IFDs, which `tiff_append_exif` appends and links afterwards."""
    meta = meta or {}
    tags = [(274, "H", 1, 1, True), (_PLACEHOLDER[34665], "I", 1, 0, True)]
    if gps:
        tags.append((_PLACEHOLDER[34853], "I", 1, 0, True))
    if meta.get("make"):
        tags.append((271, "s", 0, str(meta["make"]), True))
    if meta.get("camera"):
        tags.append((272, "s", 0, str(meta["camera"]), True))
    if meta.get("author"):
        tags.append((315, "s", 0, str(meta["author"]).encode(), True))
    if meta.get("copyright"):
        tags.append((33432, "s", 0, str(meta["copyright"]).encode(), True))
    if xmp:
        tags.append((700, "B", len(xmp), xmp, True))
    return tags


def tiff_append_exif(path: Path, meta: dict[str, Any] | None,
                     gps: dict[int, Any] | None = None) -> None:
    """Append the EXIF (and GPS) IFDs to a little-endian TIFF written with `tiff_extratags`
    and point IFD0's placeholder tags at them."""
    _, exif, gps_entries = _entries(meta or {}, gps or {})
    with open(path, "r+b") as fh:
        head = fh.read(8)
        if head[:4] != b"II*\0":
            raise ValueError(f"{path}: expected a little-endian classic TIFF")
        (off0,) = struct.unpack("<I", head[4:8])
        fh.seek(off0)
        (n,) = struct.unpack("<H", fh.read(2))
        entries = fh.read(12 * n)
        end = fh.seek(0, 2)
        start = end + (end % 2)
        pointers = {34665: start}
        block = b"\0" * (start - end) + _ifd(exif, start)
        if gps_entries:
            pointers[34853] = start + len(block) - (start - end)
            block += _ifd(gps_entries, pointers[34853])
        fh.write(block)
        found = set()
        by_placeholder = {_PLACEHOLDER[t]: t for t in pointers}
        for i in range(n):
            (tag,) = struct.unpack("<H", entries[12 * i:12 * i + 2])
            if tag in by_placeholder:
                real = by_placeholder[tag]
                fh.seek(off0 + 2 + 12 * i)
                fh.write(struct.pack("<HHII", real, LONG, 1, pointers[real]))
                found.add(real)
    if found != set(pointers):
        raise ValueError(f"{path}: missing placeholder tags {set(pointers) - found}")


# ---- sRGB ICC profile -----------------------------------------------------------------------
def _s15(x: float) -> bytes:
    return struct.pack(">i", int(round(x * 65536)))


def _xyz(x: float, y: float, z: float) -> bytes:
    return b"XYZ \0\0\0\0" + _s15(x) + _s15(y) + _s15(z)


@lru_cache(maxsize=8)
def space_icc(space: str) -> bytes:
    """The ICC profile written into exports in one of `lumora.core.io.SPACES`."""
    from lumora.core.icc import curv_gamma, curv_table, rgb_profile
    from lumora.core.io import SPACES

    if space == "srgb":
        return srgb_icc()
    s = SPACES[space]
    if s.gamma is not None:
        trc = curv_gamma(s.gamma)
    else:
        x = np.linspace(0, 1, 1024)
        trc = curv_table(np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4))
    return rgb_profile(f"{s.title} (Lumora)", s.to_xyz, trc)


@lru_cache(maxsize=1)
def srgb_icc() -> bytes:
    """A standard ICC v2 sRGB display profile (D50 PCS, Bradford-adapted primaries, the sRGB
    tone curve as a 1024-entry table)."""
    from lumora.core.icc import curv_table, rgb_profile

    x = np.linspace(0, 1, 1024)
    trc = curv_table(np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4))
    cols = np.array([[0.4361, 0.3851, 0.1431], [0.2225, 0.7169, 0.0606],
                     [0.0139, 0.0971, 0.7141]])
    return rgb_profile("sRGB IEC61966-2.1 (Lumora)", np.eye(3), trc, colorants_d50=cols)


# ---- orientation of inputs ------------------------------------------------------------------
def orientation(path: Path, head: bytes | None = None) -> int:
    """EXIF orientation (1..8) of a JPEG or TIFF, 1 when absent."""
    from lumora.core.exif import parse_tiff_ifd

    path = Path(path)
    try:
        if path.suffix.lower() in (".tif", ".tiff"):
            import tifffile

            with tifffile.TiffFile(str(path)) as tf:
                tag = tf.pages[0].tags.get(274)
                return int(tag.value) if tag else 1
        if head is None:
            with open(path, "rb") as fh:
                head = fh.read(1 << 17)
        i = head.find(b"Exif\0\0")
        if i < 0:
            return 1
        v = parse_tiff_ifd(head[i + 6:]).get(0x0112, 1)
        return int(v) if 1 <= int(v) <= 8 else 1
    except Exception:  # noqa: BLE001 - a broken tag must not stop reading the pixels
        return 1


def apply_orientation(a: np.ndarray, o: int) -> np.ndarray:
    """Turn pixels stored with EXIF orientation `o` upright."""
    if o == 2:
        return a[:, ::-1]
    if o == 3:
        return a[::-1, ::-1]
    if o == 4:
        return a[::-1]
    if o == 5:
        return a.transpose(1, 0, 2)
    if o == 6:
        return np.rot90(a, -1)
    if o == 7:
        return np.rot90(a, 2).transpose(1, 0, 2)
    if o == 8:
        return np.rot90(a, 1)
    return a
