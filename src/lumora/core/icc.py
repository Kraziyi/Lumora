"""ICC profiles of input images: find the embedded profile, read matrix/curve profiles, and
decode pixel values into the linear working space.

Photos come in sRGB, Adobe RGB, Display P3 (phones), ProPhoto (Lightroom TIFF exports) or
gray. All of these are matrix/curve ("matrix-shaper") profiles: three tone curves and three
colorants. That is all this module reads; LUT-based profiles are reported as unsupported
and the caller falls back to sRGB with a warning. Conversion is relative colorimetric: the
profile's white maps to the working-space white (D65), via Bradford from the D50 PCS.

It also writes matrix/curve profiles (`rgb_profile`), used for the sRGB profile of exports.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lumora.core.color import BRADFORD, SRGB_TO_WORK, XYZ_TO_RGB, xy_to_xyz

D50_XYZ = np.array([0.9642, 1.0, 0.8249])
D65_XYZ = xy_to_xyz(0.3127, 0.3290)


def _cat(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    s, d = BRADFORD @ src, BRADFORD @ dst
    return np.linalg.inv(BRADFORD) @ np.diag(d / s) @ BRADFORD


D50_TO_D65 = _cat(D50_XYZ, D65_XYZ)
D65_TO_D50 = _cat(D65_XYZ, D50_XYZ)


class UnsupportedProfile(ValueError):
    pass


# ---- tone curves ------------------------------------------------------------------------

def _s15(b: bytes) -> float:
    return struct.unpack(">i", b)[0] / 65536.0


def _parse_curve(tag: bytes):
    """A tone-reproduction curve as a function encoded [0,1] -> linear."""
    kind = tag[:4]
    if kind == b"curv":
        n = struct.unpack(">I", tag[8:12])[0]
        if n == 0:
            return lambda x: x
        if n == 1:
            g = struct.unpack(">H", tag[12:14])[0] / 256.0
            return lambda x: np.power(np.clip(x, 0, None), g)
        table = np.frombuffer(tag[12:12 + 2 * n], dtype=">u2").astype(np.float32) / 65535.0
        xp = np.linspace(0, 1, n, dtype=np.float32)
        return lambda x: np.interp(x, xp, table).astype(np.float32)
    if kind == b"para":
        ftype = struct.unpack(">H", tag[8:10])[0]
        nparams = {0: 1, 1: 3, 2: 4, 3: 5, 4: 7}.get(ftype)
        if nparams is None:
            raise UnsupportedProfile(f"parametric curve type {ftype}")
        p = [_s15(tag[12 + 4 * i:16 + 4 * i]) for i in range(nparams)]
        g, a, b, c, d, e, f = (p + [0.0] * 7)[:7] if ftype else (p[0], 1, 0, 0, 0, 0, 0)
        if ftype == 1:
            d, c = -b / a, 0.0
        elif ftype == 2:
            d, e, f = -b / a, c, c
            c = 0.0
        elif ftype == 3:
            e = f = 0.0

        def para(x):
            x = np.asarray(x, dtype=np.float32)
            hi = np.power(np.clip(a * x + b, 0, None), g) + e
            lo = c * x + f
            return np.where(x >= d, hi, lo).astype(np.float32)

        return para
    raise UnsupportedProfile(f"tone curve type {kind!r}")


def curv_gamma(g: float) -> bytes:
    """A 'curv' tag holding a pure gamma (u8Fixed8)."""
    return b"curv\0\0\0\0" + struct.pack(">IH", 1, round(g * 256)) + b"\0\0"


def curv_table(values: np.ndarray) -> bytes:
    v = np.round(np.clip(values, 0, 1) * 65535).astype(">u2")
    return b"curv\0\0\0\0" + struct.pack(">I", len(v)) + v.tobytes()


def para_srgb() -> bytes:
    """The sRGB curve as a type-3 'para' tag (what Display P3 profiles use)."""
    params = [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045]
    return (b"para\0\0\0\0" + struct.pack(">HH", 3, 0)
            + b"".join(struct.pack(">i", round(v * 65536)) for v in params))


# ---- reading ----------------------------------------------------------------------------

def _tags(data: bytes) -> dict[bytes, bytes]:
    if len(data) < 132 or data[36:40] != b"acsp":
        raise UnsupportedProfile("not an ICC profile")
    n = struct.unpack(">I", data[128:132])[0]
    out = {}
    for i in range(min(n, 200)):
        sig, off, size = struct.unpack(">4sII", data[132 + 12 * i:144 + 12 * i])
        out[sig] = data[off:off + size]
    return out


def _description(tags: dict[bytes, bytes]) -> str:
    t = tags.get(b"desc", b"")
    try:
        if t[:4] == b"desc":
            n = struct.unpack(">I", t[8:12])[0]
            return t[12:12 + n].split(b"\0")[0].decode("latin-1").strip()
        if t[:4] == b"mluc":
            n, _ = struct.unpack(">II", t[8:16])
            if n:
                length, off = struct.unpack(">II", t[20:28])
                return t[off:off + length].decode("utf-16-be").strip("\0 ")
    except (struct.error, UnicodeDecodeError):
        pass
    return "unnamed profile"


@dataclass
class Profile:
    """A matrix/curve input profile: per-channel curves, then `to_work` (3x3)."""

    description: str
    curves: list
    to_work: np.ndarray
    is_srgb: bool = False

    def decode(self, encoded: np.ndarray) -> np.ndarray:
        """Encoded values in [0, 1] (H x W x 3) -> linear working space, float32."""
        lin = np.empty(encoded.shape, dtype=np.float32)
        for ch in range(3):
            lin[..., ch] = self.curves[ch](encoded[..., ch])
        return (lin @ self.to_work.T.astype(np.float32)).astype(np.float32)


def _srgb_eotf(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def parse_profile(data: bytes) -> Profile:
    """Read an RGB or gray matrix/curve profile; UnsupportedProfile for anything else."""
    tags = _tags(data)
    space = data[16:20]
    desc = _description(tags)
    if data[20:24] != b"XYZ ":
        raise UnsupportedProfile(f"'{desc}' uses a Lab connection space (LUT profile)")
    if space == b"GRAY":
        if b"kTRC" not in tags:
            raise UnsupportedProfile(f"'{desc}' has no gray tone curve")
        k = _parse_curve(tags[b"kTRC"])
        return Profile(desc, [k, k, k], np.eye(3))
    if space != b"RGB ":
        raise UnsupportedProfile(f"'{desc}' is a {space.decode('latin-1').strip()} profile")
    try:
        cols = [np.array([_s15(tags[s][8 + 4 * i:12 + 4 * i]) for i in range(3)])
                for s in (b"rXYZ", b"gXYZ", b"bXYZ")]
        curves = [_parse_curve(tags[s]) for s in (b"rTRC", b"gTRC", b"bTRC")]
    except KeyError as e:
        raise UnsupportedProfile(f"'{desc}' is not a matrix/curve profile") from e
    to_work = XYZ_TO_RGB @ D50_TO_D65 @ np.stack(cols, axis=1)
    x = np.linspace(0, 1, 64, dtype=np.float32)
    srgb = (np.allclose(to_work, SRGB_TO_WORK, atol=3e-3)
            and all(np.abs(c(x) - _srgb_eotf(x)).max() < 3e-3 for c in curves))
    return Profile(desc, curves, to_work, srgb)


def embedded_profile(path: Path, data: bytes) -> bytes | None:
    """The ICC profile embedded in a JPEG, PNG or TIFF file (DATA = the file's bytes)."""
    if data[:2] == b"\xff\xd8":
        return _jpeg_icc(data)
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return _png_icc(data)
    if data[:4] in (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+"):
        import tifffile

        try:
            with tifffile.TiffFile(str(path)) as tf:
                tag = tf.pages[0].tags.get(34675)
                return bytes(tag.value) if tag is not None else None
        except (tifffile.TiffFileError, ValueError, IndexError):
            return None
    return None


def _jpeg_icc(data: bytes) -> bytes | None:
    chunks: dict[int, bytes] = {}
    i = 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        if marker in (0xDA, 0xD9):  # start of scan / end: no more metadata
            break
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        size = struct.unpack(">H", data[i + 2:i + 4])[0]
        seg = data[i + 4:i + 2 + size]
        if marker == 0xE2 and seg[:12] == b"ICC_PROFILE\0" and len(seg) > 14:
            chunks[seg[12]] = seg[14:]
        i += 2 + size
    return b"".join(chunks[k] for k in sorted(chunks)) or None


def _png_icc(data: bytes) -> bytes | None:
    i = 8
    while i + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[i:i + 8])
        if kind == b"iCCP":
            body = data[i + 8:i + 8 + length]
            name_end = body.index(b"\0")
            try:
                return zlib.decompress(body[name_end + 2:])
            except zlib.error:
                return None
        if kind in (b"IDAT", b"IEND"):
            return None
        i += 12 + length
    return None


# ---- writing ----------------------------------------------------------------------------

def _xyz(v) -> bytes:
    return b"XYZ \0\0\0\0" + b"".join(struct.pack(">i", round(float(x) * 65536)) for x in v)


def rgb_profile(description: str, to_xyz_d65: np.ndarray, trc: bytes,
                colorants_d50: np.ndarray | None = None) -> bytes:
    """An ICC v2 RGB display profile from a D65 RGB->XYZ matrix (columns = primaries) and
    one tone-curve tag shared by the three channels."""
    cols = colorants_d50 if colorants_d50 is not None else D65_TO_D50 @ to_xyz_d65
    text = description.encode("latin-1", "replace") + b"\0"
    desc = (b"desc\0\0\0\0" + struct.pack(">I", len(text)) + text
            + struct.pack(">II", 0, 0) + struct.pack(">HB", 0, 0) + b"\0" * 67)
    cprt = b"text\0\0\0\0" + b"No copyright, use freely\0"
    tags = [(b"desc", desc), (b"cprt", cprt), (b"wtpt", _xyz(D50_XYZ)),
            (b"rXYZ", _xyz(cols[:, 0])), (b"gXYZ", _xyz(cols[:, 1])),
            (b"bXYZ", _xyz(cols[:, 2])), (b"rTRC", trc), (b"gTRC", trc), (b"bTRC", trc)]
    table_len = 4 + 12 * len(tags)
    offset = 128 + table_len
    table, body, placed = struct.pack(">I", len(tags)), b"", {}
    for sig, blob in tags:
        if blob not in placed:
            placed[blob] = offset + len(body)
            body += blob + b"\0" * (-len(blob) % 4)
        table += sig + struct.pack(">II", placed[blob], len(blob))
    size = 128 + table_len + len(body)
    header = (struct.pack(">I", size) + b"\0\0\0\0" + struct.pack(">I", 0x02100000)
              + b"mntrRGB XYZ " + struct.pack(">6H", 2026, 1, 1, 0, 0, 0) + b"acsp"
              + b"\0" * 4 + struct.pack(">I", 0) + b"\0" * 8 + b"\0" * 8
              + struct.pack(">I", 0) + b"".join(struct.pack(">i", round(v * 65536))
                                                for v in D50_XYZ)
              + b"\0" * 4 + b"\0" * 16 + b"\0" * 28)
    assert len(header) == 128, len(header)
    return header + table + body
