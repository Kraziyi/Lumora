"""JPEG with a gain map (Ultra HDR and ISO 21496-1): an ordinary JPEG that HDR screens can
brighten in the highlights (issue #130).

The file is the normal picture followed by a small grey JPEG that says how many stops brighter
each area may be shown. Software that does not know gain maps shows the normal picture,
unchanged. Built by hand from the published formats; no library needed.
"""

from __future__ import annotations

import struct

import cv2
import numpy as np

MAX_STOPS = 2.0  # how much brighter than paper white the highlights may get
MIN_STOPS = 0.1  # less than this is not worth a gain map
OFFSET = 1 / 64  # keeps the ratio finite in black areas (the format's usual value)
_ISO = b"urn:iso:std:iso:ts:21496:-1\0"
_NS = ('xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0"')


def highlight_stops(img: np.ndarray, params, meta: dict | None = None) -> np.ndarray:
    """Stops of brightness, 0..MAX_STOPS, that the picture's base tone curve (or white itself)
    took from the highlights of the linear image `img`, in the geometry of the export."""
    from lumora.core.color import luminance
    from lumora.core.params import BaseParams, EditParams
    from lumora.single.base import (
        _MID,
        SHOULDER_KNEE,
        TOE_CONTRAST,
        _shoulder,
        camera_baseline,
        camera_table,
        resolve_profile,
    )
    from lumora.single.render import render

    y = np.maximum(luminance(img), 1e-6) * np.float32(2.0 ** params.tone.exposure_ev)
    if resolve_profile(params.base, meta) == "linear":
        gain = np.maximum(y, 1.0)
    elif resolve_profile(params.base, meta) == "camera":
        # against the scene at the brightness the curve gives middle grey
        table = camera_table(params.base)
        y = y * np.float32(2.0 ** camera_baseline(params.base, meta))
        mid = (np.searchsorted(table, _MID) / (len(table) - 1)) ** 2
        x = np.sqrt(np.clip(y, 0, 1)) * (len(table) - 1)
        shown = np.maximum(table[(x + 0.5).astype(np.uint16)], 1e-6)
        gain = np.where(shown > _MID, y * (_MID / mid) / shown, 1.0)
    else:
        ev = params.base.baseline_exposure_ev
        ev = float((meta or {}).get("baseline_exposure_ev", 0.0)) if ev is None else ev
        y = y * np.float32(2.0 ** ev)
        y = y * np.power(y / _MID, TOE_CONTRAST)
        gain = y / np.minimum(_shoulder(y, SHOULDER_KNEE), 1.0)
    stops = np.clip(np.log2(np.maximum(gain, 1.0)), 0, MAX_STOPS).astype(np.float32)
    lens = params.lens
    profile = lens.profile and lens.profile.model_copy(update={"vignetting_ev": (0.0,)})
    shape = EditParams(base=BaseParams(profile="linear"), geometry=params.geometry,
                       lens=lens.model_copy(update={
                           "profile": profile, "vignetting": 0.0, "defringe_purple": 0.0,
                           "defringe_green": 0.0, "defringe_mask": None}))
    grey = np.repeat((stops / MAX_STOPS)[..., None], 3, axis=2)
    return np.clip(render(grey, shape, device="cpu")[..., 1], 0, 1) * MAX_STOPS


def limit_to_highlights(stops: np.ndarray, out: np.ndarray) -> np.ndarray:
    """No gain where the finished picture is not bright: areas the edit darkened stay dark."""
    from lumora.core.color import luminance

    t = np.clip((luminance(out) - 0.25) / 0.35, 0, 1)
    return stops * (t * t * (3 - 2 * t))


def _segment(marker: int, payload: bytes) -> bytes:
    return bytes((0xFF, marker)) + struct.pack(">H", len(payload) + 2) + payload


def _xmp(payload: str) -> bytes:
    return _segment(0xE1, b"http://ns.adobe.com/xap/1.0/\0" + payload.encode())


def _iso_metadata(stops: float) -> bytes:
    def frac(v: float) -> bytes:
        return struct.pack(">iI", round(v * 10000), 10000)

    # versions, flags (one channel, base picture's primaries), headroom of both renditions,
    # then min, max, gamma and the two offsets of the gain
    return (_ISO + struct.pack(">HHB", 0, 0, 0x40) + frac(0) + frac(stops)
            + frac(0) + frac(stops) + frac(1) + struct.pack(">iIiI", 1, 64, 1, 64))


def primary_xmp(gain_length: int) -> str:
    """rdf:Description for the normal picture, naming the gain map appended to it."""
    def item(semantic: str, more: str = "") -> str:
        return ('<rdf:li rdf:parseType="Resource"><Container:Item '
                f'Item:Semantic="{semantic}" Item:Mime="image/jpeg"{more}/></rdf:li>')

    length = f' Item:Length="{gain_length}"'
    return (f'<rdf:Description rdf:about="" {_NS} '
            'xmlns:Container="http://ns.google.com/photos/1.0/container/" '
            'xmlns:Item="http://ns.google.com/photos/1.0/container/item/">'
            f"<Container:Directory><rdf:Seq>{item('Primary')}"
            f"{item('GainMap', length)}"
            "</rdf:Seq></Container:Directory></rdf:Description>")


def gain_jpeg(stops: np.ndarray, peak: float) -> bytes:
    """The gain map: a grey JPEG at half size with its metadata."""
    h, w = stops.shape
    small = cv2.resize(stops, (max(1, (w + 1) // 2), max(1, (h + 1) // 2)),
                       interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", (np.clip(small / peak, 0, 1) * 255 + 0.5).astype(np.uint8),
                           [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("cannot encode the gain map")
    xmp = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
           'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           f'<rdf:Description rdf:about="" {_NS} hdrgm:GainMapMin="0" '
           f'hdrgm:GainMapMax="{peak:.4f}" hdrgm:Gamma="1" hdrgm:OffsetSDR="{OFFSET}" '
           f'hdrgm:OffsetHDR="{OFFSET}" hdrgm:HDRCapacityMin="0" '
           f'hdrgm:HDRCapacityMax="{peak:.4f}" hdrgm:BaseRenditionIsHDR="False"/>'
           "</rdf:RDF></x:xmpmeta>")
    data = enc.tobytes()
    return data[:2] + _xmp(xmp) + _segment(0xE2, _iso_metadata(peak)) + data[2:]


def join(primary: bytes, gain: bytes) -> bytes:
    """The normal JPEG (metadata already inside, see `primary_xmp`) and its gain map as one
    file, linked by a multi-picture (MPF) index."""
    pos = 2  # behind the leading metadata segments; the index counts from its own place
    while primary[pos] == 0xFF and 0xE0 <= primary[pos + 1] <= 0xEF:
        pos += 2 + struct.unpack(">H", primary[pos + 2:pos + 4])[0]
    iso = _segment(0xE2, _ISO + struct.pack(">HH", 0, 0))

    def index(total: int, offset: int) -> bytes:
        body = b"MM\0*" + struct.pack(">I", 8) + struct.pack(">H", 3)
        body += struct.pack(">HHI", 0xB000, 7, 4) + b"0100"
        body += struct.pack(">HHII", 0xB001, 4, 1, 2)
        body += struct.pack(">HHII", 0xB002, 7, 32, 8 + 2 + 36 + 4) + struct.pack(">I", 0)
        body += struct.pack(">IIIHH", 0x030000, total, 0, 0, 0)
        body += struct.pack(">IIIHH", 0, len(gain), offset, 0, 0)
        return _segment(0xE2, b"MPF\0" + body)

    size = len(index(0, 0))
    total = len(primary) + len(iso) + size
    tiff_at = pos + len(iso) + 4 + 4  # marker and length, "MPF\0"
    return (primary[:pos] + iso + index(total, total - tiff_at) + primary[pos:] + gain)
