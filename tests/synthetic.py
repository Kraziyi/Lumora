"""Deterministic synthetic test images. Pure NumPy, seeded, identical on every platform.

Use these for TDD property tests and as golden-test inputs. Never depend on real photos in
unit tests (they are not committed).
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def gradient_sky_scene(h: int = 96, w: int = 128, seed: int = 0) -> np.ndarray:
    """Blue gradient sky over textured warm ground, horizon at mid height."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    sky = np.dstack([0.2 * (1 - y), 0.3 * (1 - y), 0.6 * (1 - y)]) * np.ones((1, w, 1))
    tex = rng.uniform(0.05, 0.4, (h, w, 1)).astype(np.float32)
    ground = np.repeat(tex, 3, axis=2) * np.array([0.8, 0.7, 0.5], np.float32)
    m = (y > 0.5).astype(np.float32)[..., None]
    return (sky * (1 - m) + ground * m).astype(np.float32)


def gray_ramp(h: int = 16, w: int = 256, stops: float = 12.0) -> np.ndarray:
    """Horizontal ramp from -stops/2 to +stops/2 EV around middle grey (0.18)."""
    ev = np.linspace(-stops / 2, stops / 2, w, dtype=np.float32)
    row = 0.18 * np.power(2.0, ev)
    return np.repeat(np.repeat(row[None, :, None], h, axis=0), 3, axis=2).astype(np.float32)


def color_checker(patch: int = 8) -> np.ndarray:
    """4x6 grid of fixed linear colours (approximate ColorChecker-like values)."""
    colors = np.array([
        [0.18, 0.08, 0.05], [0.57, 0.32, 0.23], [0.11, 0.19, 0.33], [0.10, 0.15, 0.05],
        [0.25, 0.22, 0.43], [0.14, 0.51, 0.42], [0.69, 0.20, 0.03], [0.06, 0.10, 0.39],
        [0.55, 0.09, 0.12], [0.10, 0.04, 0.14], [0.35, 0.50, 0.04], [0.77, 0.36, 0.02],
        [0.02, 0.05, 0.28], [0.05, 0.29, 0.07], [0.45, 0.03, 0.04], [0.85, 0.57, 0.01],
        [0.51, 0.08, 0.30], [0.00, 0.23, 0.38], [0.89, 0.89, 0.89], [0.58, 0.58, 0.58],
        [0.36, 0.36, 0.36], [0.19, 0.19, 0.19], [0.09, 0.09, 0.09], [0.03, 0.03, 0.03],
    ], np.float32).reshape(4, 6, 3)
    return np.repeat(np.repeat(colors, patch, axis=0), patch, axis=1)


def star_field(h: int = 128, w: int = 128, n: int = 60, fwhm: float = 2.5,
               sky: float = 0.02, seed: int = 0) -> np.ndarray:
    """Gaussian stars on a flat background with mild noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w), sky, np.float32)
    sigma = fwhm / 2.355
    for _ in range(n):
        cy, cx = rng.uniform(4, h - 4), rng.uniform(4, w - 4)
        amp = rng.uniform(0.05, 0.9)
        img += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2))
    img += rng.normal(0, 0.002, img.shape).astype(np.float32)
    return np.repeat(np.clip(img, 0, None)[..., None], 3, axis=2).astype(np.float32)


# ---- synthetic RAW containers (no real photos in tests) ---------------------------------

def write_synthetic_dng(path, scene_xyz: np.ndarray, cam_from_xyz: np.ndarray,
                        neutral=(1.0, 1.0, 1.0), crop=None, black: int = 512,
                        white: int = 16383, sensor=None, exif: dict | None = None,
                        active=None, orientation: int = 1) -> None:
    """Write a minimal Bayer (RGGB) DNG that LibRaw can decode.

    scene_xyz: H x W x 3 scene colours in CIE XYZ (D65-relative, Y of white = 1).
    cam_from_xyz: 3x3 camera matrix (DNG ColorMatrix1, calibrated for D65).
    neutral: AsShotNeutral, the camera's raw response to the scene white.
    crop: (left, top, width, height) DefaultCrop, counted from the lit area (or the whole
    sensor without `active`); pixels outside it are written black.
    active: (left, top, width, height) of the lit part of the sensor.
    orientation: how to turn the picture upright, as in EXIF.
    sensor: function(raw counts, float) -> raw counts, to add what a real sensor and lens do.
    exif: exposure_time, f_number, focal_length (numbers), iso, when ("Y:m:d H:M:S").
    """
    import tifffile

    h, w, _ = scene_xyz.shape
    cam = scene_xyz.reshape(-1, 3) @ np.asarray(cam_from_xyz, np.float64).T
    # normalise so that the scene white (D65 XYZ) produces `neutral`
    d65 = np.array([0.95047, 1.0, 1.08883])
    white_cam = np.asarray(cam_from_xyz) @ d65
    cam = cam / white_cam * np.asarray(neutral)
    cam = np.clip(cam.reshape(h, w, 3) * 0.8, 0, 1)
    cfa = np.empty((h, w))
    cfa[0::2, 0::2] = cam[0::2, 0::2, 0]
    cfa[0::2, 1::2] = cam[0::2, 1::2, 1]
    cfa[1::2, 0::2] = cam[1::2, 0::2, 1]
    cfa[1::2, 1::2] = cam[1::2, 1::2, 2]
    data = black + cfa * (white - black)
    if sensor is not None:
        data = np.clip(sensor(data), 0, white)
    data = data.astype(np.uint16)

    def srat(vals, den=10000):
        return tuple(v for x in vals for v in (int(round(x * den)), den))

    tags = [
        (50706, "B", 4, (1, 4, 0, 0), True),  # DNGVersion
        (50708, "s", 0, "Lumora Synthetic", True),  # UniqueCameraModel
        (33421, "H", 2, (2, 2), True),  # CFARepeatPatternDim
        (33422, "B", 4, (0, 1, 1, 2), True),  # CFAPattern RGGB
        (50714, "H", 1, black, True),  # BlackLevel
        (50717, "H", 1, white, True),  # WhiteLevel
        (50721, "2i", 9, srat(np.asarray(cam_from_xyz).ravel()), True),  # ColorMatrix1
        (50778, "H", 1, 21, True),  # CalibrationIlluminant1 = D65
        (50728, "2I", 3, srat(neutral), True),  # AsShotNeutral
        (271, "s", 0, "Lumora", True),
        (272, "s", 0, "Synthetic", True),
    ]
    if crop is not None:
        x, y, cw, ch = crop
        x0, y0 = active[:2] if active is not None else (0, 0)
        mask = np.ones((h, w), bool)
        mask[y0 + y:y0 + y + ch, x0 + x:x0 + x + cw] = False
        data[mask] = black
        tags += [(50719, "2I", 2, (x, 1, y, 1), True), (50720, "2I", 2, (cw, 1, ch, 1), True)]
    if active is not None:
        ax, ay, aw, ah = active
        tags.append((50829, "I", 4, (ay, ax, ay + ah, ax + aw), True))  # ActiveArea
    if orientation != 1:
        tags.append((274, "H", 1, orientation, True))
    if exif:
        tags.append((34666, "I", 1, 0, True))  # stands in for ExifIFD, see _append_exif
    tifffile.imwrite(str(path), data, photometric=32803, extratags=tags, subfiletype=0)
    if exif:
        _append_exif(path, exif)


def _append_exif(path, exif: dict) -> None:
    """Write an EXIF block at the end of a TIFF whose tag 34666 keeps the place of
    ExifIFD (34665), which tifffile does not write."""
    import struct

    import tifffile

    def ratio(v):
        return round(v * 1000), 1000

    entries = [(tag, typ, ratio(exif[k]) if typ == 5 else exif[k]) for tag, typ, k in (
        (0x829A, 5, "exposure_time"), (0x829D, 5, "f_number"), (0x8827, 3, "iso"),
        (0x9003, 2, "when"), (0x920A, 5, "focal_length")) if k in exif]
    with tifffile.TiffFile(str(path)) as tif:
        tag = tif.pages[0].tags[34666]
        entry, at = tag.offset, tag.valueoffset
    with open(path, "r+b") as fh:
        start = fh.seek(0, 2)
        start += start % 2
        fh.seek(start)
        fh.write(_tiff_ifd(entries, start)[8:])  # without the file header
        fh.seek(at)
        fh.write(struct.pack("<I", start))
        fh.seek(entry)
        fh.write(struct.pack("<H", 34665))


def _tiff_ifd(entries: list[tuple[int, int, object]], start: int = 8) -> bytes:
    """Little-endian TIFF with one IFD. entries: (tag, type, value); types 2, 3, 5 only.
    start: where in the file the IFD will stand."""
    import struct

    n = len(entries)
    data_off = start + 2 + 12 * n + 4
    head, tail = b"", b""
    for tag, typ, val in sorted(entries):
        if typ == 2:
            raw = str(val).encode() + b"\0"
            count = len(raw)
        elif typ == 3:
            raw, count = struct.pack("<H", val), 1
        else:  # 5 = RATIONAL
            num, den = val
            raw, count = struct.pack("<II", num, den), 1
        if len(raw) <= 4:
            field = raw.ljust(4, b"\0")
        else:
            field = struct.pack("<I", data_off + len(tail))
            tail += raw
        head += struct.pack("<HHI", tag, typ, count) + field
    return b"II*\0" + struct.pack("<I", 8) + struct.pack("<H", n) + head + b"\0\0\0\0" + tail


def write_synthetic_cr3(path, make="Canon", model="EOS R8", exposure=(1, 250),
                        f_number=(56, 10), iso=400, focal=(35, 1),
                        when="2026:12:01 17:30:00", lens="RF24-105mm F4 L IS USM") -> None:
    """Minimal ISO-BMFF container shaped like a Canon CR3 header (metadata only, no image)."""
    import struct

    def box(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", 8 + len(payload)) + kind + payload

    cmt1 = _tiff_ifd([(0x010F, 2, make), (0x0110, 2, model)])
    cmt2 = _tiff_ifd([(0x829A, 5, exposure), (0x829D, 5, f_number), (0x8827, 3, iso),
                      (0x9003, 2, when), (0x920A, 5, focal), (0xA434, 2, lens)])
    canon_uuid = bytes.fromhex("85c0b687820f11e08111f4ce462b6a48")
    uuid_box = box(b"uuid", canon_uuid + box(b"CMT1", cmt1) + box(b"CMT2", cmt2))
    data = box(b"ftyp", b"crx \x00\x00\x00\x01crx isom") + box(b"moov", uuid_box)
    with open(path, "wb") as fh:
        fh.write(data)


# ---- multi-image sets ---------------------------------------------------------------------

def hdr_scene(h: int = 96, w: int = 128, seed: int = 0) -> np.ndarray:
    """High dynamic range scene: textured dim land, mid-tone sky, a sun disc ~20x brighter."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 0.02 + 0.18 * xx / (w - 1)
    tex = rng.uniform(0.7, 1.3, (h, w)).astype(np.float32)
    lum = np.where(yy > h * 0.6, base * tex * 0.5, base + 0.03)
    sun = ((yy - h * 0.2) ** 2 + (xx - w * 0.8) ** 2) < (h * 0.06) ** 2
    lum = np.where(sun, 3.0, lum)
    tint = np.array([0.9, 1.0, 1.15], np.float32)
    return (lum[..., None] * tint).astype(np.float32)


def bracket(scene: np.ndarray, exposures: list[float], noise: float = 0.0005,
            movers: list[tuple[int, int]] | None = None, mover_size: int = 10,
            mover_value: float = 0.01, seed: int = 0) -> list[np.ndarray]:
    """Clipped linear exposures of `scene`. movers[i] = (y, x) of a dark square in frame i
    (a bird, a walker), to test ghost removal."""
    rng = np.random.default_rng(seed)
    out = []
    for i, t in enumerate(exposures):
        s = scene.copy()
        if movers is not None:
            y, x = movers[i]
            s[y:y + mover_size, x:x + mover_size] = mover_value
        f = s * t + rng.normal(0, noise, s.shape).astype(np.float32)
        out.append(np.clip(f, 0, 1).astype(np.float32))
    return out


def detail_scene(h: int = 128, w: int = 160, seed: int = 0) -> np.ndarray:
    """Fine texture everywhere (a macro subject): good for sharpness and alignment tests."""
    import cv2

    rng = np.random.default_rng(seed)
    noise = rng.uniform(0, 1, (h // 2, w // 2, 3)).astype(np.float32)
    tex = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shade = 0.15 + 0.25 * (xx / w) + 0.1 * np.sin(yy / 9.0)
    return np.clip(shade[..., None] * (0.4 + 0.9 * tex), 0, 1).astype(np.float32)


def focus_bracket(scene: np.ndarray, n: int = 3, sigma: float = 3.0,
                  scales: list[float] | None = None) -> list[np.ndarray]:
    """n frames, frame i sharp in vertical band i and blurred elsewhere (more with distance
    from its band). scales[i] magnifies frame i about the centre (focus breathing)."""
    import cv2

    h, w = scene.shape[:2]
    band = w / n
    xx = np.arange(w, dtype=np.float32)[None, :, None]
    out = []
    for i in range(n):
        dist = np.abs((xx + 0.5) / band - (i + 0.5))  # in bands
        blur1 = cv2.GaussianBlur(scene, (0, 0), sigma)
        blur2 = cv2.GaussianBlur(scene, (0, 0), sigma * 2)
        a = np.clip(dist - 0.5, 0, 1)  # 0 inside the band
        b = np.clip(dist - 1.5, 0, 1)
        f = scene * (1 - a) + blur1 * a
        f = f * (1 - b) + blur2 * b
        if scales is not None and scales[i] != 1.0:
            m = cv2.getRotationMatrix2D((w / 2, h / 2), 0, scales[i])
            f = cv2.warpAffine(f, m, (w, h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT)
        out.append(f.astype(np.float32))
    return out


def night_focus_pair(h: int = 480, w: int = 720, scale: float = 1.002,
                     shift: tuple[float, float] = (3.3, -2.1), star_shift: float = 9.0,
                     gain: float = 0.6, noise: float = 0.0006, seed: int = 0,
                     parallax: float = 0.0, person: bool = True
                     ) -> tuple[list[np.ndarray], dict]:
    """Two night frames of one place, minutes apart: frame 0 focused far in ambient light,
    frame 1 focused near with a lamp on the ground, a different exposure, moved stars and a
    person in front of the skyline who is not in frame 0.

    Frame 1 is magnified by `scale` about the centre (focus breathing) and shifted.
    parallax: the left half of the ground moves this many px down and the right half up.
    person=False: the same pair with nobody in it (`subject` is still returned).
    Returns the frames and the truth: `warp` (2x3, frame 0 -> frame 1 coordinates), `ground`
    (static area, frame 0), `shared` (ground no lamp reaches, frame 0), `lamp` (its light on
    frame 0's ground, >= 1), `far` / `near` (zones sharp in frame 0 / 1) and `subject` (the
    person, in frame 1's own pixels)."""
    import cv2

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    skyline = 0.38 * h + 14 * np.sin(xx / 70.0) + 5 * np.sin(xx / 13.0)
    ground = yy > skyline
    tex = np.zeros((h, w), np.float32)
    for cell, amp in ((3, 1.0), (9, 0.8), (40, 0.6)):
        grid = rng.uniform(-1, 1, (h // cell + 2, w // cell + 2)).astype(np.float32)
        tex += amp * cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    albedo = (0.02 * np.exp(0.45 * tex))[..., None] * np.array([1.2, 1.0, 0.7], np.float32)
    far, near = yy < 0.66 * h, yy >= 0.66 * h

    def stars(dx: float) -> np.ndarray:
        sky = np.full((h, w), 0.012, np.float32)
        r = np.random.default_rng(seed + 1)
        for _ in range(90):
            x, y, a = r.uniform(0, w) + dx, r.uniform(0, 0.5 * h) + 0.4 * dx, r.uniform(0.05, 0.6)
            sky += a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.1**2))
        return np.repeat(sky[..., None], 3, axis=2)

    def soft(img: np.ndarray, sigma: float, where: np.ndarray) -> np.ndarray:
        return np.where(where[..., None], cv2.GaussianBlur(img, (0, 0), sigma), img)

    def add_noise(img: np.ndarray) -> np.ndarray:
        return np.clip(img + rng.normal(0, noise, img.shape), 0, None).astype(np.float32)

    g3 = ground[..., None]
    frame0 = np.where(g3, soft(albedo, 2.5, near), stars(0.0))

    lamp = 1 + 5 * np.exp(-((xx - 0.5 * w) / (0.16 * w)) ** 2 - ((yy - 0.75 * h) / (0.2 * h)) ** 2)
    lit = albedo * lamp[..., None]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 0, scale)
    m[:, 2] += shift

    def moved(img: np.ndarray) -> np.ndarray:
        if not parallax:
            return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REFLECT)
        halves = []
        for d in (parallax, -parallax):
            md = m.copy()
            md[1, 2] += d
            halves.append(cv2.warpAffine(img, md, (w, h), flags=cv2.INTER_CUBIC,
                                         borderMode=cv2.BORDER_REFLECT))
        left = xx < w / 2
        return np.where(left[..., None] if img.ndim == 3 else left, *halves)

    g1 = moved(ground.astype(np.float32))[..., None] > 0.5
    frame1 = np.where(g1, moved(soft(lit, 2.5, far)), stars(star_shift))
    # the person: dark body with a light hat, the head above the skyline
    cx = 0.34 * w
    body = (np.abs(xx - cx) < 0.045 * w) & (yy > 0.42 * h) & (yy < 0.86 * h)
    head = np.hypot(xx - cx, yy - 0.37 * h) < 0.06 * h
    hat = head & (yy < 0.36 * h)
    cloth = (1 + 0.3 * np.sin(xx / 2.0) * np.sin(yy / 2.5))[..., None]
    figure = np.where(hat[..., None], 0.09, 0.006) * cloth * np.ones(3, np.float32)
    subject = body | head
    frame1 = np.where(subject[..., None] & person, figure, frame1) * gain
    truth = {"warp": m.astype(np.float32), "ground": ground.astype(np.float32),
             "shared": (ground & (lamp < 1.02)).astype(np.float32), "lamp": lamp,
             "far": ground & far, "near": ground & near,
             "subject": subject.astype(np.float32), "gain": gain}
    return [add_noise(frame0), add_noise(frame1)], truth


def night_sequence(n: int = 6, h: int = 120, w: int = 160, n_stars: int = 120,
                   fwhm: float = 2.5, rot_deg: float = 0.15, shift=(1.2, 0.6),
                   noise: float = 0.004, sky: float = 0.02, seed: int = 0,
                   horizon: bool = True) -> tuple[list[np.ndarray], np.ndarray]:
    """Untracked night sequence: stars rotate/shift a little per frame above a static,
    dark, textured foreground with a wavy horizon. Returns (frames, true sky mask)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # stars live on a larger canvas so motion never empties the frame
    sx = rng.uniform(-0.3 * w, 1.3 * w, n_stars)
    sy = rng.uniform(-0.3 * h, 1.3 * h, n_stars)
    amp = rng.uniform(0.03, 0.6, n_stars) ** 1.5
    sigma = fwhm / 2.355
    hz = (h * 0.62 + 6 * np.sin(xx[0] / 17.0)).astype(np.float32) if horizon else None
    mask = (yy < hz[None, :]).astype(np.float32) if horizon else np.ones((h, w), np.float32)
    tex = (0.006 + 0.01 * rng.uniform(0, 1, (h, w))).astype(np.float32)
    c = np.array([w / 2, h / 2])
    frames = []
    for i in range(n):
        a = np.deg2rad(rot_deg * i)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        p = (np.stack([sx, sy], 1) - c) @ rot.T + c + np.array(shift) * i
        img = np.full((h, w), sky, np.float32)
        for (x, y), am in zip(p, amp, strict=True):
            if -5 < x < w + 5 and -5 < y < h + 5:
                x0, x1 = max(int(x) - 6, 0), min(int(x) + 7, w)
                y0, y1 = max(int(y) - 6, 0), min(int(y) + 7, h)
                if x0 < x1 and y0 < y1:
                    img[y0:y1, x0:x1] += am * np.exp(
                        -((yy[y0:y1, x0:x1] - y) ** 2 + (xx[y0:y1, x0:x1] - x) ** 2)
                        / (2 * sigma**2))
        img = img * mask + tex * (1 - mask)
        img = img + rng.normal(0, noise, img.shape).astype(np.float32)
        rgb = np.clip(img, 0, None)[..., None] * np.array([0.9, 1.0, 1.1], np.float32)
        frames.append(rgb.astype(np.float32))
    return frames, mask


def night_arch(n: int = 8, h: int = 240, w: int = 320, n_stars: int = 1500, noise: float = 0.002,
               seed: int = 0) -> tuple[list[np.ndarray], np.ndarray]:
    """Stars turning behind a brown rock wall that rises on the right and has an opening with
    sky in it. Returns (frames, true sky 0/1)."""
    sky, _ = night_sequence(n, h, w, n_stars, fwhm=2.0, rot_deg=1.0, shift=(3.0, 1.5),
                            noise=noise, sky=0.03, seed=seed, horizon=False)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge = h * (0.45 - 0.3 * np.clip((xx - 0.7 * w) / (0.3 * w), 0, 1) ** 2)
    hole = ((xx - 0.4 * w) / (0.16 * w)) ** 2 + ((yy - 0.7 * h) / (0.13 * h)) ** 2 < 1
    mask = ((yy < edge) | hole).astype(np.float32)
    rng = np.random.default_rng(seed + 1)
    tex = cv2.GaussianBlur(rng.uniform(0.5, 1.5, (h, w)).astype(np.float32), (0, 0), 1.5)
    rock = tex[..., None] * np.array([0.036, 0.026, 0.016], np.float32)
    out = []
    for f in sky:
        grain = rng.normal(0, noise, f.shape).astype(np.float32)
        out.append(np.where(mask[..., None] > 0, f, np.clip(rock + grain, 0, None)))
    return out, mask


def add_streak(frame: np.ndarray, p0: tuple[float, float], p1: tuple[float, float],
               peak: float = 0.5, width: float = 1.5, blinks: int = 0,
               taper: bool = True) -> np.ndarray:
    """Add a straight streak from p0 to p1 ((x, y) pixels) to a linear frame.

    taper=True: brightness rises then fades (meteor). blinks > 0: that many evenly spaced
    bright dots on a faint line (aircraft strobes)."""
    h, w = frame.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    length = float(np.hypot(dx, dy))
    t = ((xx - x0) * dx + (yy - y0) * dy) / max(length**2, 1e-9)
    dist = np.abs((xx - x0) * dy - (yy - y0) * dx) / max(length, 1e-9)
    inside = (t >= 0) & (t <= 1)
    cross = np.exp(-(dist**2) / (2 * (width / 2.355) ** 2))
    if blinks:
        along = 0.15 + 0.85 * (np.cos(2 * np.pi * t * blinks) > 0.9)
    elif taper:
        along = np.clip(np.sin(np.pi * np.clip(t, 0, 1)), 0, 1) ** 0.7
    else:
        along = np.ones_like(t)
    add = (peak * cross * along * inside).astype(np.float32)
    return (frame + add[..., None] * np.array([0.8, 1.0, 0.9], np.float32)).astype(np.float32)


def timelapse_sequence(n: int = 40, scene_drop_ev: float = 6.0, step_ev: float = 1 / 3,
                       flicker_ev: float = 0.08, jitter_px: float = 1.5, h: int = 72,
                       w: int = 96, seed: int = 0) -> tuple[list[np.ndarray], np.ndarray,
                                                            np.ndarray]:
    """Day-to-night ('holy grail') timelapse.

    The scene darkens by `scene_drop_ev` stops; the camera opens up in `step_ev` steps to
    keep the exposure near constant (visible jumps), plus random flicker and camera jitter.
    Returns (frames, capture EV per frame (higher = less light), true scene log2 brightness).
    """
    import cv2

    rng = np.random.default_rng(seed)
    base = gradient_sky_scene(h + 8, w + 8, seed)
    scene = -scene_drop_ev * np.linspace(0, 1, n) ** 1.3
    ev = np.zeros(n)
    cur = 0.0
    for i in range(n):  # camera follows the scene in discrete steps (lags behind)
        while scene[i] + cur > step_ev * 0.99 or scene[i] + cur < -step_ev * 1.5:
            cur += step_ev if scene[i] + cur < 0 else -step_ev
        ev[i] = -cur
    frames = []
    for i in range(n):
        gain = 2.0 ** (scene[i] - ev[i] + rng.normal(0, flicker_ev))
        dx, dy = rng.normal(0, jitter_px, 2)
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(base, m, (w + 8, h + 8), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT)
        frames.append((shifted[4:-4, 4:-4] * gain).astype(np.float32))
    return frames, ev, scene


def milky_way_scene(h: int = 120, w: int = 160, seed: int = 0, gradient: float = 0.06,
                    band: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Night sky with stars, a broad diagonal Milky Way band and a light-pollution gradient
    rising towards the bottom-left. Returns (image, band layer, gradient layer)."""
    import cv2

    stars = star_field(h, w, n=150, fwhm=2.5, sky=0.02, seed=seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.abs((xx / w - 0.15) - (yy / h) * 0.9) / 0.18  # distance from the band axis
    rng = np.random.default_rng(seed + 1)
    tex = cv2.GaussianBlur(rng.uniform(0.6, 1.4, (h, w)).astype(np.float32), (0, 0), 3)
    band_l = (band * np.exp(-d**2) * tex)[..., None] * np.array([1.0, 0.95, 0.85], np.float32)
    grad = (gradient * ((1 - xx / w) * 0.5 + (yy / h) * 0.8))[..., None] \
        * np.array([1.2, 1.0, 0.7], np.float32)
    return (stars + band_l + grad).astype(np.float32), band_l.astype(np.float32), \
        grad.astype(np.float32)


def power_law_sky(h: int = 240, w: int = 320, n: int = 120, fwhm: float = 3.0,
                  texture: float = 0.15, noise: float = 0.0005, max_amp: float = 1.5,
                  seed: int = 0, grid: bool = False
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stars with power-law brightness (many faint, few bright) and their own colours on a
    textured sky. Sizes follow `fwhm`, so the same seed at twice the size and twice the fwhm
    is the same scene. `grid` puts the stars on a jittered grid, so that none overlap.
    Returns (image, the sky without stars, stars as rows of x, y, amplitude)."""
    import cv2

    rng = np.random.default_rng(seed)
    unit = fwhm / 3.0
    lh, lw = round(h / unit), round(w / unit)  # texture drawn at fwhm 3, then resized
    tex = sum(cv2.GaussianBlur(rng.normal(0, 1, (lh, lw)).astype(np.float32), (0, 0), s) * s
              for s in (3.0, 6.0, 12.0)) * 1.2
    tex = cv2.resize(tex, (w, h), interpolation=cv2.INTER_LINEAR)
    amp = np.minimum(0.02 * rng.uniform(0, 1, n) ** (-1 / 1.2), max_amp)
    colour = rng.uniform(0.7, 1.3, (n, 3)).astype(np.float32)
    colour /= colour.mean(axis=1, keepdims=True)
    if grid:
        cols = int(np.ceil(np.sqrt(n * w / h)))
        rows = int(np.ceil(n / cols))
        cell = rng.permutation(rows * cols)[:n]
        x = (cell % cols + 0.5 + rng.uniform(-0.1, 0.1, n)) / cols
        y = (cell // cols + 0.5 + rng.uniform(-0.1, 0.1, n)) / rows
    else:
        x, y = rng.uniform(0.04, 0.96, n), rng.uniform(0.04, 0.96, n)
    x, y = x * w, y * h
    sky = 0.05 * (1 + texture * tex)[..., None] * np.array([1.0, 0.95, 0.85], np.float32)
    sky = sky + rng.normal(0, noise, (h, w, 3)).astype(np.float32)
    img = sky.copy()
    r, sigma = int(np.ceil(5 * fwhm)), fwhm / 2.355
    for xi, yi, a, c in zip(x, y, amp, colour, strict=True):
        y0, x0 = max(0, int(yi) - r), max(0, int(xi) - r)
        yy, xx = np.mgrid[y0:min(h, int(yi) + r + 1), x0:min(w, int(xi) + r + 1)]
        g = a * np.exp(-((yy - yi) ** 2 + (xx - xi) ** 2) / (2 * sigma**2))
        img[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] += (g[..., None] * c).astype(np.float32)
    return img.astype(np.float32), sky.astype(np.float32), np.column_stack([x, y, amp])


def pano_world(h: int = 720, w: int = 1440, seed: int = 0) -> np.ndarray:
    """Equirectangular scene (360 x 180 degrees) with features at several scales: random
    shapes over a smooth sky-to-ground shade, for panorama tests."""
    import cv2

    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    img = np.broadcast_to(0.08 + 0.25 * yy * np.array([0.9, 1.0, 1.1], np.float32),
                          (h, w, 3)).copy()
    for _ in range(4000):
        c = rng.uniform(0.02, 0.9, 3).tolist()
        x, y = int(rng.uniform(0, w)), int(rng.uniform(0.1 * h, 0.9 * h))
        r = int(rng.uniform(2, 9))
        if rng.uniform() < 0.5:
            cv2.circle(img, (x, y), r, c, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (x - r, y - r // 2), (x + r, y + r // 2), c, -1, cv2.LINE_AA)
    tex = cv2.resize(rng.uniform(0.6, 1.4, (h // 3, w // 3, 1)).astype(np.float32), (w, h),
                     interpolation=cv2.INTER_CUBIC)
    return np.clip(img * tex[..., None] if tex.ndim == 2 else img * tex, 0, 1).astype(
        np.float32)


def pano_frames(world: np.ndarray, yaws_deg: list[float], pitch_deg: float = 0.0,
                hfov_deg: float = 50.0, size: tuple[int, int] = (180, 240),
                gains: list[float] | None = None) -> tuple[list[np.ndarray], float]:
    """Pinhole views of an equirectangular `world` from a camera rotating about its centre.
    Returns (frames, focal length in px)."""
    import cv2

    hh, ww = size
    f = (ww / 2) / np.tan(np.deg2rad(hfov_deg) / 2)
    v, u = np.mgrid[0:hh, 0:ww].astype(np.float64)
    rays = np.stack([(u - ww / 2 + 0.5) / f, (v - hh / 2 + 0.5) / f, np.ones_like(u)], -1)
    p = np.deg2rad(pitch_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    out = []
    H, W = world.shape[:2]
    for i, yaw in enumerate(yaws_deg):
        a = np.deg2rad(yaw)
        ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        d = rays @ (ry @ rx).T
        lon = np.arctan2(d[..., 0], d[..., 2])
        lat = np.arctan2(d[..., 1], np.hypot(d[..., 0], d[..., 2]))
        mx = ((lon / (2 * np.pi) + 0.5) * W - 0.5).astype(np.float32)
        my = ((lat / np.pi + 0.5) * H - 0.5).astype(np.float32)
        img = cv2.remap(world, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        if gains is not None:
            img = img * gains[i]
        out.append(img.astype(np.float32))
    return out, float(f)


def night_landscape(h: int = 240, w: int = 320, seed: int = 0, horizon: float = 0.7,
                    step: float = 0.0, dome: float = 0.08, band: float = 0.0,
                    ground: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stars over dark, neutral, textured ground, with a warm light-pollution dome rising
    from the horizon in the lower-left corner of the sky.

    step: the right half of the horizon sits higher by step x h (taller trees). band:
    brightness of a lit, warm, horizontal cloud band just above the horizon. Returns
    (image, sky (bool H x W), dome layer (H x W x 3, zero on the ground)).
    """
    import cv2

    rng = np.random.default_rng(seed + 7)
    stars = star_field(h, w, n=max(60, h * w // 250), fwhm=2.5, sky=0.02, seed=seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    hz = np.full(w, horizon * h, np.float32)
    hz[w // 2:] -= step * h
    sky = yy < hz[None, :]
    base = horizon * h
    dome_l = (dome * np.exp(-((xx - 0.1 * w) / (0.35 * w)) ** 2
                            - ((yy - base) / (0.35 * h)) ** 2))[..., None] \
        * np.array([1.25, 1.0, 0.6], np.float32)
    band_l = (band * np.exp(-((yy - (base - 0.08 * h)) / (0.025 * h)) ** 2))[..., None] \
        * np.array([1.15, 1.0, 0.75], np.float32)
    tex = cv2.GaussianBlur(rng.uniform(0.5, 1.5, (h, w)).astype(np.float32), (0, 0), 1.5)
    ground_l = np.repeat((ground * tex + rng.normal(0, 0.001, (h, w))
                          .astype(np.float32))[..., None], 3, axis=2)
    s3 = sky[..., None]
    img = np.where(s3, stars + dome_l + band_l, np.clip(ground_l, 0, None))
    return img.astype(np.float32), sky, np.where(s3, dome_l, 0).astype(np.float32)


def emission_scene(h: int = 240, w: int = 320, seed: int = 0, nebula: float = 0.004,
                   noise: float = 0.002, cloud: float = 0.01, gradient: float = 0.01
                   ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """All-sky night frame for H-alpha tests: stars, a faint red emission nebula (red only,
    with inner structure), a warm star cloud and a warm light-pollution gradient whose
    colours are ordinary continuum (R = 2G - B exactly, so a continuum fit maps them to 0),
    plus noise. Returns (image, parts): 'nebula' (H x W red excess), 'guide' (0..1, a soft
    map of where the emission is, like a reprojected survey), 'cloud' (bool, warm cloud
    core), 'stars' (H x W x 3)."""
    import cv2

    rng = np.random.default_rng(seed + 11)
    stars = star_field(h, w, n=max(60, h * w // 300), fwhm=2.5, sky=0.0, seed=seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, r = 0.3 * w, 0.4 * h, 0.12 * w
    blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
    tex = cv2.GaussianBlur(rng.uniform(0.3, 1.7, (h, w)).astype(np.float32), (0, 0), r / 6)
    neb = (nebula * blob * tex).astype(np.float32)
    guide = np.clip(np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (1.6 * r) ** 2)))
                    * 1.6 - 0.25, 0, 1).astype(np.float32)
    ccx, ccy, cr = 0.75 * w, 0.55 * h, 0.12 * w
    cl = np.exp(-(((xx - ccx) ** 2 + (yy - ccy) ** 2) / (2 * cr * cr)))
    warm = np.array([1.0, 0.8, 0.6], np.float32)  # R = 2G - B
    lp = np.array([1.3, 1.0, 0.7], np.float32)  # R = 2G - B
    sky = 0.02 + (cloud * cl)[..., None] * warm + (gradient * yy / h)[..., None] * lp
    img = sky + stars
    img[..., 0] += neb
    img += rng.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, None).astype(np.float32), {
        "nebula": neb, "guide": guide, "cloud": cl > 0.6, "stars": stars}


def shower_sequence(radiant_xy: tuple[float, float], n_members: int = 10,
                    n_sporadic: int = 3, h: int = 240, w: int = 320, seed: int = 0
                    ) -> tuple[list[np.ndarray], list[tuple[float, float, float, float]],
                               list[bool]]:
    """Night sequence (no foreground) with meteors from a radiant at `radiant_xy` (pixels,
    may lie outside the frame) and sporadic meteors crossing that direction. Each meteor
    gets its own frame. Returns (frames, segments (x0, y0, x1, y1), is_member)."""
    rng = np.random.default_rng(seed + 5)
    n = n_members + n_sporadic
    frames, _ = night_sequence(n=n + 2, h=h, w=w, n_stars=160, horizon=False, seed=seed,
                               rot_deg=0.05, shift=(0.3, 0.2))
    rx, ry = radiant_xy
    segs, member = [], []
    order = rng.permutation(n)
    for k, idx in enumerate(order):
        is_m = idx < n_members
        for _ in range(200):  # a streak fully inside the frame
            cx, cy = rng.uniform(40, w - 40), rng.uniform(40, h - 40)
            away = np.arctan2(cy - ry, cx - rx)
            ang = away if is_m else away + np.radians(rng.choice([-1, 1]) * rng.uniform(55, 90))
            L = rng.uniform(45, 70)
            dx, dy = np.cos(ang) * L / 2, np.sin(ang) * L / 2
            p0, p1 = (cx - dx, cy - dy), (cx + dx, cy + dy)
            if all(5 < x < w - 5 for x in (p0[0], p1[0])) and \
                    all(5 < y < h - 5 for y in (p0[1], p1[1])) and \
                    np.hypot(cx - rx, cy - ry) > L:
                break
        f = k + 1
        frames[f] = add_streak(frames[f], p0, p1, peak=0.4)
        segs.append((p0[0], p0[1], p1[0], p1[1]))
        member.append(bool(is_m))
    return frames, segs, member


def background_scene(h: int = 240, w: int = 360, seed: int = 0, sky: float = 0.02,
                     dome: float = 0.04, vignette: float = 0.3, band: float = 0.03,
                     ground: float = 0.0) -> dict[str, np.ndarray]:
    """A stacked or stitched night sky for background extraction: flat sky, stars, a
    textured Milky Way band, a light-pollution dome rising steeply into the lower-right
    corner, all dimmed by a cos^4 vignette losing `vignette` of the light in the corners.
    ground > 0 adds a dark foreground over the bottom fifth (bit-exactness checks).
    Returns image, the band (as seen, vignetted), the clean sky (no dome, no vignette, with
    the band), the sky mask and the vignette field."""
    import cv2

    from lumora.single.background import vignette_field

    rng = np.random.default_rng(seed + 11)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    stars = star_field(h, w, n=h * w // 200, fwhm=2.5, sky=0.0, seed=seed)
    d = np.abs((xx / w - 0.7) + (yy / h) * 0.5) / 0.12  # top right to bottom left
    tex = cv2.GaussianBlur(rng.uniform(0.5, 1.5, (h, w)).astype(np.float32), (0, 0), 2)
    band_l = (band * np.exp(-d**2) * tex)[..., None] * np.array([1.0, 0.95, 0.85], np.float32)
    r = np.hypot((xx - w) / (0.45 * w), (yy - h) / (0.45 * h))
    dome_l = (dome * np.exp(-r**2 * 2))[..., None] * np.array([1.3, 1.0, 0.6], np.float32)
    clean = sky + stars + band_l
    v = vignette_field(h, w, vignette)[..., None]
    img = (clean + dome_l) * v
    mask = np.ones((h, w), np.float32)
    if ground > 0:
        mask[int(0.8 * h):] = 0
        g = ground * cv2.GaussianBlur(rng.uniform(0.5, 1.5, (h, w)).astype(np.float32),
                                      (0, 0), 1.5)
        img = np.where(mask[..., None] > 0, img, g[..., None])
    return {"image": img.astype(np.float32), "band": (band_l * v).astype(np.float32),
            "clean": clean.astype(np.float32), "sky": mask, "vignette": v[..., 0]}


def landscape_scene(h: int = 120, w: int = 160, seed: int = 0
                    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Gradient sky, a textured mountain ridge across the whole width and a lake below that
    mirrors the sky (blue, so colour alone cannot tell sky from water).

    Returns the linear image and boolean truth masks "sky", "mountain" and "water".
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    y = yy / (h - 1)
    ridge = 0.38 + 0.08 * np.sin(xx[0] / w * 2 * np.pi * 1.5 + seed) \
        + 0.04 * np.sin(xx[0] / w * 2 * np.pi * 4.3)
    shore = 0.68
    sky_t = (y < ridge[None, :])
    water_t = y >= shore
    mountain_t = ~sky_t & ~water_t
    sky = np.dstack([0.25 + 0.35 * y, 0.35 + 0.30 * y, 0.70 + 0.15 * y])
    tex = rng.uniform(0.04, 0.16, (h, w, 1)).astype(np.float32)
    rock = tex * np.array([0.9, 0.85, 0.6], np.float32)
    mirror_y = np.clip(2 * shore - y, 0, 1)  # reflection of the sky, darker and rippled
    refl = np.dstack([0.25 + 0.35 * mirror_y, 0.35 + 0.30 * mirror_y, 0.70 + 0.15 * mirror_y])
    refl = refl * (0.7 + 0.05 * np.sin(yy * 1.7)[..., None])
    img = np.where(sky_t[..., None], sky, np.where(water_t[..., None], refl, rock))
    return img.astype(np.float32), {"sky": sky_t, "mountain": mountain_t, "water": water_t}


def portrait_scene(h: int = 256, w: int = 256, roll_deg: float = 0.0, open_mouth: bool = False,
                   seed: int = 0, light_ev: float | None = None, blotches: float = 0.0,
                   hotspot: bool = False, blemishes: int = 0, mole: bool = False,
                   wrinkle: bool = False, pores: float = 0.0, under_eye: float = 0.0,
                   stray_hairs: int = 0, freckles: int = 0, long_hair: bool = False,
                   backdrop: tuple[float, float, float] | None = None,
                   smile_lines: float = 0.0, brow_arc: bool = False
                   ) -> tuple[np.ndarray, dict]:
    """A head-and-shoulders "portrait": grey-blue wall, dark hair, skin-coloured face and neck,
    darker shirt, eyes (white sclera, dark iris), brows, red lips and, with `open_mouth`,
    white teeth. The face may be rolled by `roll_deg` (clockwise in the image).
    `light_ev`: key light from the image left, the left half of the skin that many stops
    brighter than the right (default: a soft 8 % falloff). `blotches`: amplitude (stops) of
    mid-frequency blotches on the skin. `hotspot`: a clipped shine spot on the forehead.
    `blemishes`: that many small dark or red spots (acne, marks) on cheeks, forehead and chin;
    `mole`: one dark sharp-edged mole on the left cheek; `wrinkle`: a thin dark crease line
    on the forehead; `pores`: amplitude of fine skin texture (relative). `under_eye`:
    depth of bluish dark circles under the eyes (0.25 = a quarter darker at the centre);
    `stray_hairs`: that many thin dark hair strands, alternately over the backdrop beside
    the head and across the face. `freckles`: that many small brown freckles in a cluster
    across the nose and upper cheeks (as dark as a mole's edge, but small and many).
    `long_hair`: hair also falls beside the neck over the shoulders; `backdrop`: the wall's
    sRGB colour instead of grey-blue (e.g. a bright warm sky behind a backlit head).
    `smile_lines`: depth of the nasolabial folds, a soft shadow from each nose wing to
    beyond the mouth corner with a darker crease line in it (truth "smile_lines").
    `brow_arc`: real brows instead of the default ellipses: higher, arched, thinning and
    fading toward the outer tail (truth "brows" is where any of it is drawn).

    Returns the linear working-space image and a truth dict: boolean masks "skin", "face",
    "eyes", "brows", "lips", "teeth" and "background", and "landmarks" (normalised (x, y) of
    "eye_left", "eye_right" (image left/right), "nose", "mouth_left", "mouth_right").
    """
    from lumora.core.color import srgb_to_work
    from lumora.core.image import srgb_to_linear

    def col(r, g, b):
        return srgb_to_work(srgb_to_linear(np.array([[[r, g, b]]], np.float32)))[0, 0]

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    s = min(h, w)
    cx, cy = 0.5 * w, 0.42 * h  # eye midpoint
    iod = 0.2 * s
    a = np.radians(roll_deg)
    ux, uy = np.cos(a), np.sin(a)  # along the eyes (image right)
    vx, vy = -np.sin(a), np.cos(a)  # down the face
    # face-local coordinates in units of the interocular distance
    lx = ((xx - cx) * ux + (yy - cy) * uy) / iod
    ly = ((xx - cx) * vx + (yy - cy) * vy) / iod

    def ell(x0, y0, rx, ry):
        return ((lx - x0) / rx) ** 2 + ((ly - y0) / ry) ** 2 <= 1.0

    def pt(x0, y0):
        return ((cx + iod * (x0 * ux + y0 * vx)) / w, (cy + iod * (x0 * uy + y0 * vy)) / h)

    face = ell(0, 0.42, 1.0, 1.42)
    hair = ell(0, 0.0, 1.25, 1.35) & (ly < -0.25) & ~face | (ell(0, -0.35, 1.05, 0.75) & ~face)
    neck = (np.abs(lx) < 0.55) & (ly > 1.2) & (ly < 2.3)
    shirt = (ly > 2.1) & (np.abs(lx) < 2.4)
    eyes = ell(-0.5, 0, 0.22, 0.1) | ell(0.5, 0, 0.22, 0.1)
    iris = ell(-0.5, 0, 0.08, 0.08) | ell(0.5, 0, 0.08, 0.08)
    brows = ell(-0.5, -0.3, 0.27, 0.06) | ell(0.5, -0.3, 0.27, 0.06)
    brow_alpha = None
    if brow_arc:
        ax_ = np.abs(lx)
        centre = -0.5 + 0.3 * (ax_ - 0.4) ** 2
        half = np.where(ax_ < 0.5, 0.055, 0.055 - 0.12 * (ax_ - 0.5))
        brows = (np.abs(ly - centre) < half) & (ax_ > 0.12) & (ax_ < 0.68)
        brow_alpha = np.where(ax_ < 0.5, 1.0, 1.0 - 2.8 * (ax_ - 0.5)).astype(np.float32)
    lips = ell(0, 1.05, 0.38, 0.14)
    teeth = ell(0, 1.05, 0.28, 0.06) if open_mouth else np.zeros_like(lips)

    img = np.empty((h, w, 3), np.float32)
    img[:] = col(*(backdrop or (0.55, 0.6, 0.66)))
    img[hair] = col(0.18, 0.12, 0.08)
    img[shirt] = col(0.2, 0.25, 0.35)
    if long_hair:
        hair = hair | ((np.abs(lx) > 0.85) & (np.abs(lx) < 1.6) & (ly > -0.3) & (ly < 3.4)
                       & ~face & ~neck)
        img[hair] = col(0.18, 0.12, 0.08)
    skin = (face | neck) & ~shirt
    shade = 1.0 - 0.08 * np.clip(lx / 1.2, -1, 1)  # light from the left
    if light_ev is not None:
        shade = 2.0 ** (-light_ev / 2 * np.clip(lx / 0.3, -1, 1))
    if blotches:
        import cv2

        b = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.04 * s)
        shade = shade * 2.0 ** (blotches * b / max(float(b.std()), 1e-6))
    skin_rgb = col(0.86, 0.66, 0.54)[None, None] * shade[..., None]
    img = np.where(skin[..., None], skin_rgb, img)
    # blemishes etc. use their own generator so the other arguments keep their pixels
    rng2 = np.random.default_rng(seed + 7919)
    spots: list[tuple[float, float, float, str]] = []  # (x, y) normalised, sigma px, kind
    free = skin & ~ell(-0.5, -0.1, 0.45, 0.35) & ~ell(0.5, -0.1, 0.45, 0.35) \
        & ~ell(0, 1.05, 0.6, 0.3) & ~ell(0, 0.6, 0.3, 0.25) & ~ell(-0.62, 0.55, 0.15, 0.15)
    free &= ell(0, 0.42, 0.85, 1.25)  # not right at the face edge
    tries = 0
    while len(spots) < blemishes and tries < 2000:
        tries += 1
        x0, y0 = rng2.uniform(-0.8, 0.8), rng2.uniform(-0.75, 1.5)
        px, py = pt(x0, y0)
        ix, iy = int(px * w), int(py * h)
        if not (0 <= ix < w and 0 <= iy < h) or not free[iy, ix]:
            continue
        if any(np.hypot(px - q[0], py - q[1]) * w < 0.15 * iod for q in spots):
            continue
        sig = float(rng2.uniform(0.012, 0.022) * iod)
        spots.append((px, py, sig, "red" if len(spots) % 2 else "dark"))
    for px, py, sig, kind in spots:
        bump = np.exp(-((xx - px * w) ** 2 + (yy - py * h) ** 2) / (2 * sig * sig))
        if kind == "dark":
            gain = np.stack([1 - 0.3 * bump] * 3, -1)
        else:
            gain = np.stack([1 - 0.05 * bump, 1 - 0.25 * bump, 1 - 0.2 * bump], -1)
        img = np.where(skin[..., None], img * gain, img)
    freckle_at: list[tuple[float, float]] = []
    tries = 0
    while len(freckle_at) < freckles and tries < 4000:
        tries += 1
        x0, y0 = rng2.uniform(-0.55, 0.55), rng2.uniform(0.25, 0.65)
        if abs(x0) < 0.16 and y0 > 0.5:  # not on the nostrils
            continue
        px, py = pt(x0, y0)
        ix, iy = int(px * w), int(py * h)
        if not (0 <= ix < w and 0 <= iy < h) or not free[iy, ix]:
            continue
        if any(np.hypot(px - q[0], py - q[1]) * w < 0.09 * iod
               for q in freckle_at + [(a, b) for a, b, *_ in spots]):
            continue
        freckle_at.append((px, py))
    for px, py in freckle_at:
        sig = 0.011 * iod
        bump = np.exp(-((xx - px * w) ** 2 + (yy - py * h) ** 2) / (2 * sig * sig))
        gain = np.stack([1 - 0.42 * bump, 1 - 0.48 * bump, 1 - 0.52 * bump], -1)
        img = np.where(skin[..., None], img * gain, img)
    mole_at = None
    if mole:
        mole_at = pt(-0.62, 0.55)
        disk = ell(-0.62, 0.55, 0.035, 0.035)
        img[disk] = img[disk] * 0.35
    crease = np.zeros_like(skin)
    if wrinkle:
        crease = (np.abs(ly + 0.62) < 0.75 / iod) & (np.abs(lx) < 0.35)
        img[crease] = img[crease] * 0.8
    folds = np.zeros((h, w), np.float32)
    if smile_lines:
        for sg in (-1, 1):
            # segment from the nose wing (0.3, 0.68) to past the mouth corner (0.5, 1.2)
            ax_, ay_, bx_, by_ = sg * 0.3, 0.68, sg * 0.5, 1.2
            vx_, vy_ = bx_ - ax_, by_ - ay_
            t = np.clip(((lx - ax_) * vx_ + (ly - ay_) * vy_) / (vx_ * vx_ + vy_ * vy_), 0, 1)
            dist = np.hypot(lx - (ax_ + t * vx_), ly - (ay_ + t * vy_))
            band = np.exp(-(dist / 0.05) ** 2) * np.sin(np.pi * np.clip(t * 1.1, 0, 1))
            line = np.exp(-(dist / 0.012) ** 2) * (t < 0.9)
            folds = np.maximum(folds, np.clip(0.7 * band + 0.3 * line, 0, 1))
        folds *= skin
        img = img * (1 - smile_lines * folds)[..., None].astype(np.float32)
    circles = np.zeros((h, w), np.float32)
    if under_eye:
        for sx_ in (-0.5, 0.5):
            circles = np.maximum(circles, np.exp(-(((lx - sx_) / 0.2) ** 2
                                                   + ((ly - 0.24) / 0.08) ** 2)))
        circles *= skin
        tint = np.array([1.0, 0.97, 0.88], np.float32) / np.array([0.82, 0.86, 0.98])
        gain = 1 - under_eye * circles[..., None] * (1 - 0.3 * (tint - tint.mean()))
        img = img * gain.astype(np.float32)
    if pores:
        import cv2

        g = cv2.GaussianBlur(rng2.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.7)
        g /= max(float(g.std()), 1e-6)
        img = np.where(skin[..., None], img * (1 + pores * g)[..., None], img)
    strands: list[list[tuple[float, float]]] = []
    if stray_hairs:
        import cv2

        hair_mask = np.zeros((h, w), np.float32)
        for k in range(stray_hairs):
            if k % 2 == 0:  # over the backdrop, out from the side of the head
                side = -1 if k % 4 == 0 else 1
                y0 = rng2.uniform(-0.6, 0.1)
                a = (side * 1.22, y0)
                b = (side * (1.5 + rng2.uniform(0, 0.15)), y0 - 0.25)
                c = (side * (1.75 + rng2.uniform(0, 0.15)), y0 - 0.1)
            elif k % 4 == 1:  # across the forehead
                x0 = rng2.uniform(-0.4, 0.3)
                a, b, c = (x0, -0.9), (x0 + 0.12, -0.7), (x0 + 0.08, -0.48)
            else:  # down a cheek
                x0 = rng2.choice([-0.62, 0.62]) + rng2.uniform(-0.05, 0.05)
                a, b, c = (x0, 0.3), (x0 + 0.1, 0.55), (x0 + 0.04, 0.8)
            ts = np.linspace(0, 1, 24)
            curve = [pt(*(((1 - t) ** 2) * np.array(a) + 2 * (1 - t) * t * np.array(b)
                         + t * t * np.array(c))) for t in ts]
            strands.append(curve)
            pts_px = np.array([[x * w, y * h] for x, y in curve], np.int32)
            cv2.polylines(hair_mask, [pts_px], False, 1.0, 1, cv2.LINE_AA)
        hair_mask = np.clip(hair_mask, 0, 1) * 0.75
        img = img + (col(0.18, 0.12, 0.08)[None, None] - img) * hair_mask[..., None]
    if brow_alpha is None:
        img[brows] = col(0.25, 0.17, 0.12)
    else:
        al = (brows * brow_alpha)[..., None]
        img = img * (1 - al) + col(0.25, 0.17, 0.12)[None, None] * al
    img[eyes] = col(0.92, 0.92, 0.9)
    img[iris] = col(0.25, 0.18, 0.12)
    img[lips] = col(0.72, 0.32, 0.34)
    img[teeth] = col(0.94, 0.93, 0.88)
    shine = ell(0.15, -0.55, 0.16, 0.09) if hotspot else np.zeros_like(lips)
    img[shine] = 1.05
    img *= rng.normal(1.0, 0.01, (h, w, 1)).astype(np.float32)
    skin_t = skin & ~eyes & ~brows & ~lips
    marks = {"eye_left": pt(-0.5, 0), "eye_right": pt(0.5, 0), "nose": pt(0, 0.6),
             "mouth_left": pt(-0.33, 1.05), "mouth_right": pt(0.33, 1.05)}
    return np.clip(img, 0, None).astype(np.float32), {
        "skin": skin_t, "face": face, "eyes": eyes, "brows": brows, "lips": lips & ~teeth,
        "teeth": teeth, "background": ~(face | hair | neck | shirt), "landmarks": marks,
        "shine": shine, "hair": hair, "blemishes": spots, "freckles": freckle_at,
        "mole": mole_at, "wrinkle": crease,
        "under_eye": circles > 0.3, "hairs": strands, "smile_lines": folds > 0.3}


def bird_scene(h: int = 480, w: int = 720, seed: int = 0, eye: bool = True, right: bool = True,
               center: tuple[float, float] = (0.5, 0.55), tone: float = 0.25,
               background: float = 0.08) -> tuple[np.ndarray, dict]:
    """A bird: an oval body of fine feather lines, a round head with a dark eye and its
    catchlight, on a backdrop with soft clutter. Returns linear RGB and the truth: `body`,
    `head` and `bird` masks, `eye` (x, y, r in px), `box` (x, y, w, h in 0..1)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    s = h / 480
    flip = 1 if right else -1
    cx, cy = center[0] * w, center[1] * h
    hx, hy, hr = cx + flip * 120 * s, cy - 85 * s, 52 * s
    ex, ey, er = hx + flip * 12 * s, hy - 8 * s, 8 * s

    def soft(d):
        return np.clip(0.5 - d, 0, 1).astype(np.float32)

    body = soft((np.hypot((xx - cx) / 150, (yy - cy) / 85) / s - 1) * 85 * s)
    head = soft(np.hypot(xx - hx, yy - hy) - hr)
    bird = np.maximum(body, head)
    lines = rng.normal(0, 1, (h, w)).astype(np.float32)  # barbs: fine lines at an angle
    k = np.zeros((9, 9), np.float32)
    for i in range(9):
        k[i, min(8, 2 + i // 2)] = 1 / 3
    lines = cv2.filter2D(lines, -1, k)
    feathers = tone * np.clip(1 + 0.3 * lines, 0.2, 1.9)
    clutter = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.2)
    back = background * np.clip(1 + 0.6 * clutter, 0.2, 2)
    img = back[..., None] * np.float32([0.7, 1.0, 0.6])
    img = img * (1 - bird[..., None]) + (feathers * bird)[..., None] * np.float32([1.1, 0.95, 0.7])
    if eye:
        disc = soft(np.hypot(xx - ex, yy - ey) - er)[..., None]
        img = img * (1 - disc) + 0.004 * disc
        spark = soft(np.hypot(xx - ex + 2.5 * s, yy - ey + 2.5 * s) - 1.8 * s)[..., None]
        img = img * (1 - spark) + 0.8 * spark
    on_y, on_x = np.nonzero(bird > 0.5)
    box = (on_x.min() / w, on_y.min() / h, np.ptp(on_x) / w, np.ptp(on_y) / h)
    return img.astype(np.float32), {"body": body, "head": head, "bird": bird,
                                    "eye": (ex, ey, er), "box": tuple(map(float, box))}


def night_with_band(h: int = 480, w: int = 640, seed: int = 0, band: float = 0.35,
                    noise: float = 0.0015, clouds: bool = False
                    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Stars over black land, a gradient, and a Milky Way `band` stops above the sky with a
    dust lane along its middle. `clouds`: no stars, a bright cloud bank instead of the band.
    Returns (image, {"sky", "bright", "lane", "plain"} as bool masks)."""
    import cv2

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = xx / w, yy / h
    off = (x - 0.62 + 0.35 * y) / np.hypot(1, 0.35)  # from the axis, leaning to the left
    light = np.exp(-0.5 * (off / 0.09) ** 2)
    lane = np.exp(-0.5 * (off / 0.018) ** 2)
    level = 0.03 * np.exp2(1.2 * y + 0.4 * x)
    sky = level * np.exp2((0 if clouds else band) * light - 1.2 * band * lane * (not clouds))
    if clouds:
        sky = sky * np.exp2(3 * np.exp(-0.5 * ((y - 0.3 - 0.1 * x) / 0.06) ** 2))
    img = np.dstack([sky, sky, sky * 1.1])
    if not clouds:
        spots = np.zeros((h, w), np.float32)
        n = h * w // 90
        spots[rng.integers(0, h, n), rng.integers(0, w, n)] = rng.uniform(0.1, 1.5, n)
        img += cv2.GaussianBlur(spots, (0, 0), 0.8)[..., None]
    img += rng.normal(0, noise, img.shape)
    land = y > 0.75 + 0.05 * np.sin(x * 9)
    img[land] = 0.001 + np.abs(rng.normal(0, noise / 3, (int(land.sum()), 3)))
    return np.maximum(img, 0).astype(np.float32), {
        "sky": ~land, "bright": (light > 0.7) & (lane < 0.05) & ~land,
        "lane": (lane > 0.8) & ~land, "plain": (light < 0.05) & ~land}


def sky_and_foreground(h: int = 400, w: int = 600, seed: int = 0, move: tuple[int, int] = (0, 0),
                       land: float = 0.012, ground_gain: float = 3.0, twilight: float = 0.0,
                       smear_px: float = 8.0, noise: float = 4e-4,
                       texture: float = 0.5) -> dict[str, np.ndarray]:
    """A tracked sky stack (round stars, smeared land) and a foreground of the same place
    shot on its own (sharp land, trailed stars, `ground_gain` times the light). `move`: how
    far the camera pointed elsewhere for the sky, in px (right, down). `twilight`: extra glow
    at the horizon behind the foreground only. `truth` is the foreground with the round-star
    sky at the foreground's exposure; `rough` a sky mask that is off by some pixels."""
    import cv2

    rng = np.random.default_rng(seed)
    pad = 120
    hh, ww = h + 2 * pad, w + 2 * pad
    x = np.arange(ww, dtype=np.float32)
    ridge = pad + 0.62 * h + 26 * np.sin(x / 47) + 14 * np.sin(x / 19 + 1) - 45 * np.exp(
        -((x - ww * 0.55) / 30) ** 2)
    for tree in (0.3, 0.33, 0.72):
        ridge = ridge - 24 * (np.abs(x - tree * ww) < 1.6)
    rows = np.arange(hh, dtype=np.float32)[:, None]
    sky_at = (rows < ridge[None]).astype(np.float32)
    rock = cv2.GaussianBlur(rng.normal(0, 1, (hh, ww)).astype(np.float32), (0, 0), 1.2)
    rock = land * np.clip(1 + texture * rock / rock.std(), 0.1, 3)[..., None] * np.float32(
        [1.0, 0.85, 0.7])
    glow = 0.02 + 0.03 * np.exp((rows - ridge.mean()) / (0.35 * h)).clip(0, 1.5)
    band = 0.02 * np.exp(-(((x[None] - 0.5 * ww) - 0.3 * (rows - pad)) / 60) ** 2)
    clear = (glow + band)[..., None] * np.float32([0.95, 1.0, 1.1])
    stars = np.zeros((hh, ww), np.float32)
    ys, xs = rng.integers(0, hh, 700), rng.integers(0, ww, 700)
    stars[ys, xs] = rng.pareto(1.5, 700).clip(0, 15) + 0.5
    stars = cv2.GaussianBlur(stars, (0, 0), 1.1)
    stars *= 0.25 / stars.max()
    clear = (clear + stars[..., None]).astype(np.float32)

    def slide(img: np.ndarray, d: float) -> np.ndarray:
        return cv2.warpAffine(img, np.float32([[1, 0, d], [0, 1, 0.25 * d]]), (ww, hh),
                              borderMode=cv2.BORDER_REFLECT)

    steps = np.linspace(-smear_px, smear_px, 33)
    dark = rock * (1 - sky_at[..., None])
    tracked = np.mean([clear * slide(sky_at, d)[..., None] + slide(dark, d) for d in steps],
                      axis=0)
    trails = np.mean([slide(clear, d) for d in steps], axis=0)
    dusk = twilight * np.exp((rows - ridge.mean()) / (0.2 * h)).clip(0, 2)[..., None]
    ground = (trails + dusk) * sky_at[..., None] + dark

    def cut(img: np.ndarray, dx: int = 0, dy: int = 0) -> np.ndarray:
        return img[pad - dy:pad - dy + h, pad - dx:pad - dx + w]

    def grain(img: np.ndarray) -> np.ndarray:
        return np.maximum(img + rng.normal(0, noise, img.shape), 0).astype(np.float32)

    rough = (rows < cv2.GaussianBlur(ridge[None], (0, 0), 12) + 3).astype(np.float32)
    return {"sky": grain(cut(tracked, *move)), "ground": grain(cut(ground)) * ground_gain,
            "truth": (cut(clear * sky_at[..., None] + dark) * ground_gain).astype(np.float32),
            "mask": cut(sky_at), "rough": np.ascontiguousarray(cut(rough))}


def night_shoot(folder, h: int = 400, w: int = 600, subs: int = 8, move=(24, -10),
                seed: int = 0) -> dict:
    """One evening at one place, as RAW files with capture data, in shooting order: tracked sky
    frames (60 s, ISO 1600; the land drifts through them), then, with the camera pointed
    slightly elsewhere and the tracker off, the land at two focus distances with three
    exposures each (ISO 800), then darks of the sky frames and flats. The sensor has glow and
    hot pixels, the lens dark corners.

    {'sky', 'foreground' [[near focus...], [far focus...]], 'darks', 'flats': paths, 'truth':
    the land all sharp under the round-star sky, 'mask': its sky}."""
    from datetime import datetime, timedelta
    from pathlib import Path

    import cv2

    from lumora.core.color import REC2020_TO_XYZ

    folder = Path(folder)
    rng = np.random.default_rng(seed)
    pad = 60
    big = sky_and_foreground(h + 2 * pad, w + 2 * pad, seed=seed, noise=0, smear_px=0.0,
                             ground_gain=1.0)
    world, up = big["truth"], big["mask"]
    ridge = np.argmax(up < 0.5, axis=0).astype(np.float32)
    rows = np.arange(world.shape[0], dtype=np.float32)[:, None]
    near = np.clip((rows - ridge[None]) / (0.1 * h) - 0.7, 0, 1)[..., None]  # 0 at the ridge
    soft = cv2.GaussianBlur(world, (0, 0), 2.5)

    def slid(img, d):
        return cv2.warpAffine(img, np.float32([[1, 0, d], [0, 1, 0.25 * d]]),
                              img.shape[1::-1], borderMode=cv2.BORDER_REFLECT)

    def cut(img, dx=0, dy=0):
        return img[pad - dy:pad - dy + h, pad - dx:pad - dx + w]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lens = 1 - 0.35 * (((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2) / 2
    glow = 30 + 120 * np.exp(-(w - xx) / 40)
    hot = np.zeros((h, w), np.float32)
    hot[rng.integers(4, h - 4, 120), rng.integers(4, w - 4, 120)] = 5000
    clock = datetime(2026, 12, 12, 22, 0, 0)

    def shoot(name, light, seconds, iso, shade=True):
        nonlocal clock
        dark = (glow + hot) * seconds / 60 * iso / 1600

        def sensor(data):
            x = (data - 512) * (lens if shade else 1) + dark
            return 512 + x + rng.normal(0, 4, x.shape)

        path = folder / f"{name}.dng"
        write_synthetic_dng(path, light @ REC2020_TO_XYZ.T, np.linalg.inv(REC2020_TO_XYZ),
                            sensor=sensor, exif={
                                "exposure_time": float(seconds), "f_number": 2.8, "iso": iso,
                                "focal_length": 20.0, "when": clock.strftime(
                                    "%Y:%m:%d %H:%M:%S")})
        clock += timedelta(seconds=float(seconds) + 2)
        return str(path)

    out: dict = {"sky": [], "foreground": [], "darks": [], "flats": []}
    stars = _round_star_sky(big)
    for i, d in enumerate(np.linspace(-8, 8, subs)):
        land, seen = slid(world * (up[..., None] < 0.5), d), slid(up, d)[..., None]
        out["sky"].append(shoot(f"IMG_{100 + i}", cut(stars * seen + land, *move), 60, 1600))
    clock += timedelta(minutes=5)
    trails = np.mean([slid(stars, d) for d in np.linspace(-6, 6, 25)], axis=0)
    n = 200
    for share in (near, 1 - near):  # first focused on the ridge, then on the near ground
        frames = []
        land = world * (1 - share) + soft * share
        view = np.where(up[..., None] > 0.5, trails, land)
        for seconds in (30, 120, 480):
            frames.append(shoot(f"IMG_{n}", cut(view) * seconds / 120, seconds, 800))
            n += 1
        out["foreground"].append(frames)
    black = np.zeros((h, w, 3), np.float32)
    out["darks"] = [shoot(f"IMG_{300 + i}", black, 60, 1600) for i in range(6)]
    grey = np.full((h, w, 3), 0.5, np.float32)
    out["flats"] = [shoot(f"IMG_{400 + i}", grey, 0.02, 100) for i in range(6)]
    return {**out, "truth": np.ascontiguousarray(cut(np.where(up[..., None] > 0.5, stars,
                                                              world))),
            "mask": np.ascontiguousarray(cut(up))}


def _round_star_sky(t: dict) -> np.ndarray:
    """The sky of `sky_and_foreground`, continued behind the land."""
    from lumora.multi.panorama import _fill_holes

    return _fill_holes(t["truth"].astype(np.float32), t["mask"] > 0.5)


def lamp_burst(n: int = 24, h: int = 160, w: int = 240, seed: int = 0, noise: float = 1.0,
               figure: dict[int, tuple[int, int]] | None = None, dark: Sequence[int] = ()
               ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """A tripod burst of rough rock while somebody moves a lamp: every frame shows the same
    rock under another light (the lamp also changes which side of each bump is lit).

    figure: {frame: (y, x)} puts a dark standing person (40 x 14 px) there. dark: frames
    without the lamp. Returns (noisy frames, the same frames without noise, H x W texture)."""
    import cv2

    rng = np.random.default_rng(seed)
    height = sum(cv2.GaussianBlur(rng.normal(0, 1, (h, w)), (0, 0), s) * s ** 1.5
                 for s in (1.2, 3.0, 8.0))
    gy, gx = np.gradient(height)
    norm = np.sqrt(1 + gx ** 2 + gy ** 2)
    normal = np.stack([-gx, -gy, np.ones_like(gx)], -1) / norm[..., None]
    albedo = (0.6 + 0.4 * cv2.GaussianBlur(rng.uniform(0, 1, (h, w)), (0, 0), 1.0))[..., None]
    rock = albedo * np.array([1.3, 0.9, 0.6])
    yy, xx = np.mgrid[0:h, 0:w]
    night = 0.004 * (0.4 + 0.6 * np.clip(normal @ np.array([0.5, -0.5, 0.7]), 0, 1))
    clean, noisy = [], []
    for i in range(n):
        light = night.copy()
        if i not in dark:
            ly, lx = rng.uniform(0, h), rng.uniform(0, w)
            d = np.stack([lx - xx, ly - yy, np.full((h, w), 60.0)], -1)
            r2 = (d ** 2).sum(-1)
            light += 0.08 * (60.0 ** 2 / r2) * np.clip((normal * d).sum(-1) / np.sqrt(r2), 0, 1)
        f = rock * light[..., None]
        if figure and i in figure:
            y, x = figure[i]
            f[y:y + 40, x:x + 14] = 0.0015
        clean.append(f.astype(np.float32))
        sd = noise * np.sqrt(4e-5 * f + 4e-7)
        noisy.append((f + rng.normal(0, 1, f.shape) * sd).astype(np.float32))
    return noisy, clean, albedo[..., 0].astype(np.float32)


def turning_sky(n: int = 14, h: int = 320, w: int = 480, focal_px: float = 200.0,
                step_deg: float = 1.0, pole=(0.25, -0.35, 1.0), distortion=(-0.03, 0.01),
                centre=(2.5, -1.5), n_stars: int = 5000, fwhm: float = 2.2, sky: float = 0.02,
                noise: float = 0.001, ground: bool = True, seed: int = 0,
                brightest: float = 0.8, extra=None) -> dict:
    """An untracked wide-angle night: stars on a sphere that turns `step_deg` per frame about
    `pole` (camera axes: x right, y down, z forward), seen through a distorted lens above dark
    ground. Returns the frames, the true sky mask, `seconds` (sidereal), the stars (unit rays
    at frame 0, brightness, colour) and `place(rays, degrees)` -> pixel positions. extra:
    (direction, brightness, colour) of one more star, which becomes the last one."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n_stars, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    amp = 0.03 * rng.uniform(0, 1, n_stars) ** -0.6
    amp = np.minimum(amp, brightest)
    colour = 1 + rng.uniform(-0.35, 0.35, (n_stars, 1)) * np.array([[1.0, 0.0, -1.0]])
    if extra is not None:
        v = np.vstack([v, np.asarray(extra[0]) / np.linalg.norm(extra[0])])
        amp, colour = np.append(amp, extra[1]), np.vstack([colour, extra[2]])
    axis = np.asarray(pole, np.float64) / np.linalg.norm(pole)
    c = np.array([(w - 1) / 2 + centre[0], (h - 1) / 2 + centre[1]])

    def place(rays, degrees):
        a = np.radians(degrees)
        r = (rays * np.cos(a) + np.cross(axis, rays) * np.sin(a)
             + np.outer(rays @ axis, axis) * (1 - np.cos(a)))
        front = r[:, 2] > 0.15
        u = r[:, :2] / np.where(front, r[:, 2], 1.0)[:, None]
        q = (u**2).sum(1)
        xy = u * (1 + distortion[0] * q + distortion[1] * q * q)[:, None] * focal_px + c
        return np.where(front[:, None], xy, -1e4)

    x = np.arange(w, dtype=np.float32)
    hz = h * 0.8 + 8 * np.sin(x / 31.0) if ground else np.full(w, h + 1.0)
    mask = (np.arange(h)[:, None] < hz[None, :]).astype(np.float32)
    tex = 0.004 + 0.006 * rng.uniform(0, 1, (h, w, 1)).astype(np.float32)
    glow = sky * (1 + 0.5 * np.linspace(0, 1, h, dtype=np.float32))[:, None, None]
    s2 = 2 * (fwhm / 2.355) ** 2
    frames = []
    for i in range(n):
        img = np.broadcast_to(glow * np.array([0.8, 1.0, 1.2], np.float32), (h, w, 3)).copy()
        xy = place(v, i * step_deg)
        inside = (xy > -4).all(1) & (xy[:, 0] < w + 4) & (xy[:, 1] < h + 4)
        for (px, py), am, col in zip(xy[inside], amp[inside], colour[inside], strict=True):
            x0, x1 = max(int(px) - 4, 0), min(int(px) + 6, w)
            y0, y1 = max(int(py) - 4, 0), min(int(py) + 6, h)
            if x0 < x1 and y0 < y1:
                gx = np.exp(-(np.arange(x0, x1) - px) ** 2 / s2)
                gy = np.exp(-(np.arange(y0, y1) - py) ** 2 / s2)
                img[y0:y1, x0:x1] += (am * np.outer(gy, gx))[..., None] * col
        img = img * mask[..., None] + tex * (1 - mask[..., None])
        img += rng.normal(0, noise, img.shape)
        frames.append(np.clip(img, 0, None).astype(np.float32))
    seconds = [i * step_deg / 360 * 86164.09 for i in range(n)]
    return {"frames": frames, "mask": mask, "seconds": seconds, "rays": v, "amp": amp,
            "colour": colour, "place": place, "glow": glow}


def write_night_file(path, img: np.ndarray, seconds: float, focal_mm: float | None = 14.4):
    """A linear TIFF with the capture time (`seconds` after midnight) and focal length of a
    frame of `turning_sky` (200 px at 480 px width = 15 mm on a 36 mm sensor)."""
    from datetime import datetime, timedelta

    import tifffile

    from lumora.core.io import LINEAR_TAG
    from lumora.core.metadata import tiff_append_exif, tiff_extratags

    meta = {"captured_at": datetime(2026, 1, 1) + timedelta(seconds=round(seconds)),
            "exposure_time": 20.0, "focal_length": focal_mm}
    tifffile.imwrite(str(path), img.astype(np.float32), photometric="rgb",
                     description=LINEAR_TAG, metadata=None, extratags=tiff_extratags(meta))
    tiff_append_exif(path, meta)
    return path
# ---- multi-camera sky (lumora.multi.skymap) --------------------------------------------------

def sky_catalog(n: int = 6000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Stars uniform on the sphere: (N x 3 unit vectors in the world frame, N fluxes).

    Fluxes follow a steep power law like real star counts (few bright, many faint)."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    flux = 0.6 * rng.uniform(0.0, 1.0, n) ** 3.0 + 0.004
    return v, flux


def rotation_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Camera-from-world rotation for a camera whose optical axis (z) points at the given
    yaw (about world y, the up/down axis with y down) and pitch (positive = up), then rolled
    about its own axis."""
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    world_from_cam = ry @ rx @ rz
    return world_from_cam.T


def pixel_solid_angle(lens, xy: np.ndarray) -> np.ndarray:
    """Solid angle (steradians) one pixel of `lens` covers at each of N x 2 positions."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    dx, dy = np.array([0.5, 0.0]), np.array([0.0, 0.5])
    ex = lens.to_rays(xy + dx) - lens.to_rays(xy - dx)
    ey = lens.to_rays(xy + dy) - lens.to_rays(xy - dy)
    return np.linalg.norm(np.cross(ex, ey), axis=1)


def render_sky(lens, cam_from_world: np.ndarray, catalog: tuple[np.ndarray, np.ndarray],
               fwhm: float = 2.2, gain: float = 1.0, sky: float = 0.02, noise: float = 0.002,
               seed: int = 0, diffuse=None, diffuse_gain: float = 1.0, offset: float = 0.0
               ) -> np.ndarray:
    """Render the catalog through `lens` (anything with width, height, to_pixels(rays) and,
    for `diffuse` or an image circle, to_rays(xy)) pointed by `cam_from_world`.

    gain scales star amplitudes (a bigger aperture shows more); the diffuse sky (constant
    `sky` plus `diffuse(world rays)`) is scaled by diffuse_gain; `offset` is added
    everywhere (light pollution). Pixels outside a circular fisheye's image circle
    (lens.max_angle_deg) are black."""
    rng = np.random.default_rng(seed)
    h, w = lens.height, lens.width
    img = np.full((h, w), sky * diffuse_gain + offset, np.float32)
    circle = getattr(lens, "max_angle_deg", None)
    if diffuse is not None or circle is not None:
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        cam = lens.to_rays(np.stack([gx.ravel(), gy.ravel()], 1))
        if diffuse is not None:
            img += (diffuse_gain * diffuse(cam @ np.asarray(cam_from_world))
                    ).reshape(h, w).astype(np.float32)
    vec, flux = catalog
    xy, ok = lens.to_pixels(vec @ np.asarray(cam_from_world).T)
    xy, flux = xy[ok], flux[ok] * gain
    if hasattr(lens, "to_rays") and len(xy):
        # flat-fielded frames: a star's flux per unit of sky is the same anywhere in the
        # frame, so its peak in pixels scales with the sky each pixel covers there
        flux = flux * pixel_solid_angle(lens, np.array([[lens.cx, lens.cy]])) \
            / pixel_solid_angle(lens, xy)
    sigma = fwhm / 2.355
    half = int(np.ceil(3 * sigma))
    for (x, y), f in zip(xy, flux, strict=True):
        x0, y0 = int(round(x)), int(round(y))
        ys = slice(max(y0 - half, 0), min(y0 + half + 1, h))
        xs = slice(max(x0 - half, 0), min(x0 + half + 1, w))
        yy, xx = np.mgrid[ys, xs].astype(np.float32)
        img[ys, xs] += f * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    img += rng.normal(0, noise, img.shape).astype(np.float32)
    if circle is not None:
        theta = np.degrees(np.arccos(np.clip(cam[:, 2], -1, 1))).reshape(h, w)
        img[theta > circle] = 0.0
    return np.repeat(np.clip(img, 0, None)[..., None], 3, axis=2).astype(np.float32)


def film_grain(h: int, w: int, um_per_px: float, seed: int = 0, power: float = 3e-7,
               cloud_um: float = 8.0, corr: float = 0.6) -> np.ndarray:
    """Grain with a known spectrum: power (value^2 mm^2) x exp(-(2 pi f r)^2) at f cycles/mm,
    r = cloud_um, and the same correlation between every two channels."""
    rng = np.random.default_rng(seed)
    px = um_per_px / 1000
    f2 = np.fft.fftfreq(h, px)[:, None] ** 2 + np.fft.rfftfreq(w, px)[None] ** 2
    gain = np.sqrt(power) / px * np.exp(-2 * np.pi**2 * f2 * (cloud_um / 1000) ** 2)
    own = rng.standard_normal((h, w, 3))
    noise = np.sqrt(corr) * rng.standard_normal((h, w, 1)) + np.sqrt(1 - corr) * own
    return np.fft.irfft2(np.fft.rfft2(noise, axes=(0, 1)) * gain[..., None], s=(h, w),
                         axes=(0, 1))
