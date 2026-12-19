"""Optional H-alpha / emission-nebula enhancement (issue #84).

Brings out faint red emission that is already in the photo. Every output pixel comes from
the user's own data: a survey (e.g. Finkbeiner 2003 full-sky H-alpha) may only say *where*
emission exists, as a soft weight; no survey value is ever written into the image.

Method (owner's Geminids 2026-12-13 processing, chosen 6.5x version):
1. Starless proxy at about 1/4 scale (grey opening + median).
2. Red excess over the continuum: R - (a G + b B + c), with a, b, c fitted on the sky
   (outliers such as the nebula itself rejected), so ordinary warm star clouds, gradients
   and residual light pollution map to 0.
3. Chroma denoise that grows with the strength (Gaussian, about 28 px at full size for the
   chosen strength).
4. Weight by the guide (none = everywhere in the sky), the sky mask and an altitude gate
   above the tree line (lit low cloud and residual dome are red too); clip negatives.
5. Add k x excess to R and a little to G and B (hue: deep red, not magenta or orange).
   The added field is smooth and comes from the starless proxy, so stars get no red halo.

Linear data, after background extraction (process_milky_way), before grading and before
meteor compositing. Strength 0 returns the input unchanged.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

PROXY_SIDE = 1500  # 1/4 of a ~6000 px frame
AIRBRUSH_STRENGTH = 6.5  # owner: 6.5x chosen, 8x smooth airbrushed blobs


def _proxy(img: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    sc = min(1.0, PROXY_SIDE / max(h, w))
    size = (max(8, round(w * sc)), max(8, round(h * sc)))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    k = np.ones((3, 3), np.uint8)  # ~12 px at full size on a 6000 px frame
    p = np.dstack([cv2.medianBlur(cv2.morphologyEx(small[..., c], cv2.MORPH_OPEN, k), 5)
                   for c in range(3)])
    return p.astype(np.float32), size[0] / PROXY_SIDE  # scale of proxy px vs reference


def fit_continuum(proxy: np.ndarray, sel: np.ndarray, noise: np.ndarray | None = None,
                  iters: int = 4) -> tuple[float, float, float]:
    """(a, b, c) of the continuum plane R = a G + b B + c on the selected pixels.

    Total least squares on noise-whitened channels: ordinary least squares with noisy G and
    B underestimates the slopes (regression dilution), and continuum colours (neutral sky,
    warm star clouds, light pollution) are nearly collinear in G and B, which makes that
    bias large. Pixels far above the plane (emission) are rejected iteratively."""
    x = proxy[sel].reshape(-1, 3).astype(np.float64)
    if len(x) < 10:
        return 1.0, 0.0, 0.0
    s = np.ones(3) if noise is None else np.maximum(np.asarray(noise, np.float64), 1e-12)
    keep = np.ones(len(x), bool)
    a = b = c = 0.0
    for _ in range(iters):
        z = x[keep] / s
        mu = z.mean(axis=0)
        _, vecs = np.linalg.eigh(np.cov((z - mu).T))
        n = vecs[:, 0] / s  # plane normal back in data units
        if abs(n[0]) < 1e-12:
            return 1.0, 0.0, 0.0
        a, b = -n[1] / n[0], -n[2] / n[0]
        m = mu * s
        c = m[0] - a * m[1] - b * m[2]
        res = x[:, 0] - (a * x[:, 1] + b * x[:, 2] + c)
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-12
        new = res < 3.0 * mad
        if new.sum() < 10 or (new == keep).all():
            break
        keep = new
    return float(a), float(b), float(c)


def _channel_noise(img: np.ndarray, sel: np.ndarray) -> np.ndarray:
    hp = img - cv2.GaussianBlur(img, (0, 0), 1.5)
    out = []
    for c in range(3):
        v = hp[..., c][sel]
        out.append(1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else 1.0)
    return np.maximum(np.array(out), 1e-9)


def denoise_sigma(strength: float) -> float:
    """Chroma-denoise radius at proxy scale: grows with the gain (6 at 5x, 7 at 6.5x, 8 at
    8x in the owner's run, with 6.5x == strength 5.5)."""
    return 4.0 + 0.55 * max(strength, 0.0)


def _altitude_gate(sky: np.ndarray, low: float) -> np.ndarray:
    """0 near the tree line, 1 from `low` x height above it (ramp over the last 20 %)."""
    from lumora.single.gradient import _tree_line

    if low <= 0:
        return np.ones(sky.shape, np.float32)
    h = sky.shape[0]
    tl = _tree_line(sky)
    d = tl[None, :] - np.arange(h, dtype=np.float32)[:, None]
    a, b = 0.8 * low * h, low * h
    x = np.clip((d - a) / max(b - a, 1e-6), 0, 1)
    return (x * x * (3 - 2 * x)).astype(np.float32)


def red_excess(img: np.ndarray, sky: np.ndarray | None = None, strength: float = 4.0,
               guide: np.ndarray | None = None) -> dict[str, Any]:
    """Denoised red excess at proxy scale and what it took: proxy, fit, sigma, noise."""
    proxy, scale = _proxy(img)
    ph, pw = proxy.shape[:2]
    skyp = (np.ones((ph, pw), bool) if sky is None else
            cv2.resize(sky.astype(np.float32), (pw, ph), interpolation=cv2.INTER_AREA) > 0.98)
    exclude = None if guide is None else cv2.resize(
        guide.astype(np.float32), (pw, ph), interpolation=cv2.INTER_AREA) > 0
    sigma = max(0.8, denoise_sigma(strength) * scale)
    # fit on the smoothed proxy (the continuum is large-scale), channels whitened by their
    # noise there; `exclude` (the guide) keeps known emission out of the fit
    pb = cv2.GaussianBlur(proxy, (0, 0), sigma)
    fit_sel = skyp if exclude is None else skyp & ~exclude
    if fit_sel.sum() < 50:
        fit_sel = skyp
    a, b, c = fit_continuum(pb, fit_sel, _channel_noise(pb, fit_sel))
    ex = proxy[..., 0] - (a * proxy[..., 1] + b * proxy[..., 2] + c)
    ex[~skyp] = 0
    dn = cv2.GaussianBlur(ex.astype(np.float32), (0, 0), sigma)
    # noise of the denoised excess, from the raw excess (fine scale is noise-dominated)
    hp = ex - cv2.GaussianBlur(ex.astype(np.float32), (0, 0), 1.5)
    raw = 1.4826 * float(np.median(np.abs(hp[skyp] - np.median(hp[skyp])))) * 1.3 \
        if skyp.any() else 0.0
    noise = raw / (2 * np.sqrt(np.pi) * sigma)  # white noise after a Gaussian of sigma
    return {"excess": dn, "raw": ex, "proxy": proxy, "sky": skyp, "fit": (a, b, c),
            "sigma": sigma, "noise": max(noise, 1e-9), "scale": scale}


def enhance_emission(img: np.ndarray, strength: float, guide: np.ndarray | None = None,
                     sky: np.ndarray | None = None, g_ratio: float = 0.10,
                     b_ratio: float = 0.12, exclude_low: float = 0.0, *,
                     device: str | None = None
                     ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Boost the red excess by `strength` (0..8; 4-5.5 recommended) where `guide` (H x W,
    0..1, None = everywhere) says emission exists, inside the sky mask (H x W, 0..1; None =
    all sky) and above `exclude_low` x height over the tree line.

    Returns (result, added layer, report). The report has the red-excess SNR inside the
    guide, clip_pct per channel, the hue of the boosted region and warnings (the
    "airbrushed" regime: strength past 6.5, or past what the measured signal supports).
    """
    h, w = img.shape[:2]
    rep: dict[str, Any] = {"strength": float(strength), "warnings": []}
    if strength <= 0:
        rep.update(snr=0.0, clip_pct=[0.0, 0.0, 0.0], hue_deg=None, guide_pct=0.0)
        return img, np.zeros_like(img), rep
    m = measure(img, guide, sky, strength, exclude_low)
    wp, dn = m["weight"], m["excess"]
    sigma2 = max(0.5, 2.0 * m["scale"])
    up = np.clip(cv2.GaussianBlur((dn * wp).astype(np.float32), (0, 0), sigma2), 0, None)
    up = np.clip(cv2.resize(up, (w, h), interpolation=cv2.INTER_CUBIC), 0, None)
    if sky is not None:
        tight = cv2.GaussianBlur((sky > 0.5).astype(np.float32), (0, 0),
                                 max(0.5, max(h, w) / 1250))  # ~5 px at 6000 px
        up = up * tight
    from lumora.accel.sky import attempt, colour

    ratios = np.array([1.0, g_ratio, b_ratio], np.float32)
    result = attempt(device, colour, img, up, strength, ratios)
    if result is None:
        add = (strength * up)[..., None] * ratios
        out = (img + add).astype(np.float32)
    else:
        out, add = result
    region = up > 0.25 * float(up.max()) if up.max() > 0 else np.zeros((h, w), bool)
    rep["snr"] = m["snr"]
    rep["guide_pct"] = m["guide_pct"]
    rep["clip_pct"] = [round(float((out[..., c] >= 1.0).mean() * 100), 3) for c in range(3)]
    rep["hue_deg"] = _hue(out[region].mean(axis=0)) if region.any() else None
    rep["warnings"] = airbrush_warnings(strength, m["snr"])
    return out, add.astype(np.float32), rep


def measure(img: np.ndarray, guide: np.ndarray | None = None, sky: np.ndarray | None = None,
            strength: float = 4.0, exclude_low: float = 0.0) -> dict[str, Any]:
    """Red excess, its weight map at proxy scale and the SNR inside the guide."""
    r = red_excess(img, sky, strength, guide)
    ph, pw = r["excess"].shape
    gw = (np.ones((ph, pw), np.float32) if guide is None else
          np.clip(cv2.resize(guide.astype(np.float32), (pw, ph),
                             interpolation=cv2.INTER_AREA), 0, 1))
    skyw = r["sky"].astype(np.float32)
    if sky is not None and exclude_low > 0:
        skyw = skyw * _altitude_gate(r["sky"], exclude_low)
    weight = gw * skyw
    dn = r["excess"]
    inside = weight > 0.5
    if guide is None:  # signal: where the excess stands out
        inside = inside & (dn > 2 * r["noise"])
    snr = float(np.mean(dn[inside]) / r["noise"]) if inside.any() else 0.0
    return {**r, "weight": weight, "snr": round(max(snr, 0.0), 2),
            "guide_pct": round(float((weight > 0.5).mean() * 100), 1)}


def airbrush_warnings(strength: float, snr: float) -> list[str]:
    out = []
    if strength > AIRBRUSH_STRENGTH:
        out.append(f"strength {strength:g} is past {AIRBRUSH_STRENGTH:g}: the smoothing it "
                   "needs removes inner structure (smooth, airbrushed nebulae)")
    elif strength > max(snr, 0.0):
        out.append(f"strength {strength:g} is more than the red-excess SNR {snr:.1f} "
                   "supports: expect noise or airbrushed nebulae; lower it")
    return out


def _hue(rgb: np.ndarray) -> float:
    r, g, b = (float(x) for x in rgb)
    return round(float(np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) % 360), 1)


# ---- survey guide: where H-alpha exists, from a full-sky map and a plate solution -----------

def ang2pix_nest(nside: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """HEALPix NESTED pixel index of colatitude `theta` and longitude `phi` (radians).
    Pure NumPy port of the reference algorithm (Gorski et al. 2005)."""
    theta, phi = np.broadcast_arrays(np.asarray(theta, np.float64),
                                     np.asarray(phi, np.float64))
    z = np.cos(theta)
    za = np.abs(z)
    tt = np.mod(phi, 2 * np.pi) * (2 / np.pi)  # [0, 4)
    eq = za <= 2.0 / 3.0
    ix = np.empty(z.shape, np.int64)
    iy = np.empty(z.shape, np.int64)
    face = np.empty(z.shape, np.int64)
    # equatorial belt
    t1 = nside * (0.5 + tt[eq])
    t2 = nside * z[eq] * 0.75
    jp = (t1 - t2).astype(np.int64)
    jm = (t1 + t2).astype(np.int64)
    ifp, ifm = jp // nside, jm // nside
    face[eq] = np.where(ifp == ifm, ifp | 4, np.where(ifp < ifm, ifp, ifm + 8))
    ix[eq] = jm & (nside - 1)
    iy[eq] = nside - (jp & (nside - 1)) - 1
    # polar caps
    pc = ~eq
    ntt = np.minimum(3, tt[pc].astype(np.int64))
    tp = tt[pc] - ntt
    tmp = nside * np.sqrt(3 * (1 - za[pc]))
    jp = np.minimum((tp * tmp).astype(np.int64), nside - 1)
    jm = np.minimum(((1 - tp) * tmp).astype(np.int64), nside - 1)
    north = z[pc] >= 0
    face[pc] = np.where(north, ntt, ntt + 8)
    ix[pc] = np.where(north, nside - jm - 1, jp)
    iy[pc] = np.where(north, nside - jp - 1, jm)
    return face * nside * nside + _interleave(ix) + (_interleave(iy) << 1)


def _interleave(v: np.ndarray) -> np.ndarray:
    """Spread the bits of v to the even bit positions."""
    v = v.astype(np.int64) & 0xFFFFFFFF
    v = (v | (v << 16)) & 0x0000FFFF0000FFFF
    v = (v | (v << 8)) & 0x00FF00FF00FF00FF
    v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0F
    v = (v | (v << 2)) & 0x3333333333333333
    v = (v | (v << 1)) & 0x5555555555555555
    return v


_EQ2GAL = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],
                    [0.4941094279, -0.4448296300, 0.7469822445],
                    [-0.8676661490, -0.1980763734, 0.4559837762]])


def equatorial_to_galactic(ra_deg: np.ndarray, dec_deg: np.ndarray
                           ) -> tuple[np.ndarray, np.ndarray]:
    """J2000 RA/Dec to Galactic l, b (degrees)."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    v = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    g = np.tensordot(_EQ2GAL, v, axes=1)
    b = np.degrees(np.arcsin(np.clip(g[2], -1, 1)))
    lon = np.degrees(np.arctan2(g[1], g[0])) % 360
    return lon, b


def pixel_to_radec(x: np.ndarray, y: np.ndarray, plate: dict[str, float]
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Unproject image pixels with a plate solution: gnomonic around (ra_deg, dec_deg) at
    pixel (cx, cy), `deg_per_px` at the centre, `rotation_deg` (north counter-clockwise
    from up), `k1` radial distortion on the radius normalised by `norm_px` (default: half
    the longer side), `parity` +1 (east left, as seen from the ground) or -1."""
    dx = np.asarray(x, np.float64) - plate["cx"]
    dy = np.asarray(y, np.float64) - plate["cy"]
    norm = plate.get("norm_px") or 1.0
    k1 = plate.get("k1", 0.0)
    rd2 = (dx * dx + dy * dy) / (norm * norm)
    f = 1 + k1 * rd2  # distorted -> ideal radius
    dx, dy = dx * f, dy * f
    rot = np.radians(plate.get("rotation_deg", 0.0))
    par = plate.get("parity", 1.0)
    u = dx * np.cos(rot) - dy * np.sin(rot)
    v = dx * np.sin(rot) + dy * np.cos(rot)
    s = np.radians(plate["deg_per_px"])
    xi, eta = -par * u * s, -v * s  # east left, north up
    ra0, dec0 = np.radians(plate["ra_deg"]), np.radians(plate["dec_deg"])
    den = np.cos(dec0) - eta * np.sin(dec0)
    ra = ra0 + np.arctan2(xi, den)
    dec = np.arctan2(np.sin(dec0) + eta * np.cos(dec0), np.hypot(xi, den))
    return np.degrees(ra) % 360, np.degrees(dec)


def survey_guide(survey: np.ndarray, plate: dict[str, float], shape: tuple[int, int],
                 lo_r: float = 15.0, hi_r: float = 120.0, max_side: int = 400) -> np.ndarray:
    """Soft weight map (H x W, 0..1) of where the survey sees H-alpha, for an image of
    `shape` with plate solution `plate`. `survey` is a HEALPix NESTED map in Galactic
    coordinates (Rayleigh). The weight is a smoothstep of log10 intensity between `lo_r`
    and `hi_r`; survey values never leave this function except as that weight."""
    h, w = shape
    nside = int(round(np.sqrt(len(survey) / 12)))
    if 12 * nside * nside != len(survey):
        raise ValueError("survey is not a HEALPix map (length must be 12 nside^2)")
    sc = min(1.0, max_side / max(h, w))
    sw, sh = max(2, round(w * sc)), max(2, round(h * sc))
    ys, xs = np.mgrid[0:sh, 0:sw].astype(np.float64)
    p = {**plate, "norm_px": plate.get("norm_px") or max(h, w) / 2}
    ra, dec = pixel_to_radec((xs + 0.5) / sc - 0.5, (ys + 0.5) / sc - 0.5, p)
    lon, lat = equatorial_to_galactic(ra, dec)
    pix = ang2pix_nest(nside, np.radians(90 - lat), np.radians(lon))
    val = np.asarray(survey, np.float64)[pix]
    t = (np.log10(np.maximum(val, 1e-6)) - np.log10(lo_r)) / (np.log10(hi_r) - np.log10(lo_r))
    t = np.clip(t, 0, 1)
    wgt = cv2.GaussianBlur((t * t * (3 - 2 * t)).astype(np.float32), (0, 0), 1.5)
    return np.clip(cv2.resize(wgt, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)


def load_survey(path: str) -> np.ndarray:
    """A HEALPix map from .npy, or from a FITS binary table (first column; needs astropy,
    `lumora[astro]`), e.g. NASA LAMBDA lambda_halpha_fwhm06_0512.fits. Only NESTED maps."""
    from pathlib import Path

    p = Path(path)
    if p.suffix.lower() == ".npy":
        return np.load(p, allow_pickle=False).ravel()
    from astropy.io import fits

    with fits.open(p) as hdul:
        hdu = next(x for x in hdul if isinstance(x, fits.BinTableHDU))
        order = str(hdu.header.get("ORDERING", "NESTED")).upper()
        if order != "NESTED":
            raise ValueError(f"survey ordering is {order}; only NESTED maps are supported")
        return np.asarray(hdu.data.field(0), np.float64).ravel()
