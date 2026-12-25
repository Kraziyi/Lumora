"""Torch image operations on one render tile. Analysis and mask rasterisation stay on CPU."""

from __future__ import annotations

import math

import numpy as np
import torch

from lumora.accel.stack import to_device, torch_name
from lumora.core.color import LUMA, WORK_TO_SRGB, relative_shift_matrix, white_balance_matrix
from lumora.core.image import _LUT_MIN_SIZE, _table
from lumora.single.base import (
    CALM_FIELD,
    HUES,
    MAX_SHIFT,
    ROLL_KNEE,
    SEEN_FADE,
    SHOULDER_KNEE,
    TOE_CONTRAST,
    calm_field,
    camera_baseline,
    camera_table,
    resolve_profile,
)
from lumora.single.color import _hue_tint, as_shot_white
from lumora.single.filters import current_region, sample_resized
from lumora.single.gamut import CEILING, KNEE
from lumora.single.light import shrink
from lumora.single.tone import (
    _CURVE_N,
    GOLD,
    _linear_domain_table,
    exposed_white,
    pchip,
    white_stops,
)


def _y(x):
    r, g, b = (float(v) for v in LUMA)
    return x[..., 0] * r + x[..., 1] * g + x[..., 2] * b


def _smooth(x, lo, hi):
    t = ((x - lo) / (hi - lo)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def _expose(x, ev, white):
    if ev >= 0:
        return x * (2.0 ** ev)
    t = ((_y(x).clamp_min(1e-6) / 0.18).log2() / white_stops(white)).clamp(0, 1)
    return x * (ev * (1 - t ** 4)).exp2()[..., None]


def _tone(x, p, white=1.0):
    if not (p.contrast or p.highlights or p.shadows or p.whites or p.blacks):
        return x
    y = _y(x).clamp_min(1e-6)
    z = (y / 0.18).log2()
    top = white_stops(white)
    hold = (z / top).clamp(0, 1) ** 6
    z = z * (1 + 0.5 * p.contrast * (1 - hold if p.contrast < 0 else 1))
    if p.shadows:
        z += p.shadows * 1.5 * (1 - _smooth(z, -6, 0)) * _smooth(z, -12, -6)
    if p.highlights < 0:
        over = min(-p.highlights, top - white_stops(1.0))
        z -= -p.highlights * _smooth(z, 0, 2.5) * (1 - hold) + over * hold
    elif p.highlights:
        z += p.highlights * _smooth(z, 0, 2.5)
    if p.whites:
        z += p.whites * 0.5 * _smooth(z, 1.5, 2.5)
    if p.blacks:
        z += p.blacks * 0.5 * (1 - _smooth(z, -8, -5))
    return x * ((0.18 * z.exp2()) / y)[..., None]


def _soft_knee(r, start, end):
    span = (end - start).clamp_min(1e-6)
    return torch.where(r <= start, r, start + span * ((r - start) / span).tanh())


def _keep_gold(before, after):
    r, g, b = before.unbind(-1)
    y0, y1 = _y(before).clamp_min(1e-6), _y(after).clamp_min(1e-6)
    cut = (y0 / y1).log2().clamp(0, 1.5)
    ratio = g / r.clamp_min(1e-6)
    w = (_smooth((y0 / 0.18).log2(), 0.3, 1.5)
         * _smooth((torch.minimum(r, g) - b) / torch.maximum(r, g).clamp_min(1e-6), 0.15, 0.6)
         * _smooth(ratio, 0.45, 0.75) * (1 - _smooth(ratio, 1.1, 1.3)))
    out = torch.stack([after[..., 0], after[..., 1] * (-GOLD * cut * w).exp2(), after[..., 2]],
                      -1)
    return out * (y1 / _y(out).clamp_min(1e-6))[..., None]


class TorchRender:
    def __init__(self, device, auto):
        self.device = device
        self.auto = auto
        self.target = torch_name(device)
        self.tables = {}
        self.curve_key = None
        self.curves = None

    def tensor(self, a):
        return torch.as_tensor(a, device=self.target, dtype=torch.float32)

    def upload(self, a):
        return to_device(a, self.device)

    def transfer(self, x, encode=True):
        """Use the reference renderer's exact transfer tables and indexing rule."""
        v = x.clamp(0, 1)
        region = current_region(*x.shape[:2])
        channels = x.shape[-1] if x.ndim == 3 else 1
        h, w = x.shape[:2]
        if region.sampling:
            top, bottom, left, right = region.sampling
            h, w = bottom - top, right - left
        if h * w * channels < _LUT_MIN_SIZE:
            if encode:
                return torch.where(v <= 0.0031308, 12.92 * v, 1.055 * v.pow(1 / 2.4) - 0.055)
            return torch.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055).pow(2.4))
        name = "encode" if encode else "decode"
        if name not in self.tables:
            self.tables[name] = self.tensor(_table(name))
        table = self.tables[name]
        if encode:
            v = v.sqrt()
        return table[(v * (len(table) - 1) + 0.5).int()]

    def early(self, img, p, meta):
        wb = p.white_balance
        raw = resolve_profile(p.base, meta) != "linear"
        if not (torch.is_tensor(img) or wb.temperature_k or raw or p.presence.dehaze
                or p.detail.noise_luminance
                or p.detail.noise_color or p.tone.exposure_ev or not p.calibration.is_identity()):
            return None
        x = img if torch.is_tensor(img) else self.upload(img)
        if wb.temperature_k:
            mat = white_balance_matrix(as_shot_white(meta), (wb.temperature_k, wb.tint))
            x = x @ self.tensor(mat).T
        if not p.calibration.is_identity():
            from lumora.single.skin_colour import calibration_matrix

            x = x @ self.tensor(calibration_matrix(p.calibration)).T
        white = current_region(*x.shape[:2]).white
        x = _expose(x, p.tone.exposure_ev, white)
        if resolve_profile(p.base, meta) == "camera":
            x = self.camera(x, p.base, camera_baseline(p.base, meta),
                            exposed_white(white, p.tone.exposure_ev))
        elif raw:
            ev = p.base.baseline_exposure_ev
            if ev is None:
                ev = float((meta or {}).get("baseline_exposure_ev", 0))
            x = x.clamp_min(0) * (2.0 ** ev)
            x = x * (_y(x).clamp_min(1e-6) / 0.18).pow(TOE_CONTRAST)[..., None]
            k = SHOULDER_KNEE
            x = torch.where(x <= k, x, k + (1 - k) * (1 - (-(x - k) / (1 - k)).exp()))
        if p.detail.noise_luminance or p.detail.noise_color:
            x = self.denoise(x, p.detail)
        if p.presence.dehaze:
            x = self.dehaze(x, p.presence.dehaze, "global")
        return x.cpu().numpy()

    def camera(self, x, p, ev, white):
        x = x.clamp_min(0) * (2.0 ** ev)
        if p.calm:
            x = self.calm(x, p.calm)
        near = _smooth(x.amin(-1, keepdim=True), 0.45, 0.85)
        if p.color:
            x = torch.lerp((x @ self.tensor(p.color).T).clamp_min(0), x, near)
        r, g, b = x.unbind(-1)
        g = g - near[..., 0] * (g - torch.maximum(r, b)).clamp_min(0)
        x = torch.stack([r, g, b], -1)
        top = (white * 2.0 ** ev - ROLL_KNEE) / (1 - ROLL_KNEE)
        if top > 1 + 1e-6:
            s = (x - ROLL_KNEE).clamp_min(0) / (1 - ROLL_KNEE)
            x = torch.where(x > ROLL_KNEE, ROLL_KNEE + (1 - ROLL_KNEE) * s * (1 + s / top ** 2)
                            / (1 + s), x)
        key = "camera:" + repr(p.curve)
        if key not in self.tables:
            self.tables[key] = self.tensor(camera_table(p))
        table = self.tables[key]
        lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)

        def curve(v):
            return table[(v.clamp(0, 1).sqrt() * (len(table) - 1) + 0.5).int()]

        a, b = curve(lo), curve(hi)
        out = a + (x - lo) / (hi - lo).clamp_min(1e-9) * (b - a)
        if p.per_channel:
            out = out + p.per_channel * (curve(x) - out)
        if p.shift:
            e = out.clamp(0, 1).sqrt()
            y, u, v = _y(e), e[..., 0] - e[..., 1], e[..., 2] - e[..., 1]
            terms = torch.stack([u, v, u * y, v * y, u * y * y, v * y * y, u * u, u * v, v * v],
                                -1)
            terms = terms * (1 - _smooth(e.amin(-1, keepdim=True), 0.8, 0.97))
            d = terms @ self.tensor(p.shift)
            if p.shift_seen:
                d = d * self.seen(e, u, v, p.shift_seen)
            d = d.clamp(-MAX_SHIFT, MAX_SHIFT)
            out = (e + d).clamp(0, 1) ** 2
        r, g, b = out.unbind(-1)
        pale = 1 - _smooth((g - torch.minimum(r, b)) / g.clamp_min(1e-6), 0.35, 0.6)
        g = g - _smooth(g, 0.5, 0.75) * pale * (g - torch.maximum(r, b)).clamp_min(0)
        return torch.stack([r, g, b], -1)

    def seen(self, e, u, v, seen):
        m = e.amax(-1).clamp_min(1e-3)
        x, y = (u - 0.5 * v) / m, 0.87 * v / m
        hue = torch.remainder(torch.atan2(y, x) * (HUES / (2 * math.pi)), HUES)
        table = self.tensor([*seen, seen[0], seen[0]])
        i = hue.long()
        most = table[i] + (hue - i) * (table[i + 1] - table[i])
        return (1 - _smooth(torch.hypot(x, y) - most, *SEEN_FADE))[..., None]

    def calm(self, x, calm):
        h, w = x.shape[:2]
        field = current_region(h, w).fields.get(CALM_FIELD)
        if field is None:
            field = calm_field(shrink(x.cpu().numpy()), calm)
        f = self.upload(sample_resized(field, h, w))
        y = _y(x).clamp_min(1e-6)[..., None]
        c = f[..., :1] * (x[..., ::2] / y - 1) + f[..., 1:]
        r, b = (y * (1 + c)).unbind(-1)
        wr, wg, wb = (float(v) for v in LUMA)
        return torch.stack([r, (y[..., 0] - wr * r - wb * b) / wg, b], -1).clamp_min(0)

    def dehaze(self, x, amount, key):
        field = current_region(*x.shape[:2]).fields.get(f"dehaze:{key}")
        if field is None:
            from lumora.single.detail import dehaze

            return self.upload(dehaze(x.cpu().numpy(), amount, key))
        air, t = field
        a = self.tensor(air)
        disp = self.transfer(x)
        if t is None:
            out = disp + (-amount) * 0.6 * (a - disp)
        else:
            tr = self.upload(sample_resized(t, *x.shape[:2])).clamp(0.1, 1)
            out = (disp - a) / tr[..., None] + a
        return self.transfer(out, False) + (x - 1).clamp_min(0)

    def curve(self, x, p):
        if p.is_identity():
            return x
        key = p.model_dump_json()
        if self.curve_key != key:
            master = [pchip(p.master)] if p.master else []
            self.curves = [self.tensor(_linear_domain_table(master + ([pchip(c)] if c else [])))
                           for c in (p.red, p.green, p.blue)]
            self.curve_key = key
        idx = (x.clamp(0, 1).sqrt() * (_CURVE_N - 1) + 0.5).int()
        return (torch.stack([t[idx[..., i]] for i, t in enumerate(self.curves)], -1)
                + (x - 1).clamp_min(0))

    def color(self, x, p):
        if p.temperature_shift or p.tint_shift:
            x = x @ self.tensor(relative_shift_matrix(p.temperature_shift, p.tint_shift)).T
        if not (p.saturation or p.vibrance):
            return x
        y = _y(x)[..., None]
        c = x - y
        sat = c.abs().amax(-1, keepdim=True) / y.clamp_min(1e-6)
        k = 1 + p.saturation + p.vibrance * (1 - sat.clamp(0, 1))
        d = c @ self.tensor(WORK_TO_SRGB).T
        peak = (y + d).amax(-1, keepdim=True).clamp_min(1)
        r = torch.maximum(-d / y.clamp_min(1e-12),
                          d / (peak - y).clamp_min(1e-12)).amax(-1, keepdim=True)
        top = r.clamp_min(CEILING)
        start = torch.minimum(r.clamp_min(KNEE), top - 1e-3)
        soft = torch.maximum(_soft_knee(k * r, start, top), r) / r.clamp_min(1e-12)
        scale = torch.where((k <= 1) | (r <= 0), k, torch.where(r >= CEILING, 1.0, soft))
        return y + c * scale

    def hsl(self, img, p):
        import cv2

        from lumora.core.image import linear_to_srgb
        from lumora.single.color import _HUE_BINS, _channel_max, hue_tables

        # Preserve OpenCV hue bin boundaries, including near-neutral pixels.
        # A one-ulp difference in the transfer function can change the discrete
        # hue lookup. Encode alongside the existing host OpenCV conversion.
        headroom = np.maximum(_channel_max(img), 1.0)
        disp = linear_to_srgb(img / headroom).astype(np.float32, copy=False)
        hsv = self.upload(cv2.cvtColor(disp, cv2.COLOR_RGB2HSV))
        peak = self.upload(headroom)
        h, s, v = hsv.unbind(-1)
        hue, sat, lum = hue_tables(p)
        idx = (h * (_HUE_BINS / 360)).int() % _HUE_BINS
        if hue.any():
            h = (h + self.tensor(hue)[idx]) % 360
        new = (s * (1 + self.tensor(sat)[idx])).clamp_min(0)
        top = s.clamp_min(CEILING)
        knee = torch.minimum(s.clamp_min(KNEE), top - 1e-3)
        s = torch.where(new > s, torch.maximum(_soft_knee(new, knee, top), s), new.clamp_max(1))
        adjusted = torch.stack((h, s, v), -1)
        rgb = self.upload(cv2.cvtColor(adjusted.cpu().numpy(), cv2.COLOR_HSV2RGB))
        rgb = self.transfer(rgb, False)
        if lum.any():
            rgb *= (self.tensor(lum)[idx] * s).exp2()[..., None]
        return (rgb * peak).cpu().numpy()

    def grading(self, x, p):
        if p == type(p)():
            return x
        y = self.transfer(_y(x))
        pivot = float(np.clip(0.5 - 0.3 * p.balance, 0.1, 0.9))
        s = 1 - _smooth(y, 0, pivot)
        h = _smooth(y, pivot, 1)
        for wheel, w in ((p.shadows, s), (p.midtones, 1 - s - h), (p.highlights, h)):
            w = w[..., None]
            if wheel.saturation:
                tint = self.tensor(_hue_tint(wheel.hue_deg))
                x = x * (1 + w * wheel.saturation * 0.5 * (tint - 1))
            if wheel.luminance:
                x = x * (w * wheel.luminance * 0.5).exp2()
        return x

    def grade(self, img, p, local=False):
        tone = p.tone
        moves = tone.contrast or tone.shadows or tone.highlights or tone.whites or tone.blacks
        if (not moves and p.curve.is_identity() and p.color == type(p.color)()
                and not (local and tone.exposure_ev and not self.auto)):
            if local and p.tone.exposure_ev:
                from lumora.single.tone import apply_tone

                return apply_tone(img, tone, current_region(*img.shape[:2]).white)
            return img
        x = start = self.upload(img)
        white = current_region(*img.shape[:2]).white
        if local:
            x = _expose(x, tone.exposure_ev, white)
            white = exposed_white(white, tone.exposure_ev)
        x = _tone(x, tone, white)
        if moves or (local and tone.exposure_ev < 0):
            x = _keep_gold(start, x)
        x = self.curve(x, p.curve)
        return self.color(x, p.color).cpu().numpy()

    def denoise(self, x, d):
        peak = x.amax(-1, keepdim=True).clamp_min(1)
        disp = self.transfer(x / peak)
        y = _y(disp)
        col = disp - y[..., None]
        if d.noise_luminance:
            luma = d.noise_luminance
            r = 1 + round(3 * luma)
            base = _guided(y, r, (0.004 + 0.03 * luma) ** 2)
            y = y + (base - y) * min(1, 0.5 + luma)
        if d.noise_color:
            r = 2 + round(6 * d.noise_color)
            eps = (0.01 + 0.04 * d.noise_color) ** 2
            for _ in range(2):
                col = _guided(col, r, eps, half=min(col.shape[:2]) >= 64)
        return self.transfer(y[..., None] + col, False) * peak

    def presence(self, img, p):
        from lumora.single.filters import image_scale

        if not (p.clarity or p.texture):
            return img
        diag = image_scale(img)
        # For a texture-only preview, transfer overhead exceeds the blur savings.
        if self.auto and not p.clarity and diag <= 1900:
            from lumora.single.detail import apply_presence

            return apply_presence(img, p.model_copy(update={"dehaze": 0.0}))
        x = self.upload(img)
        y = _y(x).clamp_min(1e-6).log2()
        delta = 0
        if p.clarity:
            base = _guided(y, max(2, int(0.015 * diag)), 0.15)
            mid = (-((y - float(np.log2(0.18))) ** 2) / 18).exp()
            delta = p.clarity * 0.8 * (y - base) * mid
        if p.texture:
            fine = _gaussian(y, max(0.7, 0.0015 * diag))
            coarse = _gaussian(y, max(2.0, 0.008 * diag))
            delta = delta + p.texture * 1.2 * (fine - coarse)
        return (x * delta.exp2()[..., None]).cpu().numpy()

    def sharpen(self, img, d):
        x = self.upload(img)
        y = _y(x).clamp_min(1e-6)
        yd = self.transfer(y)
        detail = yd - _gaussian(yd, d.sharpen_radius)
        if d.sharpen_masking:
            smooth = _gaussian(yd, 1)
            pad = torch.nn.functional.pad(smooth[None, None], (1, 1, 1, 1), "reflect")[0, 0]
            dx = pad[:, 2:] - pad[:, :-2]
            dy = pad[2:] - pad[:-2]
            gx = dx[:-2] + 2 * dx[1:-1] + dx[2:]
            gy = dy[:, :-2] + 2 * dy[:, 1:-1] + dy[:, 2:]
            lo = 0.2 * d.sharpen_masking
            detail = detail * _smooth(torch.hypot(gx, gy), lo * 0.5, lo + 1e-3)
        ny = self.transfer(yd + d.sharpen_amount * detail, False)
        return (x * torch.where(y < 1, ny / y, 1.0)[..., None]).cpu().numpy()

    def film(self, img, p, seed):
        from lumora.single.film import STOCKS
        from lumora.single.filters import coord_noise

        x = self.upload(img)
        if p.lut:
            from lumora.single.lut import load_lut

            lut = load_lut(p.lut)
            x = self.lut(x, lut, p.lut_strength)
        if not p.stock:
            return x.cpu().numpy()
        if p.stock not in STOCKS:
            raise ValueError(f"unknown film stock {p.stock!r}; available: {sorted(STOCKS)}")
        s = STOCKS[p.stock]
        look = (x @ self.tensor(s["matrix"]).T).clamp_min(0)
        if s["shoulder"] < 1:
            look = look / (look + s["shoulder"] * (1 - look).clamp_min(0) + 1e-6)
        look = look + s["toe"] * (1 - look)
        if p.halation:
            glow = _gaussian((look - 0.8).clamp_min(0), 12)
            look += p.halation * (glow * self.tensor([1, 0.35, 0.15]))
        if p.grain:
            noise = self.upload(coord_noise(*x.shape[:2], seed, salt=2))
            look += p.grain * 0.04 * noise[..., None] * look.mean(-1, keepdim=True).sqrt()
        return (x + (look - x) * p.strength).cpu().numpy()

    def lut(self, x, lut, strength):
        from lumora.core.color import SRGB_TO_WORK

        rgb = x @ self.tensor(WORK_TO_SRGB).T
        low = rgb.amin(-1, keepdim=True)
        y = (rgb * self.tensor([0.2126729, 0.7151522, 0.0721750])).sum(-1, keepdim=True)
        y = y.clamp_min(0)
        t = y / (y - low).clamp_min(1e-12)
        inside = torch.where(low < 0, y + (rgb - y) * t, rgb).clamp(0, 1)
        lo, hi = self.tensor(lut.domain_min), self.tensor(lut.domain_max)
        grid = ((self.transfer(inside) - lo) / (hi - lo)).clamp(0, 1) * 2 - 1
        table = self.tensor(lut.table).permute(3, 0, 1, 2)
        mapped = torch.nn.functional.grid_sample(table[None], grid.flip(-1)[None, None],
                                                 align_corners=True)[0, :, 0].permute(1, 2, 0)
        delta = (self.transfer(mapped, False) - inside) @ self.tensor(SRGB_TO_WORK).T
        return x + delta * strength

    def effects(self, img, p, seed):
        from lumora.single.effects import grain_noise

        x = self.upload(img)
        h, w = x.shape[:2]
        reg = current_region(h, w)
        if p.vignette:
            u = torch.arange(w, device=x.device, dtype=x.dtype) + reg.x0
            v = torch.arange(h, device=x.device, dtype=x.dtype) + reg.y0
            u = u / max(1, reg.full_w - 1) * 2 - 1
            v = v / max(1, reg.full_h - 1) * 2 - 1
            power = 2 + 4 * max(0, -p.vignette_roundness)
            if p.vignette_roundness > 0:
                v *= 1 + p.vignette_roundness * (reg.full_h / reg.full_w - 1)
            dist = (u.abs().pow(power) + v[:, None].abs().pow(power)).pow(1 / power)
            start = 0.2 + 0.9 * p.vignette_midpoint
            end = start + 0.15 + 0.85 * p.vignette_feather
            f = _smooth(dist, start, end)[..., None] * abs(p.vignette)
            x = x * (1 - f) if p.vignette < 0 else x * (1 - f) + f
        if p.grain:
            noise = self.upload(grain_noise(h, w, p, seed))
            y = _y(x).clamp(0, 1)
            amp = p.grain * 0.05 * y.sqrt() * (1.2 - y)
            x = x * (1 + amp / y.clamp_min(1e-3) * noise)[..., None]
        return x.clamp_min(0).cpu().numpy()


def _reflect(x, dim, radius):
    """Symmetric padding, including the edge pixel as in OpenCV BORDER_REFLECT."""
    n = x.shape[dim]
    i = torch.arange(-radius, n + radius, device=x.device) % (2 * n)
    return x.index_select(dim, torch.minimum(i, 2 * n - 1 - i))


def _box(x, r):
    # Accumulate in double precision to preserve variance in flat, bright areas.
    if x.device.type == "mps":
        from lumora.single.filters import box

        return torch.as_tensor(box(x.cpu().numpy(), r), device=x.device)
    k = 2 * r + 1
    for dim in (0, 1):
        n = x.shape[dim]
        sums = _reflect(x, dim, r).cumsum(dim, dtype=torch.float64)
        first = sums.narrow(dim, k - 1, n).clone()
        first.narrow(dim, 1, n - 1).sub_(sums.narrow(dim, 0, n - 1))
        x = first
    return (x / (k * k)).float()


def _resample_axis(x, dim, total, origin, extent, factor, down):
    """Use the full-image sampling grid, including fractional edge pixels.

    There are total // factor bins across the original axis.
    Tile halos supply the extra pixels consumed by the filter.
    """
    length = total // factor
    scale = total / length
    first = origin * length // total
    stop = ((origin + extent) * length + total - 1) // total

    def gather(idx, weights):
        pos = torch.as_tensor(idx.clip(0, x.shape[dim] - 1), device=x.device)
        shape = [1] * x.ndim
        shape[dim] = len(idx)
        weight = torch.as_tensor(weights, dtype=x.dtype, device=x.device).view(shape)
        return x.index_select(dim, pos) * weight

    if down:
        left = np.arange(first, stop) * scale - origin
        right = left + scale
        ix = np.floor(left).astype(np.int64)
        result = 0
        for k in range(int(np.ceil(scale)) + 1):
            pos = ix + k
            overlap = np.minimum(right, pos + 1) - np.maximum(left, pos)
            result = result + gather(pos, overlap.clip(0, 1) / scale)
        return result
    pos = (origin + np.arange(extent) + 0.5) / scale - 0.5 - first
    ix = np.floor(pos).astype(np.int64)
    t = pos - ix
    return gather(ix, 1 - t) + gather(ix + 1, t)


def _resize(x, shape, factor, down):
    h, w = shape
    reg = current_region(h, w)
    top, bottom, left, right = reg.sampling or (0, reg.full_h, 0, reg.full_w)
    height, width = bottom - top, right - left
    y, u = reg.y0 - top, reg.x0 - left
    if factor == 2 and all(i % factor == 0 for i in (height, width, y, u, h, w)):
        src = x[..., None] if x.ndim == 2 else x
        size = (h // factor, w // factor) if down else (h, w)
        resized = torch.nn.functional.interpolate(
            src.permute(2, 0, 1)[None], size=size, mode="area" if down else "bilinear")
        out = resized[0].permute(1, 2, 0)
        return out[..., 0] if x.ndim == 2 else out
    x = _resample_axis(x, 1, width, u, w, factor, down)
    return _resample_axis(x, 0, height, y, h, factor, down)


def _guided(x, r, eps, half=False):
    low = _resize(x, x.shape[:2], 2, True) if half else x
    if half:
        r = max(1, r // 2)
    mean = _box(low, r)
    var = _box(low * low, r) - mean * mean
    a = var / (var + eps)
    b = mean - a * mean
    a, b = _box(a, r), _box(b, r)
    if half:
        a = _resize(a, x.shape[:2], 2, False)
        b = _resize(b, x.shape[:2], 2, False)
    return a * x + b


def _gaussian(x, sigma):
    import cv2

    if sigma <= 0:
        return x
    h, w = x.shape[:2]
    factor = int(sigma // 4)
    if factor >= 2 and min(h, w) // factor >= 8:
        small = _resize(x, (h, w), factor, True)
        return _resize(_gaussian(small, sigma / factor), (h, w), factor, False)
    k = round(sigma * 8 + 1) | 1
    weights = cv2.getGaussianKernel(k, sigma, cv2.CV_32F).ravel()
    kernel = torch.as_tensor(weights, device=x.device)
    for dim in (0, 1):
        padded = _reflect(x, dim, k // 2)
        if x.device.type == "cpu":
            # Vector reductions can vary with the tile width at a transfer-table boundary.
            n = x.shape[dim]
            x = padded.narrow(dim, 0, n) * kernel[0]
            for i in range(1, k):
                x += padded.narrow(dim, i, n) * kernel[i]
        else:
            x = (padded.unfold(dim, k, 1) * kernel).sum(-1)
    return x
