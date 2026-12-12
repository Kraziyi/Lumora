"""Quality benchmark: render the curated real-RAW set and compare with reference renderings.

References, per sample, when present on this machine:
  lightroom  the owner's exported JPEG next to the RAW (an edited look, not a neutral
             render; it is the target for AI base grading)
  darktable  `darktable-cli` default rendering (only with --darktable and darktable-cli on
             PATH; cached in the output folder)

    python -m benchmarks.quality.run --samples-dir ~/Pictures [--params look.json]
        [--only id1,id2] [--max-side 2048] [--darktable] [--out benchmarks/quality/_out]

Writes, to the output folder (git-ignored): one side-by-side JPEG per sample, results.json
and index.html. Originals are opened read-only and never modified.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from benchmarks.quality import metrics
from benchmarks.quality.samples import load_manifest, locate, reference_jpg, samples_dir

DEFAULT_OUT = Path(__file__).with_name("_out")


def to_display(linear: np.ndarray) -> np.ndarray:
    """Working space -> gamut-mapped sRGB in [0, 1], exactly as Lumora exports."""
    from lumora.core.io import to_display as export_display

    return export_display(linear).astype(np.float32)


def read_srgb(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), np.uint8)  # works with non-ASCII paths on Windows
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def write_jpg(path: Path, srgb: np.ndarray) -> None:
    bgr = cv2.cvtColor((np.clip(srgb, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError(f"cannot encode {path}")
    buf.tofile(str(path))


def darktable_reference(raw: Path, cache: Path) -> Path | None:
    exe = shutil.which("darktable-cli")
    if not exe:
        return None
    out = cache / f"{raw.stem}.jpg"
    if not out.exists():
        cache.mkdir(parents=True, exist_ok=True)
        subprocess.run([exe, str(raw), str(out), "--width", "2048", "--height", "2048",
                        "--apply-custom-presets", "false", "--core", "--library", ":memory:",
                        "--conf", "plugins/imageio/format/jpeg/quality=95"],
                       check=True, capture_output=True)
    return out if out.exists() else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--samples-dir", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--params", type=Path, default=None, help="EditParams JSON (default: as shot)")
    ap.add_argument("--only", default=None, help="comma list of sample ids")
    ap.add_argument("--max-side", type=int, default=2048,
                    help="downscale after decode, before render (0 = full size)")
    ap.add_argument("--half-size", action="store_true", help="LibRaw half-size decode (faster)")
    ap.add_argument("--darktable", action="store_true", help="also compare with darktable-cli")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)

    from lumora.core.params import EditParams
    from lumora.core.raw import decode
    from lumora.single.render import render

    man = load_manifest(a.manifest) if a.manifest else load_manifest()
    samples = man.samples
    if a.only:
        keep = set(a.only.split(","))
        samples = [s for s in samples if s.id in keep]
    root = samples_dir(a.samples_dir)
    print(f"locating {len(samples)} samples under {root} ...", file=sys.stderr)
    paths = locate(samples, root)
    params = (EditParams.model_validate_json(a.params.read_text(encoding="utf-8"))
              if a.params else EditParams())
    a.out.mkdir(parents=True, exist_ok=True)

    results = []
    for s in samples:
        rec: dict = {"id": s.id, "make": s.make, "model": s.model, "scene": s.scene,
                     "lighting": s.lighting}
        raw = paths.get(s.id)
        if raw is None:
            rec["status"] = "missing"
            results.append(rec)
            print(f"{s.id:<24} missing", file=sys.stderr)
            continue
        try:
            t0 = time.perf_counter()
            frame = decode(raw, half_size=a.half_size)
            rec["decode_s"] = round(time.perf_counter() - t0, 2)
            img = frame.data
            rec["decoded_shape"] = list(img.shape[:2])
            if a.max_side:
                img = metrics.resize_long(img, a.max_side) if max(img.shape[:2]) > a.max_side \
                    else img
            t0 = time.perf_counter()
            out = to_display(render(img, params, meta=frame.exif))
            rec["render_s"] = round(time.perf_counter() - t0, 2)
            rec["stats"] = metrics.stats(metrics.resize_long(out))
            panels = [out]
            refs = {}
            if (j := reference_jpg(raw)) is not None:
                refs["lightroom"] = j
            if a.darktable and (d := darktable_reference(raw, a.out / "_darktable")):
                refs["darktable"] = d
            for name, rp in refs.items():
                ref = read_srgb(rp)
                rec[name] = metrics.compare(out, ref)
                rec[name]["ref_stats"] = metrics.stats(metrics.resize_long(ref))
                panels.append(ref)
            write_jpg(a.out / f"{s.id}.jpg", metrics.side_by_side(panels))
            rec["status"] = "ok"
        except Exception as e:  # noqa: BLE001 - one bad file must not stop the run
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"
        results.append(rec)
        lr = rec.get("lightroom", {})
        print(f"{s.id:<24} {rec['status']:<6} "
              f"dE={lr.get('deltaE76_mean', float('nan')):5.1f} "
              f"ssim={lr.get('ssim_L', float('nan')):.3f} "
              f"L={rec.get('stats', {}).get('mean_L', float('nan')):5.1f}"
              f"/{lr.get('ref_stats', {}).get('mean_L', float('nan')):5.1f}", file=sys.stderr)

    summary = {"params": params.model_dump(mode="json"), "max_side": a.max_side,
               "results": results}
    (a.out / "results.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (a.out / "index.html").write_text(_html(results), encoding="utf-8")
    print(f"wrote {a.out / 'index.html'}", file=sys.stderr)
    return 0 if all(r["status"] == "ok" for r in results) else 1


def _html(results: list[dict]) -> str:
    rows = []
    for r in results:
        lr = r.get("lightroom", {})
        info = " · ".join(html.escape(str(x)) for x in (
            r["id"], r["make"], r["scene"], r["lighting"], r["status"],
            f"ΔE {lr['deltaE76_mean']:.1f}" if "deltaE76_mean" in lr else "",
            f"SSIM {lr['ssim_L']:.3f}" if "ssim_L" in lr else "") if x)
        img = f'<img src="{html.escape(r["id"])}.jpg">' if r["status"] == "ok" else ""
        rows.append(f"<figure><figcaption>{info}</figcaption>{img}</figure>")
    return ("<!DOCTYPE html><meta charset=utf-8><title>Lumora quality benchmark</title>"
            "<style>body{font:14px system-ui;background:#111;color:#ddd}"
            "img{max-width:100%}figure{margin:0 0 24px}</style>"
            "<p>left: Lumora · then: Lightroom export · darktable (if run)</p>"
            + "".join(rows))


if __name__ == "__main__":
    sys.exit(main())
