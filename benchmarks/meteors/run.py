"""Meteor benchmark: run detection (and the rule review) on a sequence and score it
against the owner's hand-confirmed meteors.

    python -m benchmarks.meteors.run samples/raw/perseids-D [--truth meteors.truth.json]
        [--max-side 2400] [--sensitivity 5] [--out result.json] [--history hist.jsonl]

The ground truth defaults to `meteors.truth.json` in the sequence folder (format in
`benchmarks/meteors/truth.py`). Photos are opened read-only. Prints the score as JSON:
recall, precision (when the truth is complete), recall by streak length and label, every
miss and false positive (with the review's label: plane, satellite, noise, ...) and the
runtime. Record the numbers for each detection change in its PR description.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from benchmarks.meteors.score import Detection, Score, score
from benchmarks.meteors.truth import TruthError, TruthSet, load_truth

IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".heic", ".heif", ".hif"}
TRUTH_NAME = "meteors.truth.json"


def sequence_files(folder: Path, truth: TruthSet) -> list[str]:
    """The sequence in order: the truth's `files`, else every image in the folder by name."""
    from lumora.core.raw import RAW_SUFFIXES

    if truth.files is not None:
        return list(truth.files)
    ok = IMAGE_SUFFIXES | RAW_SUFFIXES
    return sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ok)


def detect(folder: Path, files: list[str], max_side: int | None = None,
           sensitivity: float = 5.0, horizon_margin: float = 0.03) -> list[Detection]:
    """Every streak `detect_meteors` finds (no per-request cap), at full resolution
    coordinates, labelled by the meteor_review rule fallback."""
    from lumora.ai.meteor import METEOR_REVIEW, MeteorReviewRequest
    from lumora.multi.meteors import detect_in_files, to_candidates

    det = detect_in_files([folder / f for f in files], max_side=max_side,
                          sensitivity=sensitivity, horizon_margin=horizon_margin)
    labels: dict[str, str] = {}
    if det.streaks:
        req = MeteorReviewRequest(candidates=to_candidates(det.streaks, det.frames))
        labels = {v.id: v.label for v in METEOR_REVIEW.fallback(req).verdicts}
    return [Detection(file=files[s.frame], x0=s.x0, y0=s.y0, x1=s.x1, y1=s.y1,
                      length_px=s.length_px, peak=s.peak, frames_present=s.frames_present,
                      label=labels.get(s.id), id=s.id)
            for s in det.full_res_streaks()]


def evaluate(folder: str | Path, truth_path: str | Path | None = None,
             max_side: int | None = None, sensitivity: float = 5.0,
             horizon_margin: float = 0.03, frame_tol: int = 1, dist_tol_px: float = 20.0,
             angle_tol_deg: float = 15.0) -> Score:
    folder = Path(folder)
    truth = load_truth(truth_path or folder / TRUTH_NAME)
    files = sequence_files(folder, truth)
    if not files:
        raise TruthError(f"{folder}: no images found")
    t0 = time.perf_counter()
    dets = detect(folder, files, max_side, sensitivity, horizon_margin)
    res = score(truth, dets, files, frame_tol, dist_tol_px, angle_tol_deg)
    res.runtime_s = round(time.perf_counter() - t0, 2)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m benchmarks.meteors.run",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path, help="Sequence folder (photos, read-only)")
    ap.add_argument("--truth", type=Path, help=f"Ground truth (default: <folder>/{TRUTH_NAME})")
    ap.add_argument("--max-side", type=int, help="Detect on downscaled frames (default: full)")
    ap.add_argument("--sensitivity", type=float, default=5.0)
    ap.add_argument("--horizon-margin", type=float, default=0.03)
    ap.add_argument("--frame-tol", type=int, default=1)
    ap.add_argument("--dist-tol", type=float, default=20.0, help="Pixels, full resolution")
    ap.add_argument("--angle-tol", type=float, default=15.0, help="Degrees")
    ap.add_argument("--out", type=Path, help="Also write the score JSON here")
    ap.add_argument("--history", type=Path, help="Append a one-line summary to this JSONL")
    a = ap.parse_args(argv)
    try:
        res = evaluate(a.folder, a.truth, a.max_side, a.sensitivity, a.horizon_margin,
                       a.frame_tol, a.dist_tol, a.angle_tol)
    except (TruthError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = json.dumps(res.to_dict(), indent=2)
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    if a.history:
        line = {k: getattr(res, k) for k in ("name", "truth", "detected", "matched", "recall",
                                             "precision", "runtime_s")}
        line.update(time=time.strftime("%Y-%m-%dT%H:%M:%S"), max_side=a.max_side,
                    sensitivity=a.sensitivity)
        with a.history.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
