"""One edit decision per scene for many photos (issue #75).

    edit_batch(files, prompt)            one `edit` request per scene, for its middle photo
    edit_batch(files, answers=[...])     apply each plan, sync it to the rest of its scene

Photos taken together that show about the same picture are one scene; the caller can name the
scenes instead. After the sync the exposure and white balance of the photos that show the
same picture are fitted by measurement to the one the plan was made for, within limits and
never on locked fields. Other pictures of a named scene keep their own light: matching the
averages of a golden view and a blue one would turn the gold green.
Local adjustments of the sky, the foreground or a brightness range go along; areas drawn or
circled on one photo do not, and are listed so that the photo gets a look of its own.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lumora.ai import external
from lumora.ai.checks import run_checks, tone_metrics
from lumora.ai.plan import is_locked
from lumora.ai.session import EditSession
from lumora.core.color import luminance_srgb
from lumora.core.params import EditParams
from lumora.core.raw import load
from lumora.ingest.grouping import ShotInfo, _bursts

GAP_S = 60  # a longer pause starts a new scene
UNLIKE = 0.18  # mean difference of the thumbnails (mean 1) that makes another picture
SIDE = 256
# field, limit of the field, furthest the fit may move it
FITTED = (("tone", "exposure_ev", 5.0, 2.0), ("color", "temperature_shift", 1.0, 0.25),
          ("color", "tint_shift", 1.0, 0.25))


def _middle(scene: list[str], brightness: dict[str, float]) -> str:
    ordered = sorted(scene, key=brightness.__getitem__)
    return ordered[len(ordered) // 2]


def find_scenes(paths: list[Path], given: list[list[int]] | None = None
                ) -> Iterator[tuple[str, list[str], list[str]]]:
    """(representative, members, those of them that show the same picture) per scene; the
    representative has the middle brightness.
    given: the scenes as lists of indices into `paths`, each photo once."""
    if given is not None and sorted(i for s in given for i in s) != list(range(len(paths))):
        raise ValueError("scenes must hold every photo's index exactly once")
    shots, looks, brightness = [], {}, {}
    for path in paths:
        frame = load(path, half_size=True)
        exif = frame.exif or {}
        when = exif.get("captured_at") or datetime.fromtimestamp(path.stat().st_mtime)
        shots.append(ShotInfo(str(path), when, exposure_s=exif.get("exposure_time")))
        thumb = cv2.resize(frame.data, (32, 32), interpolation=cv2.INTER_AREA)
        camera = tuple(exif.get(k) for k in ("camera", "lens", "focal_length"))
        looks[str(path)] = camera, thumb / max(float(thumb.mean()), 1e-3)
        brightness[str(path)] = float(np.median(thumb))

    def alike(a: str, b: str) -> bool:
        return looks[a][0] == looks[b][0] and \
            float(np.mean(np.abs(looks[a][1] - looks[b][1]))) <= UNLIKE

    if given is not None:
        scenes = [[str(paths[i]) for i in s] for s in given if s]
    else:
        scenes = []
        for burst in _bursts(shots, gap_s=GAP_S):
            scene: list[str] = []
            for shot in burst:
                if scene and not alike(scene[0], shot.file):
                    scene = []
                if not scene:
                    scenes.append(scene)
                scene.append(shot.file)
    for scene in scenes:
        source = _middle(scene, brightness)
        yield source, scene, [f for f in scene if alike(source, f)]


def signature(session: EditSession, params: EditParams) -> np.ndarray:
    """Median display luminance and the red/green and blue/green ratios of the mean."""
    display = session._display(params, SIDE)
    r, g, b = np.maximum(display.mean(axis=(0, 1), dtype=np.float64), 1e-5)
    return np.array([np.median(luminance_srgb(display)), np.log(r / g), np.log(b / g)])


def match_scene(session: EditSession, params: EditParams, target: np.ndarray) -> EditParams:
    """Fit exposure and white balance so the photo's `signature` meets `target`."""
    fields = [f for f in FITTED if not is_locked(f"{f[0]}.{f[1]}", session.state.locks)]
    if not fields:
        return params
    start = np.array([getattr(getattr(params, k), f) for k, f, _, _ in fields], np.float64)
    limit = np.array([lim for _, _, lim, _ in fields])
    reach = np.array([far for *_, far in fields])
    low, high = np.maximum(start - reach, -limit), np.minimum(start + reach, limit)

    def at(x: np.ndarray) -> tuple[EditParams, np.ndarray]:
        data = params.model_dump()
        for (section, field, _, _), value in zip(fields, x, strict=True):
            data[section][field] = float(value)
        p = EditParams.model_validate(data)
        return p, signature(session, p) - target

    best, error, x = params, np.inf, start
    for _ in range(4):
        p, off = at(x)
        score = float(np.linalg.norm(off))
        if score >= error:
            break
        best, error = p, score
        if score < 0.005:
            break
        slopes = []
        for i in range(len(x)):
            step = -0.04 if x[i] > start[i] else 0.04
            test = x.copy()
            test[i] += step
            slopes.append((at(test)[1] - off) / step)
        move = np.linalg.lstsq(np.stack(slopes, axis=1), -off, rcond=1e-3)[0]
        x = np.clip(x + np.clip(move, -0.5, 0.5), low, high)
    return best


def edit_batch(files: list[str], prompt: str | None = None, answers: list | None = None,
               scenes: list[list[int]] | None = None) -> dict[str, Any]:
    paths = [Path(f).resolve() for f in files]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("give distinct photos")
    if answers is None:
        return _prepare(paths, prompt, scenes)
    return _apply(paths, answers)


def _prepare(paths: list[Path], prompt: str | None, scenes: list[list[int]] | None
             ) -> dict[str, Any]:
    requests, images = [], []
    for source, scene, same in list(find_scenes(paths, scenes)):
        folder = EditSession.open(source).prepare(prompt=prompt)
        d = external.describe(folder, include_spec=False)
        d["members"] = [paths.index(Path(f)) for f in scene]
        d["representative"] = paths.index(Path(source))
        d["image_indices"] = list(range(len(images), len(images) + len(d["images"])))
        images.extend(d.pop("images"))
        requests.append(d)
        heads = {f: EditSession.open(f).state.head for f in scene}
        (folder / "scene.json").write_text(json.dumps({
            "source": source, "heads": heads, "same_picture": same,
            "files": [str(p) for p in paths],
        }), encoding="utf-8")
    return {"requests": requests, "images": images}


def _apply(paths: list[Path], answers: list) -> dict[str, Any]:
    from lumora.ai.batch import sync
    from lumora.ai.cull import sheet

    # Check everything before the first write: the answers belong to these photos, and none
    # of the photos was edited while the representatives were out for a decision.
    names, scenes, covered = [str(p) for p in paths], [], set()
    for item in answers:
        folder = Path(item.request)
        manifest = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
        source, heads = manifest["source"], manifest["heads"]
        if (manifest["files"] != names or not set(heads) <= set(names)
                or source not in heads or covered.intersection(heads)):
            raise ValueError("duplicate scene or different batch files")
        if any(EditSession.open(f).state.head != head for f, head in heads.items()):
            raise ValueError("a photo changed, prepare the batch again")
        covered.update(heads)
        scenes.append((source, list(heads), set(manifest["same_picture"])))
        task, req, ctx = external.load(folder)
        if task.name != "edit" or ctx.get("image") != source:
            raise ValueError("wrong scene request, prepare the batch again")
        if task.parse(req, json.dumps(item.answer)).kind != "plan":
            raise ValueError("each scene needs one edit plan")
    if covered != set(names):
        raise ValueError("provide exactly one answer per scene")
    left: dict[str, list[int]] = {}
    for (source, scene, same), item in zip(scenes, answers, strict=True):
        EditSession.open(source).submit(item.request, item.answer, previews=False)
        for photo in scene:
            for done in sync(source, [photo], scene=True, match_look=photo in same):
                left[done["image"]] = done.get("local_left_out", [])
    photos, thumbs = [], []
    for i, path in enumerate(paths):
        session = EditSession.open(path)
        display = session._display(session.current(), SIDE)
        tone = tone_metrics(display)
        photos.append({"index": i, "p50": tone["p50"], "checks": run_checks(tone),
                       **({"local_left_out": left[str(path)]} if left.get(str(path)) else {})})
        thumbs.append((np.clip(display, 0, 1) * 255 + 0.5).astype(np.uint8))
    output = Path(answers[0].request) / "batch.jpg"
    output.write_bytes(sheet(thumbs, [str(i) for i in range(len(paths))], 1536, SIDE))
    return {"photos": photos, "images": [str(output)],
            "review": [p["index"] for p in photos if p["checks"] or "local_left_out" in p]}
