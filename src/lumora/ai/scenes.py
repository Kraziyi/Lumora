"""One external edit decision per scene, synchronised through the normal edit history."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from lumora.ai import external
from lumora.ai.checks import run_checks, tone_metrics
from lumora.ai.frames import downscale
from lumora.ai.plan import is_locked
from lumora.ai.request import encode_jpeg
from lumora.ai.session import EditSession
from lumora.core.color import luminance_srgb
from lumora.core.raw import load
from lumora.ingest.grouping import ShotInfo, _bursts


def groups(paths):
    """Split time bursts when framing, equipment or thumbnail structure changes."""
    shots, features = [], {}
    for path in paths:
        frame = load(path, half_size=True)
        exif = frame.exif or {}
        when = exif.get("captured_at") or datetime.fromtimestamp(path.stat().st_mtime)
        shots.append(ShotInfo(str(path), when, exposure_s=exif.get("exposure_time")))
        thumb = cv2.resize(frame.data, (32, 32), interpolation=cv2.INTER_AREA)
        normal = thumb / max(float(thumb.mean()), .001)
        camera = tuple(exif.get(k) for k in ("camera", "lens", "focal_length", "f_number"))
        features[str(path)] = camera, normal, float(np.median(thumb))
    results = []
    for burst in _bursts(shots, gap_s=60):
        scene = []
        for shot in burst:
            camera, thumb, _ = features[shot.file]
            if scene:
                first, ref, _ = features[scene[0]]
                if first != camera or np.mean(np.abs(thumb - ref)) > .18:
                    scene = []
            if not scene:
                results.append(scene)
            scene.append(shot.file)
    for scene in results:
        ordered = sorted(scene, key=lambda f: features[f][2])
        yield ordered[len(ordered) // 2], scene


def _signature(display):
    # Median display luminance and grey-world red/green and blue/green ratios.
    r, g, b = np.maximum(display.mean(axis=(0, 1), dtype=np.float64), 1e-5)
    return np.array([np.median(luminance_srgb(display)), np.log(r / g), np.log(b / g)])


def match_scene(session, params, target):
    """Fit small numeric deltas to the rendered copy. Never change locked fields."""
    fields = [("tone", "exposure_ev", 5.), ("color", "temperature_shift", 1.),
              ("color", "tint_shift", 1.)]
    fields = [(k, f, lim) for k, f, lim in fields if not is_locked(f"{k}.{f}", session.state.locks)]
    if not fields:
        return params
    start = np.array([getattr(getattr(params, k), f) for k, f, _ in fields], dtype=float)
    limits = np.array([lim for _, _, lim in fields])

    def at(x):
        data = params.model_dump()
        for (section, field, _), value in zip(fields, x, strict=True):
            data[section][field] = float(value)
        p = type(params).model_validate(data)
        return p, _signature(session._display(p, 256)) - target

    best, error = params, np.inf
    x = start.copy()
    for _ in range(4):
        p, delta = at(x)
        score = float(np.linalg.norm(delta))
        if score >= error:
            break
        best, error = p, score
        if score < .005:
            break
        cols = []
        for i in range(len(x)):
            step = -.04 if x[i] > 0 else .04
            test = x.copy()
            test[i] += step
            cols.append((at(test)[1] - delta) / step)
        move = np.linalg.lstsq(np.stack(cols, axis=1), -delta, rcond=.001)[0]
        x = np.clip(x + np.clip(move, -.5, .5), -limits, limits)
    return best


def sheet(images, labels, tile=256):
    """Letterbox mixed orientations without changing the colour of display RGB."""
    cols = int(np.ceil(np.sqrt(len(images))))
    rows = (len(images) + cols - 1) // cols
    grid = np.zeros((rows * tile, cols * tile, 3), np.uint8)
    for i, (img, label) in enumerate(zip(images, labels, strict=True)):
        small = downscale(img, tile)
        h, w = small.shape[:2]
        row, col = divmod(i, cols)
        cell = grid[row * tile:(row + 1) * tile, col * tile:(col + 1) * tile]
        y, x = (tile - h) // 2, (tile - w) // 2
        cell[y:y + h, x:x + w] = np.clip(small * 255 + .5, 0, 255).astype(np.uint8)
        cv2.putText(cell, str(label), (5, 17), cv2.FONT_HERSHEY_SIMPLEX, .55,
                    (255, 255, 80), 1, cv2.LINE_AA)
    return encode_jpeg(grid.astype(np.float32) / 255)


def edit_batch(files, prompt=None, answers=None):
    from lumora.ai.batch import sync

    paths = [Path(f).resolve() for f in files]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("give distinct photos")
    if answers is None:
        scenes = list(groups(paths))
        requests, images = [], []
        for source, scene in scenes:
            folder = EditSession.open(source).prepare(prompt=prompt)
            d = external.describe(folder, include_spec=False)
            d["members"] = [paths.index(Path(f)) for f in scene]
            d["representative"] = paths.index(Path(source))
            d["image_indices"] = list(range(len(images), len(images) + len(d["images"])))
            images.extend(d.pop("images"))
            requests.append(d)
            heads = {f: EditSession.open(f).state.head for f in scene}
            (folder / "scene.json").write_text(json.dumps({
                "source": source, "heads": heads, "files": list(map(str, paths)),
            }), encoding="utf8")
        return {"requests": requests, "images": images}

    # Bind submissions to the original groups and histories. Never overwrite a
    # target edited while the representative was out for review.
    scenes, covered = [], set()
    for item in answers:
        folder = Path(item.request)
        manifest = json.loads((folder / "scene.json").read_text(encoding="utf8"))
        source, heads = manifest["source"], manifest["heads"]
        if (manifest["files"] != list(map(str, paths)) or not set(heads) <= set(manifest["files"])
                or source not in heads or covered.intersection(heads)):
            raise ValueError("duplicate scene or different batch files")
        if any(EditSession.open(f).state.head != head for f, head in heads.items()):
            raise ValueError("a photo changed, prepare the batch again")
        covered.update(heads)
        scenes.append((source, list(heads)))
        task, req, ctx = external.load(folder)
        session = EditSession.open(source)
        if (task.name != "edit" or ctx.get("image") != source
                or ctx.get("head") != session.state.head):
            raise ValueError("wrong or outdated scene request, prepare the batch again")
        if task.parse(req, json.dumps(item.answer)).kind != "plan":
            raise ValueError("each scene needs one edit plan")
    if covered != set(map(str, paths)):
        raise ValueError("provide exactly one answer per scene")
    for (source, scene), item in zip(scenes, answers, strict=True):
        result = EditSession.open(source).submit(item.request, item.answer, previews=False)
        if result["branched"]:
            raise ValueError("representative changed during this batch")
        sync(source, scene, match_scene=True)
    photos, thumbs = [], []
    for i, path in enumerate(paths):
        session = EditSession.open(path)
        display = session._display(session.current(), 256)
        tone = tone_metrics(display)
        photos.append({"index": i, "p50": tone["p50"], "checks": run_checks(tone)})
        thumbs.append(display)
    output = Path(answers[0].request) / "batch.jpg"
    output.write_bytes(sheet(thumbs, range(len(paths))))
    return {"photos": photos, "images": [str(output)],
            "review": [r["index"] for r in photos if r["checks"]]}


def shortlist(files, limit):
    """Show the top technical scores without writing ratings or dropping input files."""
    import secrets

    from lumora.ai.frames import requests_root
    from lumora.core.io import to_display
    from lumora.cull.scoring import tech_score

    rows = []
    for index, path in enumerate(files):
        frame = load(Path(path), half_size=True)
        rows.append({"index": index, "score": round(tech_score(frame).overall(), 4)})
    rows.sort(key=lambda row: -row["score"])
    shown = rows[:limit]
    ids = [row["index"] for row in shown]
    thumbs = [to_display(downscale(load(Path(files[i]), half_size=True).data, 160))
              for i in ids]
    folder = requests_root(files) / f"shortlist-{secrets.token_hex(6)}"
    folder.mkdir(parents=True)
    output = folder / "shortlist.jpg"
    output.write_bytes(sheet(thumbs, ids, 160))
    return {"shown": shown, "total": len(files), "images": [str(output)]}
