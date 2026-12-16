"""Learned mask models (ONNX Runtime, optional extra `lumora[masks]`).

Weights are downloaded on first use to the cache (`LUMORA_CACHE`, default ~/.cache/lumora)
and never committed. Only commercially usable licences (see docs/licenses.md):

- Depth Anything V2 **Small** (Apache-2.0) -> "depth". Base/Large are non-commercial.
- Semantic segmentation: any ADE20K-150 ONNX model the user points `LUMORA_SEG_MODEL` at
  -> "sky", "water", "vegetation", "mountain". No default weights ship until a model with
  a commercial licence is checked and registered in docs/licenses.md.

Each model's `predict` returns low-resolution masks; `lumora.masks.semantic` upsamples
them with a guided filter.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from lumora.core.io import to_display

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def cache_dir() -> Path:
    return Path(os.environ.get("LUMORA_CACHE") or Path.home() / ".cache" / "lumora")


def _session(path: Path):
    import onnxruntime as ort

    providers = ort.get_available_providers()
    if os.environ.get("LUMORA_DEVICE", "").strip().lower() == "cpu":
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), providers=providers)


def _nchw(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Working-space image -> ImageNet-normalised sRGB NCHW at size = (w, h)."""
    rgb = cv2.resize(to_display(np.asarray(img, np.float32)), size,
                     interpolation=cv2.INTER_AREA)
    return ((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None].astype(np.float32)


class DepthAnythingV2Small:
    """Relative depth; output normalised to 0 near .. 1 far (robust percentiles)."""

    name = "depth-anything-v2-small"
    licence = "Apache-2.0"
    provides = ("depth",)
    url = ("https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/"
           "onnx/model.onnx")
    side = 518  # multiple of the ViT patch (14)

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or cache_dir() / "depth_anything_v2_small.onnx"
        self._s = None

    def ready(self) -> bool:
        return self.path.exists()

    def download(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".part")
        urllib.request.urlretrieve(self.url, tmp)  # noqa: S310 - fixed https URL
        tmp.replace(self.path)

    def predict(self, img: np.ndarray) -> dict[str, np.ndarray]:
        if self._s is None:
            self._s = _session(self.path)
        h, w = img.shape[:2]
        s = self.side / max(h, w)
        size = (max(14, round(w * s / 14) * 14), max(14, round(h * s / 14) * 14))
        inp = self._s.get_inputs()[0].name
        disp = np.squeeze(self._s.run(None, {inp: _nchw(img, size)})[0]).astype(np.float32)
        lo, hi = np.percentile(disp, [1, 99])
        near = np.clip((disp - lo) / max(hi - lo, 1e-6), 0, 1)  # disparity: large = near
        return {"depth": 1.0 - near}


# ADE20K-150 class indices (0-based) grouped into Lumora's names.
ADE20K = {
    "sky": (2,),
    "vegetation": (4, 9, 17, 29, 66, 72),  # tree, grass, plant, field, flower, palm
    "mountain": (16, 34, 68),  # mountain, rock, hill
    "water": (21, 26, 60, 113, 128),  # water, sea, river, waterfall, lake
}


class OnnxSegmenter:
    """ADE20K-150 semantic segmentation from a user-supplied ONNX file (logits N x 150 x h x w)."""

    name = "ade20k-onnx"
    provides = tuple(ADE20K)
    side = 512

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._s = None

    def ready(self) -> bool:
        return self.path.exists()

    def predict(self, img: np.ndarray) -> dict[str, np.ndarray]:
        if self._s is None:
            self._s = _session(self.path)
        h, w = img.shape[:2]
        s = self.side / max(h, w)
        size = (max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32))
        inp = self._s.get_inputs()[0].name
        logits = self._s.run(None, {inp: _nchw(img, size)})[0][0].astype(np.float32)
        e = np.exp(logits - logits.max(axis=0, keepdims=True))
        prob = e / e.sum(axis=0, keepdims=True)
        return {k: np.clip(prob[list(ids)].sum(axis=0), 0, 1) for k, ids in ADE20K.items()}


def installed() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def available(download: bool = False) -> list:
    """Models ready to run (segmentation first); download=True fetches missing weights."""
    if not installed():
        return []
    out = []
    seg = os.environ.get("LUMORA_SEG_MODEL")
    if seg and Path(seg).exists():
        out.append(OnnxSegmenter(Path(seg)))
    depth = DepthAnythingV2Small()
    if not depth.ready() and download:
        depth.download()
    if depth.ready():
        out.append(depth)
    return out
