"""Learned mask models. Loaded lazily; weights downloaded to ~/.cache/lumora (never committed).

TODO(phase-2): BiRefNet sky/ground; TODO(phase-3): SAM 2 refine + video, depth, people.
"""

from __future__ import annotations

import numpy as np

from lumora.accel.device import torch_device


class BiRefNetMask:
    name = "birefnet"

    def __init__(self, repo: str = "ZhengPeng7/BiRefNet") -> None:
        self.repo = repo
        self._model = None

    def _load(self):
        from transformers import AutoModelForImageSegmentation

        self._model = AutoModelForImageSegmentation.from_pretrained(
            self.repo, trust_remote_code=True).to(torch_device()).eval()

    def predict(self, img: np.ndarray) -> np.ndarray:  # pragma: no cover - needs weights
        raise NotImplementedError("phase 2: preprocessing + inference + upsample")
