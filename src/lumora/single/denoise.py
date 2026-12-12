"""AI denoise. Phase 3: SCUNet (Apache-2.0) / NAFNet fine-tuned on high-ISO night shots,
run via PyTorch MPS, exported to Core ML for the Swift app."""

from __future__ import annotations

import cv2
import numpy as np


def denoise_classic(img: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Non-local-means placeholder so pipelines run end-to-end before the model lands."""
    from lumora.core.image import linear_to_srgb, srgb_to_linear

    u8 = (linear_to_srgb(img) * 255).astype(np.uint8)
    h = 3 + 12 * strength
    out = cv2.fastNlMeansDenoisingColored(u8, None, h, h, 7, 21)
    return srgb_to_linear(out.astype(np.float32) / 255).astype(np.float32)
