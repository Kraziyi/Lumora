"""OpenCV affine interpolation compatibility for torch backends."""

import cv2
import numpy as np


def continuous_interpolation():
    # Some OpenCV builds interpolate float RGB continuously, others round to 1/32.
    ramp = np.tile(np.arange(16, dtype=np.float32), (16, 1))
    warp = np.float32([[1, 0, -0.01], [0, 1, 0]])
    return cv2.warpAffine(ramp, warp, (16, 16), borderMode=cv2.BORDER_REPLICATE)[8, 8] > 8
