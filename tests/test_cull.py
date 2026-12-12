import cv2

from lumora.core.image import Frame
from lumora.cull.scoring import tech_score


def test_blur_scores_lower(scene):
    sharp = tech_score(Frame(scene))
    blurred = tech_score(Frame(cv2.GaussianBlur(scene, (0, 0), 3)))
    assert sharp.sharpness > blurred.sharpness
    assert sharp.overall() >= blurred.overall()


def test_clipping_detected(scene):
    s = tech_score(Frame(scene * 20))
    assert s.clipped_highlights > 0.3
