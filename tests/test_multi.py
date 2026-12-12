import numpy as np

from lumora.multi.astro_stack import sigma_clip_mean
from lumora.multi.focus import stack_laplacian
from lumora.multi.hdr import fuse, merge_radiance
from lumora.multi.startrail import comet_trails, lighten


def test_sigma_clip_rejects_outlier(rng):
    stack = np.full((9, 4, 4, 3), 0.1, np.float32) + rng.normal(0, 0.001, (9, 4, 4, 3))
    stack[3, 1, 1] = 5.0  # satellite / plane
    out = sigma_clip_mean(stack.astype(np.float32))
    assert abs(out[1, 1, 0] - 0.1) < 0.01


def test_hdr_fuse_shape(scene):
    frames = [scene * 0.25, scene, np.clip(scene * 4, 0, 1)]
    out = fuse(frames, align=False)
    assert out.shape == scene.shape and np.isfinite(out).all()


def test_radiance_recovers_scene(scene):
    t = [0.25, 1.0, 4.0]
    frames = [np.clip(scene * ti, 0, 1) for ti in t]
    out = merge_radiance(frames, t, align=False)
    assert np.allclose(out, scene, atol=0.02)


def test_focus_stack_picks_sharp_halves(scene):
    import cv2

    blur = cv2.GaussianBlur(scene, (0, 0), 4)
    a = scene.copy()
    a[:, 64:] = blur[:, 64:]
    b = scene.copy()
    b[:, :64] = blur[:, :64]
    out = stack_laplacian([a, b], align=False, blur=2)
    err = np.abs(out - scene)[:, 8:-8].mean()
    assert err < np.abs(a - scene)[:, 8:-8].mean()


def test_trails():
    f = [np.zeros((4, 4, 3), np.float32) for _ in range(3)]
    for i in range(3):
        f[i][0, i] = 1
    assert lighten(f)[0, :3].sum() == 9
    assert comet_trails(f, decay=0.5)[-1][0, 0, 0] == 0.25
