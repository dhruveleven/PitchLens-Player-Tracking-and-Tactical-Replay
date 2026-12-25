import cv2
import numpy as np
import pytest

from pitchlens.pitch import (
    LANDMARKS, LENGTH, WIDTH, Lens, apply, camera_step, find_bend, follow, from_marks, line_image, pitch_lines, refine,
    to_metres, to_pixels,
)

W, H = 1280, 720


def camera(pan: float = 0.0) -> np.ndarray:
    """Homography of a camera 25 m up and 45 m behind the near touchline, turned by `pan` degrees."""
    a, tilt = np.radians(pan), np.radians(20)
    # Pitch x to the right, y towards the camera, height up.
    right = np.array([np.cos(a), np.sin(a), 0])
    ahead = np.array([np.sin(a) * np.cos(tilt), -np.cos(a) * np.cos(tilt), -np.sin(tilt)])
    down = np.cross(ahead, right)
    down = down if down[2] < 0 else -down
    r, centre = np.stack([right, down, ahead]), np.array([LENGTH / 2, WIDTH + 45, 25.0])
    k = np.array([[1100, 0, W / 2], [0, 1100, H / 2], [0, 0, 1]])
    h = k @ np.column_stack([r[:, 0], r[:, 1], -r @ centre])
    return h / np.linalg.norm(h)


def picture(h: np.ndarray, lens: Lens) -> np.ndarray:
    frame = np.full((H, W, 3), (40, 120, 60), np.uint8)
    for line in pitch_lines():
        for a, b in zip(line[:-1], line[1:]):
            dots = to_pixels(h, lens, np.linspace(a, b, 60))
            for p, q in zip(dots[:-1], dots[1:]):
                if np.isfinite([p, q]).all():
                    cv2.line(frame, tuple(np.round(p).astype(int).tolist()), tuple(np.round(q).astype(int).tolist()), (230, 230, 230), 3)
    return frame


def visible(h, lens):
    names = list(LANDMARKS)
    p = to_pixels(h, lens, np.array([LANDMARKS[n] for n in names]))
    return {n: tuple(xy) for n, xy in zip(names, p) if np.isfinite(xy).all() and 0 < xy[0] < W and 0 < xy[1] < H}


def gap(a, b, lens):
    """Largest distance, in metres, between two mappings over the part of the pitch in view."""
    pixels = np.array([(x, y) for x in range(100, W, 200) for y in range(250, H, 100)], float)
    one, two = to_metres(a, lens, pixels), to_metres(b, lens, pixels)
    on = (one >= 0).all(1) & (one <= [LENGTH, WIDTH]).all(1)
    assert on.sum() > 5
    return np.linalg.norm(one - two, axis=1)[on].max()


def test_marks_give_back_the_camera():
    lens, h = Lens(W, H), camera(10)
    assert gap(h, from_marks(visible(h, lens)), lens) < 0.01


def test_too_few_unknown_or_lined_up_marks_are_refused():
    marks = visible(camera(), Lens(W, H))
    with pytest.raises(ValueError):
        from_marks(dict(list(marks.items())[:3]))
    with pytest.raises(ValueError):
        from_marks({**marks, "corner shop": (1, 1)})
    lined_up = ["halfway far", "halfway near", "circle far", "circle near", "centre spot"]
    h = camera()
    points = to_pixels(h, Lens(W, H), np.array([LANDMARKS[n] for n in lined_up]))
    with pytest.raises(ValueError):
        from_marks(dict(zip(lined_up, map(tuple, points))))


def test_pixels_and_metres_are_inverse_with_a_bent_lens():
    lens, h, spots = Lens(W, H, -0.04), camera(5), np.array([[40.0, 20], [60, 50], [70, 34]])
    assert np.allclose(to_metres(h, lens, to_pixels(h, lens, spots)), spots, atol=1e-3)


def test_points_behind_the_camera_have_no_pixel():
    assert np.isnan(apply(camera(), [(LENGTH / 2, WIDTH + 200)])).all()


def test_lines_pull_a_wrong_mapping_into_place():
    lens, h = Lens(W, H), camera(8)
    lines = line_image(picture(h, lens), [])
    off = np.array([[1, 0, 5], [0, 1, -4], [0, 0, 1.0]]) @ h
    fit = refine(off, lines, lens)
    assert gap(h, off, lens) > 0.4
    assert gap(h, fit.h, lens) < 0.15 and fit.support > 0.9


def test_without_lines_the_mapping_stays_put():
    h = camera()
    fit = refine(h, np.zeros((H, W), np.uint8), Lens(W, H))
    assert np.allclose(fit.h, h) and fit.support == 0


def test_lens_bend_is_found():
    lens, h = Lens(W, H, -0.04), camera(12)
    assert find_bend([(h, line_image(picture(h, lens), []))]) == pytest.approx(-0.04, abs=0.008)


def test_people_are_not_lines():
    frame = np.full((H, W, 3), (40, 120, 60), np.uint8)
    frame[300:340, 500:506] = 230
    assert line_image(frame, []).any() and not line_image(frame, [(498, 298, 508, 342)]).any()


def test_camera_step_measures_a_pan():
    noise = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 256, (H, W + 40), np.uint8), (9, 9), 0)
    noise = cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX)
    step = camera_step(noise[:, 20:-20], noise[:, 13:-27], [])
    assert np.allclose(apply(step, [(600, 300)]), [(607, 300)], atol=0.2)


def test_following_corrects_drift_and_stops_at_a_cut():
    lens, pans = Lens(W, H), [8 - f for f in range(12)]
    views = [camera(p) for p in pans]
    lines = [line_image(picture(h, lens), []) for h in views]
    drift = np.array([[1, 0, 1.5], [0, 1, 1], [0, 0, 1.0]])  # an error the camera measurement makes every frame
    steps = [np.eye(3)] + [drift @ b @ np.linalg.inv(a) for a, b in zip(views, views[1:])]
    shots = [0] * 10 + [1] * 2
    fits = follow({4: views[4]}, steps, shots, lines.__getitem__, lens)
    assert all(gap(views[f], fits[f].h, lens) < 0.3 for f in range(10))
    assert fits[10] is None and fits[11] is None
