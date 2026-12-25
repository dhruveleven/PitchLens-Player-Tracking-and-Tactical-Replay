"""Link picture positions to metres on the pitch, one homography per frame. No model needed.

Pitch coordinates are metres as the main camera sees them: x runs left to right along the
touchline, y from the far touchline (0) to the near one. A homography here always maps
pitch metres to pixels; invert it to go the other way.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

LENGTH, WIDTH = 105.0, 68.0
BOX_DEPTH, BOX_HALF = 16.5, 20.16
AREA_DEPTH, AREA_HALF = 5.5, 9.16
SPOT, RADIUS = 11.0, 9.15
ARC_HALF = float(np.sqrt(RADIUS**2 - (BOX_DEPTH - SPOT) ** 2))


def _landmarks() -> dict[str, tuple[float, float]]:
    mid = WIDTH / 2
    out = {
        "halfway far": (LENGTH / 2, 0.0),
        "halfway near": (LENGTH / 2, WIDTH),
        "circle far": (LENGTH / 2, mid - RADIUS),
        "circle near": (LENGTH / 2, mid + RADIUS),
        "centre spot": (LENGTH / 2, mid),
    }
    for side, x in (("left", lambda d: d), ("right", lambda d: LENGTH - d)):
        for end, sign in (("far", -1), ("near", 1)):
            out[f"{side} corner {end}"] = (x(0.0), mid + sign * mid)
            out[f"{side} box front {end}"] = (x(BOX_DEPTH), mid + sign * BOX_HALF)
            out[f"{side} box goal line {end}"] = (x(0.0), mid + sign * BOX_HALF)
            out[f"{side} goal area front {end}"] = (x(AREA_DEPTH), mid + sign * AREA_HALF)
            out[f"{side} goal area goal line {end}"] = (x(0.0), mid + sign * AREA_HALF)
            out[f"{side} arc {end}"] = (x(BOX_DEPTH), mid + sign * ARC_HALF)
        out[f"{side} penalty spot"] = (x(SPOT), mid)
    return out


LANDMARKS = _landmarks()


def pitch_lines() -> list[np.ndarray]:
    """Every painted line as a polyline in metres."""
    mid, lines = WIDTH / 2, []
    lines.append(np.array([[0, 0], [LENGTH, 0], [LENGTH, WIDTH], [0, WIDTH], [0, 0]], float))
    lines.append(np.array([[LENGTH / 2, 0], [LENGTH / 2, WIDTH]], float))
    a = np.linspace(0, 2 * np.pi, 121)
    lines.append(np.stack([LENGTH / 2 + RADIUS * np.cos(a), mid + RADIUS * np.sin(a)], 1))
    reach = np.arctan2(ARC_HALF, BOX_DEPTH - SPOT)
    a = np.linspace(-reach, reach, 41)
    for flip in (False, True):
        parts = [
            np.array([[0, mid - h], [d, mid - h], [d, mid + h], [0, mid + h]], float)
            for d, h in ((BOX_DEPTH, BOX_HALF), (AREA_DEPTH, AREA_HALF))
        ]
        parts.append(np.stack([SPOT + RADIUS * np.cos(a), mid + RADIUS * np.sin(a)], 1))
        for p in parts:
            lines.append(np.stack([LENGTH - p[:, 0], p[:, 1]], 1) if flip else p)
    return lines


def _samples(step: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Points along the painted lines, and the line direction at each."""
    points, directions = [], []
    for line in pitch_lines():
        for a, b in zip(line[:-1], line[1:]):
            length = np.linalg.norm(b - a)
            n = max(1, round(length / step))
            points.append(a + (b - a) * ((np.arange(n) + 0.5) / n)[:, None])
            directions.append(np.repeat([(b - a) / length], n, 0))
    return np.concatenate(points), np.concatenate(directions)


SAMPLES, DIRECTIONS = _samples()


def apply(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Move points through a homography. Points behind the camera become NaN."""
    p = np.asarray(points, float).reshape(-1, 2) @ h[:, :2].T + h[:, 2]
    depth = np.where(p[:, 2:] > 1e-9, p[:, 2:], np.nan)
    return p[:, :2] / depth


def _signed(h: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Scale a homography so that points in view have positive depth."""
    h = h / np.linalg.norm(h)
    return -h if h[2] @ [*inside, 1.0] < 0 else h


def from_marks(marks: dict[str, tuple[float, float]]) -> np.ndarray:
    """Homography from named landmarks and where they were clicked."""
    if unknown := set(marks) - set(LANDMARKS):
        raise ValueError(f"unknown landmarks: {sorted(unknown)}")
    if len(marks) < 4:
        raise ValueError("at least 4 marks are needed")
    metres = np.array([LANDMARKS[n] for n in marks])
    pixels = np.array(list(marks.values()), float)
    # Any three points on one line leave too little information when only four are given.
    h, _ = cv2.findHomography(metres, pixels, 0)
    if h is None or np.linalg.cond(h / np.linalg.norm(h, axis=1, keepdims=True)) > 1e8:
        raise ValueError("these marks do not fix the pitch: choose points that are not all on one line")
    return _signed(h, metres.mean(0))


@dataclass(frozen=True)
class Lens:
    """One-number model of barrel or pincushion bend, constant for a clip."""

    width: int
    height: int
    bend: float = 0.0

    def _split(self, points):
        centre = np.array([self.width, self.height]) / 2
        return centre, (np.asarray(points, float).reshape(-1, 2) - centre) / (self.width / 2)

    def straighten(self, points: np.ndarray) -> np.ndarray:
        """Picture pixels to the pixels a perfect lens would give."""
        centre, p = self._split(points)
        return centre + p * (1 + self.bend * (p**2).sum(1, keepdims=True)) * self.width / 2

    def bend_back(self, points: np.ndarray) -> np.ndarray:
        """Inverse of `straighten`. Points far outside the picture become NaN, where the model breaks down."""
        centre, p = self._split(points)
        p[~(np.abs(p) < 2).all(1)] = np.nan
        q = p.copy()
        for _ in range(8):
            q = p / (1 + self.bend * (q**2).sum(1, keepdims=True))
        return centre + q * self.width / 2


def line_image(frame: np.ndarray, boxes: list, outline: np.ndarray | None = None, thickness: int = 17) -> np.ndarray:
    """How strongly each pixel looks like a painted line: thin, brighter than the grass beside it, not a person.

    `outline` is the grass, as found by `tracks.pitch_outline`. Everything outside it is ignored.
    """
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lines = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, np.ones((thickness, thickness), np.uint8))
    lines[lines < 12] = 0
    for x1, y1, x2, y2 in boxes:
        lines[max(0, int(y1) - 3) : int(y2) + 4, max(0, int(x1) - 3) : int(x2) + 4] = 0
    if outline is not None:
        inside = cv2.fillConvexPoly(np.zeros_like(lines), np.round(outline).astype(np.int32), 255)
        lines[cv2.dilate(inside, np.ones((9, 9), np.uint8)) == 0] = 0
    return lines


def camera_step(before: np.ndarray, after: np.ndarray, boxes: list) -> np.ndarray | None:
    """Homography that moves the background of one grey frame onto the next. People are left out."""
    mask = np.full(before.shape, 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        mask[max(0, int(y1) - 5) : int(y2) + 6, max(0, int(x1) - 5) : int(x2) + 6] = 0
    # Take points from every part of the picture, or the crowd would supply nearly all of them.
    rows, cols, points = 4, 6, []
    h, w = before.shape
    for r in range(rows):
        for c in range(cols):
            y, x = r * h // rows, c * w // cols
            cell = (slice(y, y + h // rows), slice(x, x + w // cols))
            found = cv2.goodFeaturesToTrack(before[cell], 40, 0.02, 8, mask=mask[cell])
            if found is not None:
                points.append(found + np.float32([x, y]))
    if not points:
        return None
    points = np.concatenate(points).astype(np.float32)
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, winSize=(21, 21), maxLevel=4)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None, winSize=(21, 21), maxLevel=4)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(back - points).reshape(-1, 2).max(1) < 0.7)
    if good.sum() < 12:
        return None
    step, _ = cv2.findHomography(points[good], moved[good], cv2.RANSAC, 1.5)
    return step


@dataclass(frozen=True)
class Fit:
    h: np.ndarray
    support: float  # share of the painted line in view that was found in the picture
    error: float  # typical distance between the two, in pixels


def _match(h: np.ndarray, lines: np.ndarray, lens: Lens, reach: float):
    """For each visible point of the pitch model, look sideways for the painted line."""
    height, width = lines.shape
    here = apply(h, SAMPLES)
    ahead = apply(h, SAMPLES + 0.05 * DIRECTIONS)
    along = ahead - here
    along /= np.linalg.norm(along, axis=1, keepdims=True) + 1e-12
    normal = np.stack([-along[:, 1], along[:, 0]], 1)
    raw = lens.bend_back(here)
    seen = (raw > reach).all(1) & (raw < [width - 1 - reach, height - 1 - reach]).all(1)
    here, raw, normal, metres = here[seen], raw[seen], normal[seen], SAMPLES[seen]

    offsets = np.arange(-reach, reach + 0.5, 1.0)
    spots = (raw[:, None] + normal[:, None] * offsets[None, :, None]).astype(np.float32)
    if not len(spots):
        return metres, here, normal, np.zeros(0), np.zeros(0, bool)
    strength = cv2.remap(lines, spots[..., 0], spots[..., 1], cv2.INTER_LINEAR).astype(float)
    # The line is where the response is strongest, taken as the centre of a small window around it.
    smooth = cv2.GaussianBlur(strength, (5, 1), 0) * np.exp(-0.5 * (offsets / reach) ** 2)
    peak = smooth.argmax(1)
    near = np.abs(offsets[None] - offsets[peak][:, None]) <= 5
    weight = strength * near
    offset = (weight * offsets).sum(1) / np.maximum(weight.sum(1), 1e-9)
    return metres, here, normal, offset, strength[np.arange(len(peak)), peak] >= 15


def refine(
    h: np.ndarray, lines: np.ndarray, lens: Lens, reaches: tuple[float, ...] = (12, 8, 6, 6), hold: float = 0.01
) -> Fit:
    """Nudge a nearly right homography until the pitch model lies on the painted lines.

    `hold` pulls the answer towards the starting point. It settles directions the visible lines
    say nothing about, and is too weak to matter where they do.
    """
    height, width = lines.shape
    to_unit = np.array([[2 / width, 0, -1], [0, 2 / width, -height / width], [0, 0, 1]])
    from_unit = np.linalg.inv(to_unit)
    scale = width / 2
    gx, gy = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-height / width, height / width, 4))
    grid = np.stack([gx.ravel(), gy.ravel()], 1)
    start = h

    def rows(p):
        x, y = p.T
        o, i = np.zeros_like(x), np.ones_like(x)
        # Effect of the 8 free numbers on the x and y of a point.
        return (np.stack([x, y, i, o, o, o, -x * x, -x * y], 1), np.stack([o, o, o, x, y, i, -y * x, -y * y], 1))

    for reach in reaches:
        _, here, normal, offset, found = _match(h, lines, lens, reach)
        if found.sum() < 20:
            break
        jx, jy = rows(apply(to_unit, here[found]))
        n, r = normal[found], offset[found]
        a = (jx * n[:, :1] + jy * n[:, 1:]) * scale
        spread = max(1.0, 1.5 * np.median(np.abs(r)))
        w = 1 / (1 + (r / spread) ** 2)  # stray matches lose their say
        # How far the current answer has already moved from the start, on a grid over the picture.
        now = apply(to_unit @ h @ np.linalg.inv(start) @ from_unit, grid)
        gjx, gjy = rows(now)
        drift = (now - grid) * scale
        k = hold * found.sum() / len(grid)
        ata = (a * w[:, None]).T @ a + k * scale**2 * (gjx.T @ gjx + gjy.T @ gjy)
        atb = (a * w[:, None]).T @ r - k * scale * (gjx.T @ drift[:, 0] + gjy.T @ drift[:, 1])
        d = np.linalg.solve(ata, atb)
        h = from_unit @ (np.eye(3) + np.array([[d[0], d[1], d[2]], [d[3], d[4], d[5]], [d[6], d[7], 0]])) @ to_unit @ h
        h = h / np.linalg.norm(h)
    _, here, _, offset, found = _match(h, lines, lens, 6)
    if not len(found) or not found.any():
        return Fit(h, 0.0, float("inf"))
    return Fit(h, float(found.mean()), float(np.median(np.abs(offset[found]))))


def find_bend(starts: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Lens bend that lets the pitch model fit best, from (homography, line image) pairs."""

    def cost(bend: float) -> float:
        total = 0.0
        for h, lines in starts:
            lens = Lens(lines.shape[1], lines.shape[0], bend)
            fit = refine(h, lines, lens, (14, 10, 6, 6, 6), 0.0)
            _, _, _, offset, found = _match(fit.h, lines, lens, 6)
            # A line that was not found costs as much as one at the edge of the search.
            total += np.where(found, offset**2, 36.0).mean() if len(found) else 36.0
        return total

    best = min(np.arange(-0.10, 0.101, 0.01), key=cost)
    return float(min(best + np.arange(-0.008, 0.0081, 0.002), key=cost))


def follow(
    anchors: dict[int, np.ndarray],
    steps: list[np.ndarray | None],
    shots: list[int],
    lines_at,
    lens: Lens,
    min_support: float = 0.5,
) -> list[Fit | None]:
    """Carry the mapping from marked frames to every other frame of the same shot.

    `steps[f]` moves frame f - 1 onto frame f. Each frame starts from its neighbour's answer moved by
    the camera, and is then corrected on the painted lines, so errors do not add up. Frames between
    two anchors take whichever is closer. After a cut there is no mapping until the next anchor.
    """
    fits: list[Fit | None] = [None] * len(steps)
    distance = [len(steps) + 1] * len(steps)
    for start, h in anchors.items():
        first = refine(h, lines_at(start), lens, (14, 10, 6, 6), 0.0)
        fits[start], distance[start] = first, 0
        for way in (1, -1):
            f, fit = start, first
            while True:
                g = f + way
                if not 0 <= g < len(steps) or shots[g] != shots[f] or abs(g - start) >= distance[g]:
                    break
                step = steps[max(f, g)]
                if step is None:
                    break
                # The step was measured on the real picture, the mapping lives on the straightened one.
                step = straight_step(step if way == 1 else np.linalg.inv(step), lens)
                guess = step @ fit.h
                guess /= np.linalg.norm(guess)
                new = refine(guess, lines_at(g), lens)
                # With too little paint in view, trust the camera movement alone.
                fit = new if new.support >= min_support else Fit(guess, new.support, new.error)
                f = g
                fits[f], distance[f] = fit, abs(f - start)
    return fits


def straight_step(step: np.ndarray, lens: Lens) -> np.ndarray:
    """The same camera movement, for pictures with the lens bend removed."""
    if not lens.bend:
        return step
    gx, gy = np.meshgrid(np.linspace(0, lens.width, 9), np.linspace(0, lens.height, 6))
    grid = np.stack([gx.ravel(), gy.ravel()], 1)
    return cv2.findHomography(lens.straighten(grid), lens.straighten(apply(step, grid)), 0)[0]


def to_metres(h: np.ndarray, lens: Lens, points: np.ndarray) -> np.ndarray:
    """Picture pixels on the ground to metres on the pitch."""
    return apply(_signed(np.linalg.inv(h), lens.straighten([[lens.width / 2, lens.height * 0.75]])[0]),
                 lens.straighten(points))


def to_pixels(h: np.ndarray, lens: Lens, metres: np.ndarray) -> np.ndarray:
    """Metres on the pitch to picture pixels, NaN when far out of view."""
    return lens.bend_back(apply(h, metres))
