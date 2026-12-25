"""Clean up raw tracks: one role per person, one believable path for the ball. No model needed."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Person:
    track: int
    role: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    team: int | None = None  # 0 or 1, for players only


@dataclass(frozen=True)
class Ball:
    x: float
    y: float
    conf: float
    estimated: bool = False  # filled in between two detections


def beyond(line: tuple[float, float] | None, x: float, y: float, margin: float = 0.0) -> bool:
    """True when a point is on the camera's side of the near touchline, so off the pitch."""
    return line is not None and y > line[0] * x + line[1] + margin


def settle_people(
    frames: Sequence[Sequence[Person]],
    min_frames: int,
    off_pitch: Sequence[Sequence[bool]] | None = None,
) -> list[list[Person]]:
    """Give each track its confidence-weighted majority role, and drop tracks that are not people in the game.

    That means very short tracks, and "players" who are off the pitch most of the time: coaches,
    substitutes, stewards and equipment. Referees may stand there, so they are kept.
    `off_pitch` has one flag for each person in `frames`.
    """
    off_pitch = off_pitch or [[False] * len(people) for people in frames]
    outside: dict[int, int] = defaultdict(int)
    votes: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    seen: dict[int, int] = defaultdict(int)
    for people, flags in zip(frames, off_pitch):
        for p, off in zip(people, flags):
            votes[p.track][p.role] += p.conf
            seen[p.track] += 1
            outside[p.track] += off
    role = {t: max(v, key=v.get) for t, v in votes.items()}
    keep = {t for t, n in seen.items() if n >= min_frames and (role[t] == "referee" or outside[t] <= n / 2)}
    return [[Person(p.track, role[p.track], p.conf, p.box) for p in people if p.track in keep] for people in frames]


def cumulative_warps(steps: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Turn frame-to-frame 2x3 camera warps into 3x3 warps from the first frame to each frame."""
    total, out = np.eye(3), []
    for step in steps:
        total = np.vstack([step, [0, 0, 1]]) @ total
        out.append(total)
    return out


def _move(point: tuple[float, float], start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Where a point that is fixed to the pitch in frame `start` appears in frame `end`."""
    return (end @ np.linalg.solve(start, [*point, 1.0]))[:2]


def resting(
    candidates: Sequence[Sequence[Ball]], warps: Sequence[np.ndarray], shots: Sequence[int], window: int, radius: float
) -> list[list[bool]]:
    """Mark candidates that stay on one spot of the pitch for most of the frames around them."""
    out = []
    for f, options in enumerate(candidates):
        near = [g for g in range(max(0, f - window), min(len(candidates), f + window + 1)) if shots[g] == shots[f]]
        flags = []
        for ball in options:
            hits = 0
            for g in near:
                spot = _move((ball.x, ball.y), warps[f], warps[g])
                hits += any(np.hypot(*(spot - (b.x, b.y))) <= radius for b in candidates[g])
            flags.append(hits > len(near) / 2)
        out.append(flags)
    return out


def ball_path(
    candidates: Sequence[Sequence[Ball]],
    warps: Sequence[np.ndarray],
    shots: Sequence[int],
    max_gap: int,
    max_step: float,
    min_score: float,
    still: Sequence[Sequence[bool]] | None = None,
    still_weight: float = 1.0,
) -> list[Ball | None]:
    """Pick at most one ball per frame, then fill short gaps.

    Candidates join a path when the ball could have covered the distance: `max_step` pixels per
    frame once camera movement is removed. Dynamic programming finds the set of paths with the
    highest total confidence, where every path costs `min_score` to start. A lone false detection
    therefore loses to a long consistent path, even when it is more confident in one frame.
    Candidates marked `still` count for less, so a moving ball wins over a spare one.
    """
    score: dict[tuple[int, int], float] = {}
    link: dict[tuple[int, int], tuple[int, int] | None] = {}
    joined: dict[tuple[int, int], bool] = {}
    best_end: tuple[int, int] | None = None  # best path set ending before this frame
    for f, options in enumerate(candidates):
        for i, ball in enumerate(options):
            worth = ball.conf * (still_weight if still and still[f][i] else 1.0)
            before = score[best_end] if best_end else 0.0
            top, source, same_path = before - min_score, best_end, False
            for g in range(max(0, f - max_gap), f):
                if shots[g] != shots[f]:
                    continue
                for j, previous in enumerate(candidates[g]):
                    if score[g, j] <= top:
                        continue
                    distance = np.hypot(*(_move((previous.x, previous.y), warps[g], warps[f]) - (ball.x, ball.y)))
                    if distance <= max_step * (f - g):
                        top, source, same_path = score[g, j], (g, j), True
            score[f, i], link[f, i], joined[f, i] = top + worth, source, same_path
        for i in range(len(options)):
            if score[f, i] > (score[best_end] if best_end else 0.0):
                best_end = (f, i)

    path: list[Ball | None] = [None] * len(candidates)
    node = best_end
    while node is not None:
        f, i = node
        ball = path[f] = candidates[f][i]
        node = link[f, i]
        if node is not None and joined[f, i]:
            g, j = node
            start, conf = candidates[g][j], min(ball.conf, candidates[g][j].conf)
            for k in range(g + 1, f):
                # Interpolate on the pitch, not on the screen, so a pan does not bend the path.
                t = (k - g) / (f - g)
                a, b = _move((start.x, start.y), warps[g], warps[k]), _move((ball.x, ball.y), warps[f], warps[k])
                x, y = a + (b - a) * t
                path[k] = Ball(float(x), float(y), conf, estimated=True)
    return path


def pitch_outline(frame: np.ndarray, width: int = 480) -> np.ndarray | None:
    """Rough outline of the grass, as a convex polygon in pixels."""
    scale = width / frame.shape[1]
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    grass = cv2.inRange(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), (30, 40, 40), (90, 255, 255))
    grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    shapes, _ = cv2.findContours(grass, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # White lines can cut the grass into pieces, so keep every large one, not only the largest.
    large = [s for s in shapes if cv2.contourArea(s) > 0.02 * grass.size]
    if sum(map(cv2.contourArea, large)) < 0.1 * grass.size:
        return None
    return (cv2.convexHull(np.concatenate(large)) / scale).astype(np.float32)


def near_pitch(outline: np.ndarray | None, x: float, y: float, margin: float) -> bool:
    """True inside the outline or within `margin` pixels of it. Without an outline, nothing is rejected."""
    return outline is None or cv2.pointPolygonTest(outline, (float(x), float(y)), True) >= -margin


def colour_signature(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    return cv2.normalize(cv2.calcHist([hsv], [0, 1], None, [30, 16], [0, 180, 0, 256]), None)


def is_cut(before: np.ndarray, after: np.ndarray, similarity: float) -> bool:
    return cv2.compareHist(before, after, cv2.HISTCMP_CORREL) < similarity


def near_touchline(frame: np.ndarray, width: int = 960) -> tuple[float, float] | None:
    """The solid white line closest to the camera, as (slope, intercept) in pixels, if one is visible.

    It must be long, fairly level and in the lower part of the picture, on a side-on view.
    Dashed lines, such as the technical area, are rejected.
    """
    scale = width / frame.shape[1]
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height = small.shape[0]
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # Thin things brighter than their surroundings.
    lines = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    lines = cv2.threshold(lines, 25, 255, cv2.THRESH_BINARY)[1]
    lines[: height // 2] = 0
    lines[-height // 40 :] = 0  # the picture edge itself looks like a line
    found = cv2.HoughLinesP(lines, 1, np.pi / 360, 120, minLineLength=width // 4, maxLineGap=12)
    if found is None:
        return None
    thick, best = cv2.dilate(lines, np.ones((5, 1), np.uint8)), None
    for x1, y1, x2, y2 in found.reshape(-1, 4).tolist():
        if x1 == x2 or abs(slope := (y2 - y1) / (x2 - x1)) > 0.25:
            continue
        start = y1 - slope * x1
        xs = np.arange(width)
        ys = np.round(start + slope * xs).astype(int)
        inside = (ys >= height // 2) & (ys < height)
        if inside.sum() < width // 2 or (thick[ys[inside], xs[inside]] > 0).mean() < 0.6:
            continue
        middle = start + slope * width / 2
        if best is None or middle > best[0]:
            best = (middle, slope, start / scale)
    return best and (best[1], best[2])
