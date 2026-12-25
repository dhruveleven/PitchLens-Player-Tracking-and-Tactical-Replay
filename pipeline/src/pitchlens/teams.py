"""Split tracked players into two teams by shirt colour."""
from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import cv2
import numpy as np

Box = Sequence[float]  # x1, y1, x2, y2


def to_lab(pixels: np.ndarray) -> np.ndarray:
    """BGR pixels to CIELAB, where distance roughly follows how different two colours look."""
    return cv2.cvtColor(pixels.reshape(1, -1, 3).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[0]


def to_bgr(lab: Sequence[float]) -> tuple[int, int, int]:
    pixel = cv2.cvtColor(np.array(lab, np.float32).reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0]
    return tuple(int(v) for v in np.clip(np.round(pixel * 255), 0, 255))


def is_clear(box: Box, others: Sequence[Box]) -> bool:
    """True when no other person's box covers part of this one's."""
    return not any(
        min(box[2], o[2]) > max(box[0], o[0]) and min(box[3], o[3]) > max(box[1], o[1]) for o in others
    )


def shirt_colour(frame: np.ndarray, box: Box, contrast: float = 15.0) -> np.ndarray | None:
    """Mean CIELAB colour of the shirt, or None when the person is too small or cut off.

    KMeans splits the torso into two colours. The one furthest from the grass beside the player is
    shirt. The other is kept too when it is clearly not grass, as on striped shirts.
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w < 8 or h < 24 or x1 < 1 or y1 < 1 or x2 > width - 1 or y2 > height - 1:
        return None
    torso = frame[int(y1 + 0.18 * h) : int(y1 + 0.48 * h), int(x1 + 0.2 * w) : int(x2 - 0.2 * w)]
    strips = [frame[int(y1) : int(y2), max(0, int(x1 - 0.4 * w)) : int(x1)],
              frame[int(y1) : int(y2), int(x2) : int(x2 + 0.4 * w)]]
    around = np.concatenate([s.reshape(-1, 3) for s in strips])
    if torso.size < 3 * 12 or len(around) == 0:
        return None
    grass = np.median(to_lab(around), axis=0)
    pixels = to_lab(torso)
    cv2.setRNGSeed(0)
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centres = cv2.kmeans(pixels, 2, None, stop, 3, cv2.KMEANS_PP_CENTERS)
    away = np.linalg.norm(centres - grass, axis=1)
    shirt = [i for i in range(2) if i == away.argmax() or away[i] > contrast]
    return pixels[np.isin(labels.ravel(), shirt)].mean(axis=0)


def split_teams(
    colours: dict[int, np.ndarray], weights: dict[int, float], max_distance: float
) -> tuple[dict[int, int | None], np.ndarray | None]:
    """KMeans with two teams. Returns each track's team (0, 1 or None) and the two team colours.

    Plain KMeans would let one goalkeeper in orange claim a whole team. So the starting colours are
    the pair of players that explains the most people, and anyone further than `max_distance` from
    both teams is left out. Team 0 is the darker shirt.
    """
    ids = list(colours)
    if len(ids) < 2:
        return dict.fromkeys(ids), None
    points = np.stack([colours[i] for i in ids]).astype(float)
    weight = np.array([weights[i] for i in ids], float)
    apart = np.minimum(np.linalg.norm(points[:, None] - points[None], axis=2), max_distance)
    start = min(combinations(range(len(ids)), 2), key=lambda p: (np.minimum(apart[p[0]], apart[p[1]]) * weight).sum())
    centres = points[list(start)]
    for _ in range(20):
        distance = np.linalg.norm(points[:, None] - centres[None], axis=2)
        team, member = distance.argmin(axis=1), distance.min(axis=1) <= max_distance
        updated = np.stack([
            np.average(points[m], axis=0, weights=weight[m]) if (m := (team == t) & member).any() else centres[t]
            for t in (0, 1)
        ])
        if np.allclose(updated, centres):
            break
        centres = updated
    if centres[0][0] > centres[1][0]:
        centres, team = centres[::-1], 1 - team
    return {i: int(t) if m else None for i, t, m in zip(ids, team, member)}, centres
