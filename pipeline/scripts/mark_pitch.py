"""Click a few known points of the pitch on one frame of a clip, so map_pitch.py knows where the camera looks.

Left click places the point named at the top. Keys: n or space skips it, b goes back a point,
x removes it, Enter saves, Esc leaves without saving.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pitchlens.pitch import LANDMARKS, LENGTH, WIDTH, Lens, find_bend, from_marks, line_image, pitch_lines, refine, to_pixels
from pitchlens.tracks import pitch_outline

TOP = 312  # height of the strip above the picture
SMALL = 4  # pixels per metre in the little pitch that shows which point is asked for
NOW, DONE, MODEL = (0, 230, 255), (60, 200, 60), (40, 40, 230)  # BGR


class Marker:
    def __init__(self, frame: np.ndarray, marks: dict | None = None):
        self.frame, self.marks = frame, dict(marks or {})
        self.names, self.at, self.mouse = list(LANDMARKS), 0, (0, 0)

    @property
    def name(self) -> str:
        return self.names[self.at]

    def move(self, by: int) -> None:
        self.at = (self.at + by) % len(self.names)

    def on_mouse(self, event: int, x: int, y: int, *_) -> None:
        y -= TOP
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and y >= 0:
            self.marks[self.name] = (float(x), float(y))
            self.move(1)

    def drop(self) -> None:
        self.marks.pop(self.name, None)

    def view(self) -> np.ndarray:
        image, (height, width) = self.frame.copy(), self.frame.shape[:2]
        try:
            h, lens = from_marks(self.marks), Lens(width, height)
        except ValueError:
            h = None
        for line in pitch_lines() if h is not None else []:
            dots = to_pixels(h, lens, np.concatenate([np.linspace(a, b, 30) for a, b in zip(line[:-1], line[1:])]))
            for a, b in zip(dots[:-1], dots[1:]):
                if np.isfinite([a, b]).all():
                    cv2.line(image, tuple(map(int, a)), tuple(map(int, b)), MODEL, 1, cv2.LINE_AA)
        for x, y in self.marks.values():
            cv2.drawMarker(image, (int(x), int(y)), DONE, cv2.MARKER_CROSS, 18, 2)

        little = np.full((int(WIDTH * SMALL) + 40, int(LENGTH * SMALL) + 40, 3), (50, 80, 40), np.uint8)
        for line in pitch_lines():
            cv2.polylines(little, [(line * SMALL + 20).astype(int)], False, (220, 220, 220), 1, cv2.LINE_AA)
        for name in self.marks:
            cv2.circle(little, tuple((np.array(LANDMARKS[name]) * SMALL + 20).astype(int)), 5, DONE, -1, cv2.LINE_AA)
        cv2.circle(little, tuple((np.array(LANDMARKS[self.name]) * SMALL + 20).astype(int)), 8, NOW, 3, cv2.LINE_AA)
        # Help goes above the picture, never on it, because any part may hold a point to click.
        strip = np.full((TOP, width, 3), 30, np.uint8)
        strip[: little.shape[0], : little.shape[1]] = little

        # Magnified surroundings of the mouse, to click on the exact pixel.
        padded = cv2.copyMakeBorder(self.frame, 30, 30, 30, 30, cv2.BORDER_CONSTANT)
        x, y = np.clip(self.mouse[0], 0, width - 1), np.clip(self.mouse[1], 0, height - 1)
        zoom = cv2.resize(padded[y : y + 61, x : x + 61], (305, 305), interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(zoom, (152, 152), NOW, cv2.MARKER_CROSS, 40, 1)
        strip[: zoom.shape[0], width - zoom.shape[1] :] = zoom

        text = f"Click: {self.name}   ({len(self.marks)} marked, 4 needed, 8 or more is better)"
        help_ = "click = place   n = skip   b = back   x = remove   Enter = save   Esc = quit"
        for i, words in enumerate((text, help_)):
            spot = (little.shape[1] + 20, 40 + 36 * i)
            cv2.putText(strip, words, spot, cv2.FONT_HERSHEY_SIMPLEX, 0.8, NOW if i == 0 else (255, 255, 255), 2, cv2.LINE_AA)
        return np.vstack([strip, image])


def check(frame: np.ndarray, marks: dict) -> float:
    """Share of the painted lines in view that the pitch model lands on, after correction."""
    lines = line_image(frame, [], pitch_outline(frame))
    bend = find_bend([(from_marks(marks), lines)])
    lens = Lens(frame.shape[1], frame.shape[0], bend)
    straight = dict(zip(marks, lens.straighten(list(marks.values()))))
    return refine(from_marks(straight), lines, lens, (14, 10, 6, 6), 0.0).support


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--seconds", type=float, default=0.0, help="which moment to mark; choose one with many lines in view")
    parser.add_argument("--marks", type=Path, default=Path("configs/pitch"), help="folder for the marked points")
    args = parser.parse_args()

    video = cv2.VideoCapture(str(args.clip))
    number = round(args.seconds * (video.get(cv2.CAP_PROP_FPS) or 25.0))
    # Read up to the frame instead of jumping, which can land on a neighbour in some files.
    for _ in range(number + 1):
        ok, frame = video.read()
        if not ok:
            raise SystemExit(f"could not read frame {number} of {args.clip}")

    out = args.marks / f"{args.clip.stem}.json"
    saved = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"clip": args.clip.name, "frames": {}}
    marker, window = Marker(frame, saved["frames"].get(str(number))), "Mark the pitch"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, 1440, round(1440 * (frame.shape[0] + TOP) / frame.shape[1]))
    cv2.setMouseCallback(window, marker.on_mouse)
    while True:
        cv2.imshow(window, marker.view())
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            raise SystemExit("left without saving")
        if key in (ord("n"), ord(" ")):
            marker.move(1)
        elif key == ord("b"):
            marker.move(-1)
        elif key == ord("x"):
            marker.drop()
        elif key == 13:
            try:
                support = check(frame, marker.marks)
                break
            except ValueError as problem:
                print(problem)
    cv2.destroyAllWindows()

    saved["frames"][str(number)] = {n: [round(v, 1) for v in p] for n, p in marker.marks.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    print(f"saved {len(marker.marks)} points for frame {number} to {out}")
    print(f"the pitch model lands on {support:.0%} of the lines in view" + ("" if support > 0.7 else ". Check the points: this is low"))


if __name__ == "__main__":
    main()
