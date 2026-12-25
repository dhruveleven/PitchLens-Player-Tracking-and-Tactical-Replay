"""Turn tracked positions into metres on the pitch. Needs track.py and mark_pitch.py to have run on the clip."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pitchlens.config import load_config
from pitchlens.pitch import (
    LENGTH, WIDTH, Fit, Lens, camera_step, find_bend, follow, from_marks, line_image, pitch_lines, to_metres, to_pixels,
)
from pitchlens.tracks import pitch_outline
from pitchlens.video import frames_of, save_video

# BGR
GRASS, PAINT, BALL, ESTIMATED = (60, 110, 50), (225, 235, 225), (0, 230, 255), (255, 255, 255)
ROLES = {"player": (200, 60, 200), "goalkeeper": (60, 200, 60), "referee": (40, 40, 230)}
SCALE, BORDER = 10, 50  # top-down view: pixels per metre, and pixels around the pitch


def map_frames(clip: Path, tracked: dict, marks: dict[int, dict]) -> tuple[Lens, list[Fit | None]]:
    boxes = [[p["box"] for p in f["people"]] for f in tracked["frames"]]
    steps, packed, before = [], [], None
    for f, frame in enumerate(frames_of(clip, len(boxes))):
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        steps.append(np.eye(3) if before is None else camera_step(before, grey, boxes[f - 1]))
        before = grey
        # Kept compressed: the correction visits frames in both directions.
        packed.append(cv2.imencode(".png", line_image(frame, boxes[f], pitch_outline(frame)))[1])

    def lines_at(f: int) -> np.ndarray:
        return cv2.imdecode(packed[f], cv2.IMREAD_GRAYSCALE)

    marks = {f: m for f, m in marks.items() if f < len(packed)}
    if not marks:
        raise SystemExit("no marked frame lies inside the tracked part of the clip")
    bend = find_bend([(from_marks(m), lines_at(f)) for f, m in marks.items()])
    lens = Lens(tracked["width"], tracked["height"], bend)
    anchors = {f: from_marks(dict(zip(m, lens.straighten(list(m.values()))))) for f, m in marks.items()}
    return lens, follow(anchors, steps, [f["shot"] for f in tracked["frames"]][: len(steps)], lines_at, lens)


def locate(frame: dict, fit: Fit | None, lens: Lens) -> dict:
    """The people and ball of one frame, in metres. A person stands where the bottom of their box is."""
    if fit is None:
        return {"mapped": False, "people": [], "ball": None}
    people = [{k: p[k] for k in ("id", "role", "team")} for p in frame["people"]]
    if people:
        feet = [((p["box"][0] + p["box"][2]) / 2, p["box"][3]) for p in frame["people"]]
        for p, (x, y) in zip(people, to_metres(fit.h, lens, feet)):
            p["x"], p["y"] = round(float(x), 2), round(float(y), 2)
    ball = frame["ball"]
    if ball:
        x, y = to_metres(fit.h, lens, [(ball["x"], ball["y"])])[0]
        ball = {"x": round(float(x), 2), "y": round(float(y), 2), "estimated": ball["estimated"]}
    # A position above the horizon has no place on the ground.
    people = [p for p in people if np.isfinite([p["x"], p["y"]]).all()]
    if ball and not np.isfinite([ball["x"], ball["y"]]).all():
        ball = None
    return {
        "mapped": True, "line_support": round(fit.support, 3),
        "homography": np.round(fit.h / fit.h[2, 2], 8).tolist(), "people": people, "ball": ball,
    }


def draw_lines(image: np.ndarray, place, colour, thickness: int) -> None:
    """Draw the pitch markings. `place` turns metres into pixels."""
    for line in pitch_lines():
        dense = np.concatenate([a + (b - a) * np.linspace(0, 1, 40)[:, None] for a, b in zip(line[:-1], line[1:])])
        dots = place(dense)
        for a, b in zip(dots[:-1], dots[1:]):
            if np.isfinite([a, b]).all():
                cv2.line(image, tuple(map(int, a)), tuple(map(int, b)), colour, thickness, cv2.LINE_AA)


def empty_pitch() -> np.ndarray:
    image = np.full((int(WIDTH * SCALE) + 2 * BORDER, int(LENGTH * SCALE) + 2 * BORDER, 3), GRASS, np.uint8)
    draw_lines(image, lambda p: p * SCALE + BORDER, PAINT, 2)
    return image


def draw_top_down(image: np.ndarray, spot: dict, teams: dict) -> np.ndarray:
    def pixel(p: dict) -> tuple[int, int]:
        return int(np.clip(p["x"], -20, LENGTH + 20) * SCALE) + BORDER, int(np.clip(p["y"], -20, WIDTH + 20) * SCALE) + BORDER

    for p in spot["people"]:
        colour = teams.get(p["team"]) or ROLES[p["role"]]
        cv2.circle(image, pixel(p), 13, colour, -1, cv2.LINE_AA)
        cv2.circle(image, pixel(p), 13, (255, 255, 255), 2, cv2.LINE_AA)
        text = str(p["id"])
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ink = (0, 0, 0) if np.dot(colour, (0.114, 0.587, 0.299)) > 140 else (255, 255, 255)
        x, y = pixel(p)
        cv2.putText(image, text, (x - w // 2, y + h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    if spot["ball"]:
        cv2.circle(image, pixel(spot["ball"]), 7, ESTIMATED if spot["ball"]["estimated"] else BALL, -1, cv2.LINE_AA)
        cv2.circle(image, pixel(spot["ball"]), 7, (0, 0, 0), 1, cv2.LINE_AA)
    if not spot["mapped"]:
        cv2.putText(image, "no pitch position", (BORDER, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, PAINT, 2, cv2.LINE_AA)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--config", default="configs/detector.yaml")
    parser.add_argument("--marks", type=Path, default=Path("configs/pitch"), help="folder with the marked points")
    args = parser.parse_args()
    runs = load_config(args.config)["runs_dir"]

    source, marked = runs / "track" / f"{args.clip.stem}.json", args.marks / f"{args.clip.stem}.json"
    if not source.exists():
        raise SystemExit(f"no tracking at {source}. Run track.py on this clip first.")
    if not marked.exists():
        raise SystemExit(f"no marks at {marked}. Run mark_pitch.py on this clip first.")
    tracked = json.loads(source.read_text(encoding="utf-8"))
    marks = {int(f): m for f, m in json.loads(marked.read_text(encoding="utf-8"))["frames"].items()}

    lens, fits = map_frames(args.clip, tracked, marks)
    spots = [locate(f, fit, lens) for f, fit in zip(tracked["frames"], fits)]
    out = runs / "pitch"
    out.mkdir(parents=True, exist_ok=True)
    data = {
        "clip": tracked["clip"], "fps": tracked["fps"], "pitch": {"length": LENGTH, "width": WIDTH},
        "teams": tracked["teams"], "lens_bend": round(lens.bend, 4), "frames": spots,
    }
    (out / f"{args.clip.stem}.json").write_text(json.dumps(data), encoding="utf-8")

    teams = {t["name"]: tuple(int(t["shirt"][i : i + 2], 16) for i in (5, 3, 1)) for t in tracked["teams"]}
    blank = empty_pitch()

    def top_down():
        for spot in spots:
            yield draw_top_down(blank.copy(), spot, teams)

    def side_by_side():
        width = blank.shape[1]
        for frame, fit, view in zip(frames_of(args.clip, len(fits)), fits, top_down()):
            if fit:
                draw_lines(frame, lambda p: to_pixels(fit.h, lens, p), (40, 40, 230), 1)
            yield np.vstack([cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_AREA), view])

    save_video(out / f"{args.clip.stem}.mp4", side_by_side(), tracked["fps"])
    save_video(out / f"{args.clip.stem}_pitch.mp4", top_down(), tracked["fps"])

    good = [f for f in fits if f]
    print(
        f"{args.clip.name}: {len(good)} of {len(fits)} frames mapped, lens bend {lens.bend:.3f}\n"
        f"  painted line found: {np.median([f.support for f in good]):.0%} of what is in view, "
        f"{min(f.support for f in good):.0%} in the worst frame\n"
        f"  distance from the painted line: {np.median([f.error for f in good]):.2f} px\n"
        f"  -> {out / args.clip.stem}.mp4, _pitch.mp4 and .json"
    )


if __name__ == "__main__":
    main()
