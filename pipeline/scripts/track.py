"""Track people and the ball through a clip, or every clip in a folder. Saves a video and a JSON file each."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.trackers import BOTSORT
from ultralytics.utils import IterableSimpleNamespace

from pitchlens.config import load_config
from pitchlens.teams import is_clear, shirt_colour, split_teams, to_bgr
from pitchlens.tracks import (
    Ball, Person, ball_path, beyond, colour_signature, cumulative_warps, is_cut, near_pitch, near_touchline,
    pitch_outline, resting, settle_people,
)

VIDEO_TYPES = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
# BGR
COLOURS = {"player": (255, 160, 40), "goalkeeper": (60, 200, 60), "referee": (40, 40, 230)}
BALL, ESTIMATED = (0, 230, 255), (255, 255, 255)
NO_TEAM = (200, 60, 200)


class CameraTracker(BOTSORT):
    """BoT-SORT that also keeps the camera movement it measured for the current frame."""

    def __init__(self, args):
        super().__init__(args)
        self.step = np.eye(2, 3)
        measure = self.gmc.apply

        def apply(*a, **k):
            self.step = measure(*a, **k)
            return self.step

        self.gmc.apply = apply


def frames_of(clip: Path, limit: int | None):
    video = cv2.VideoCapture(str(clip))
    n = 0
    while limit is None or n < limit:
        ok, frame = video.read()
        if not ok:
            break
        yield frame
        n += 1
    video.release()


def observe(clip: Path, limit: int | None, players: YOLO, ball: YOLO, imgsz: int, cfg: dict) -> dict:
    """First pass: detect, link people into tracks, and collect every possible ball."""
    tracker = CameraTracker(IterableSimpleNamespace(**cfg["tracker"]))
    roles = [i for i, n in players.names.items() if n in COLOURS]
    seen = defaultdict(list)
    signature, shot, id_offset, top_id = None, 0, 0, 0
    for frame in frames_of(clip, limit):
        now = colour_signature(frame)
        if signature is not None and is_cut(signature, now, cfg["cut_similarity"]):
            # Positions mean nothing across a cut, so start again and never reuse an ID.
            tracker.reset()
            shot, id_offset = shot + 1, top_id
        signature = now

        found = players.predict(
            frame, imgsz=imgsz, conf=cfg["tracker"]["track_low_thresh"], classes=roles, agnostic_nms=True, verbose=False
        )[0].boxes.cpu().numpy()
        tracker.step = np.eye(2, 3)
        people = []
        for x1, y1, x2, y2, track, conf, cls, _ in tracker.update(found, frame):
            top_id = max(top_id, int(track) + id_offset)
            box = (float(x1), float(y1), float(x2), float(y2))
            people.append(Person(int(track) + id_offset, players.names[int(cls)], float(conf), box))

        outline, line, margin = pitch_outline(frame), near_touchline(frame), 0.01 * frame.shape[1]
        found = ball.predict(frame, imgsz=imgsz, conf=cfg["ball"]["min_conf"], verbose=False)[0].boxes.cpu().numpy()
        balls = [Ball(float(b[0]), float(b[1]), float(c)) for b, c in zip(found.xywh, found.conf)]

        def off_pitch(x: float, y: float) -> bool:
            return beyond(line, x, y, margin) or not near_pitch(outline, x, y, margin)

        kept = [b for b in balls if not off_pitch(b.x, b.y)]

        if len(seen["people"]) % cfg["teams"]["every"] == 0:
            for p in people:
                if is_clear(p.box, [o.box for o in people if o is not p]):
                    if (colour := shirt_colour(frame, p.box)) is not None:
                        seen["shirts"].append((p.track, colour))
        seen["people"].append(people)
        seen["balls"].append(kept)
        seen["off_pitch"].append(len(balls) - len(kept))
        seen["steps"].append(tracker.step)
        seen["shots"].append(shot)
        seen["feet_off_pitch"].append([off_pitch((p.box[0] + p.box[2]) / 2, p.box[3]) for p in people])
    return seen


def clean(seen: dict, cfg: dict, fps: float, width: int) -> tuple[list[list[Person]], list[Ball | None]]:
    """Second pass, over the whole clip at once: settle roles and choose the ball's path."""
    people = settle_people(seen["people"], round(cfg["min_track_seconds"] * fps), seen["feet_off_pitch"])
    warps = cumulative_warps(seen["steps"])
    still = resting(seen["balls"], warps, seen["shots"], window=round(fps), radius=0.005 * width)
    balls = ball_path(
        seen["balls"], warps, seen["shots"],
        max_gap=round(cfg["ball"]["max_gap_seconds"] * fps),
        max_step=cfg["ball"]["max_speed"] * width / fps,
        min_score=cfg["ball"]["min_path_score"],
        still=still,
        still_weight=cfg["ball"]["still_weight"],
    )
    return people, balls


def add_teams(people: list[list[Person]], shirts: list, cfg: dict) -> tuple[list[list[Person]], np.ndarray | None]:
    """Give each player track one team, from its typical shirt colour over the whole clip."""
    players = {p.track for ps in people for p in ps if p.role == "player"}
    samples = defaultdict(list)
    for track, colour in shirts:
        if track in players:
            samples[track].append(colour)
    typical = {t: np.median(c, axis=0) for t, c in samples.items()}
    team, colours = split_teams(typical, {t: len(c) for t, c in samples.items()}, cfg["max_distance"])
    return [[replace(p, team=team.get(p.track)) for p in ps] for ps in people], colours


def draw(frame: np.ndarray, people: list[Person], ball: Ball | None, teams: list) -> None:
    for p in people:
        x1, y1, x2, y2 = (int(v) for v in p.box)
        centre, width = (x1 + x2) // 2, max(x2 - x1, 12)
        colour = teams[p.team] if p.team is not None else NO_TEAM if p.role == "player" else COLOURS[p.role]
        text = (0, 0, 0) if np.dot(colour, (0.114, 0.587, 0.299)) > 140 else (255, 255, 255)
        for ring, thickness in (((255, 255, 255), 4), (colour, 2)):  # a white edge keeps dark kits visible on grass
            cv2.ellipse(frame, (centre, y2), (width, int(width * 0.35)), 0, -45, 235, ring, thickness, cv2.LINE_AA)
        label = f"{p.track}" if p.role == "player" else f"{p.track} {p.role}"
        if p.role == "player":
            label += " ?" if p.team is None else " AB"[p.team + 1]
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        left = centre - w // 2
        cv2.rectangle(frame, (left - 3, y1 - h - 10), (left + w + 3, y1 - 3), colour, -1)
        cv2.putText(frame, label, (left, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text, 1, cv2.LINE_AA)
    if ball:
        cv2.circle(frame, (int(ball.x), int(ball.y)), 14, ESTIMATED if ball.estimated else BALL, 2, cv2.LINE_AA)


def write_video(clip: Path, out: Path, fps: float, people: list, balls: list, teams: list) -> None:
    raw, writer = out.with_suffix(".raw.mp4"), None
    for frame, p, b in zip(frames_of(clip, len(people)), people, balls):
        if writer is None:
            writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
        draw(frame, p, b, teams)
        writer.write(frame)
    writer.release()
    # OpenCV's codec does not play in browsers or VS Code, so convert when possible.
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(out)],
            check=True,
        )
        raw.unlink()
    else:
        raw.replace(out)


def track(clip: Path, out_dir: Path, players: YOLO, ball: YOLO, imgsz: int, cfg: dict, seconds: float | None) -> None:
    video = cv2.VideoCapture(str(clip))
    fps, width = video.get(cv2.CAP_PROP_FPS) or 25.0, int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video.release()
    seen = observe(clip, int(seconds * fps) if seconds else None, players, ball, imgsz, cfg)
    if not seen["people"]:
        print(f"{clip.name}: could not read any frames")
        return

    people, balls = clean(seen, cfg, fps, width)
    people, lab = add_teams(people, seen["shirts"], cfg["teams"])
    teams = [to_bgr(c) for c in lab] if lab is not None else []
    write_video(clip, out_dir / f"{clip.stem}.mp4", fps, people, balls, teams)
    data = {
        "clip": clip.name, "fps": fps, "width": width, "height": height,
        "teams": [{"name": n, "shirt": "#%02x%02x%02x" % c[::-1]} for n, c in zip("AB", teams)],
        "frames": [
            {
                "shot": shot,
                "camera_step": np.round(step, 5).tolist(),
                "people": [{"id": p.track, "role": p.role, "team": None if p.team is None else "AB"[p.team],
                            "conf": round(p.conf, 3), "box": [round(v, 1) for v in p.box]} for p in ps],
                "ball": b and {"x": round(b.x, 1), "y": round(b.y, 1), "conf": round(b.conf, 3),
                               "estimated": b.estimated},
            }
            for shot, step, ps, b in zip(seen["shots"], seen["steps"], people, balls)
        ],
    }
    (out_dir / f"{clip.stem}.json").write_text(json.dumps(data), encoding="utf-8")

    n = len(people)
    final = {p.track: p.role for ps in people for p in ps}
    team = {p.track: p.team for ps in people for p in ps if p.role == "player"}
    relabelled = sum(p.role != final[p.track] for ps in seen["people"] for p in ps if p.track in final)
    found, filled = sum(b is not None and not b.estimated for b in balls), sum(b is not None and b.estimated for b in balls)
    print(
        f"{clip.name}: {n} frames, {seen['shots'][-1] + 1} shot(s), {sum(map(len, people)) / n:.1f} people per frame\n"
        f"  {len(final)} IDs {dict(Counter(final.values()))}, {relabelled} role labels corrected\n"
        f"  teams {dict(Counter({0: 'A', 1: 'B', None: 'unknown'}[t] for t in team.values()))}\n"
        f"  ball detected in {found / n:.0%} of frames and filled in {filled / n:.0%}, "
        f"{sum(seen['off_pitch'])} detections off the pitch ignored\n"
        f"  -> {out_dir / clip.stem}.mp4 and .json",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default="clips", help="a video, or a folder of videos")
    parser.add_argument("--config", default="configs/detector.yaml")
    parser.add_argument("--seconds", type=float, help="stop after this many seconds")
    parser.add_argument("--out", type=Path, help="output folder, defaults to runs/track")
    args = parser.parse_args()
    cfg = load_config(args.config)

    source = Path(args.source)
    clips = [source] if source.is_file() else sorted(p for p in source.glob("*") if p.suffix.lower() in VIDEO_TYPES)
    if not clips:
        raise SystemExit(f"no videos found in {source.resolve()}")
    weights = [cfg["runs_dir"] / "train" / name / "weights" / "best.pt" for name in ("players", "ball")]
    if missing := [w for w in weights if not w.exists()]:
        raise SystemExit(f"no trained weights at {missing[0]}. Train first.")

    out_dir = args.out or cfg["runs_dir"] / "track"
    out_dir.mkdir(parents=True, exist_ok=True)
    players, ball = (YOLO(w) for w in weights)
    for clip in clips:
        track(clip, out_dir, players, ball, cfg["train"]["imgsz"], cfg["tracking"], args.seconds)


if __name__ == "__main__":
    main()
