"""Run the detectors on a clip, or every clip in a folder, and save annotated videos."""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from pitchlens.config import load_config

VIDEO_TYPES = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
# BGR
COLOURS = {
    "player": (255, 160, 40),
    "goalkeeper": (60, 200, 60),
    "referee": (40, 40, 230),
    "person": (255, 160, 40),
    "ball": (0, 230, 255),
    "sports ball": (0, 230, 255),
}


def draw(frame: np.ndarray, box: np.ndarray, name: str, conf: float) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    colour = COLOURS[name]
    if "ball" in name:
        cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), max(x2 - x1, 12), colour, 2)
    else:
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
    cv2.putText(frame, f"{name} {conf:.2f}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1, cv2.LINE_AA)


def annotate(clip: Path, out: Path, players: YOLO, ball: YOLO | None, args: argparse.Namespace, imgsz: int) -> None:
    video = cv2.VideoCapture(str(clip))
    fps = video.get(cv2.CAP_PROP_FPS) or 25.0
    size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    video.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    limit = int(args.seconds * fps) if args.seconds else None
    ids = [i for i, n in players.names.items() if n in COLOURS]

    raw = out.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    frames = people = ball_frames = 0
    while limit is None or frames < limit:
        ok, frame = video.read()
        if not ok:
            break
        found = []
        boxes = players.predict(frame, imgsz=imgsz, conf=args.conf, classes=ids, agnostic_nms=True, verbose=False)[0].boxes
        for xyxy, conf, cls in zip(boxes.xyxy.cpu().numpy(), boxes.conf.tolist(), boxes.cls.tolist()):
            found.append((xyxy, players.names[int(cls)], conf))
        balls = [f for f in found if "ball" in f[1]]
        found = [f for f in found if "ball" not in f[1]]
        if ball is not None:
            boxes = ball.predict(frame, imgsz=imgsz, conf=args.ball_conf, verbose=False)[0].boxes
            balls = [(b, "ball", c) for b, c in zip(boxes.xyxy.cpu().numpy(), boxes.conf.tolist())]
        # There is one match ball, so keep only the most confident candidate.
        balls = sorted(balls, key=lambda b: -b[2])[:1]
        for box, name, conf in found + balls:
            draw(frame, box, name, conf)
        writer.write(frame)
        frames += 1
        people += len(found)
        ball_frames += bool(balls)
    video.release()
    writer.release()
    if frames == 0:
        raw.unlink(missing_ok=True)
        print(f"{clip.name}: could not read any frames")
        return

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
    print(
        f"{clip.name}: {frames} frames, {people / frames:.1f} people per frame, "
        f"ball found in {ball_frames / frames:.0%} of frames -> {out}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default="clips", help="a video, or a folder of videos")
    parser.add_argument("--config", default="configs/detector.yaml")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--pretrained", action="store_true", help="use the untrained baseline instead")
    which.add_argument("--v2", action="store_true", help="use the models trained with SoccerNet added")
    which.add_argument("--mix", action="store_true", help="first players model with the v2 ball model")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--ball-conf", type=float, default=0.2)
    parser.add_argument("--start", type=float, default=0.0, help="seconds into the clip")
    parser.add_argument("--seconds", type=float, help="stop after this many seconds")
    args = parser.parse_args()
    cfg = load_config(args.config)

    source = Path(args.source)
    clips = [source] if source.is_file() else sorted(p for p in source.glob("*") if p.suffix.lower() in VIDEO_TYPES)
    if not clips:
        raise SystemExit(f"no videos found in {source.resolve()}")

    train_dir = cfg["runs_dir"] / "train"
    if args.pretrained:
        players, ball, tag = YOLO(cfg["data_dir"] / "weights" / cfg["train"]["base_weights"]), None, "pretrained"
    else:
        suffix = "_v2" if args.v2 else ""
        weights = train_dir / f"players{suffix}" / "weights" / "best.pt"
        if not weights.exists():
            raise SystemExit(f"no trained weights at {weights}. Train first, or pass --pretrained.")
        ball_weights = train_dir / ("ball_v2" if args.mix else f"ball{suffix}") / "weights" / "best.pt"
        if args.mix and not ball_weights.exists():
            raise SystemExit(f"no trained weights at {ball_weights}. --mix needs the v2 ball model.")
        players, tag = YOLO(weights), "trained_mix" if args.mix else f"trained{suffix}"
        ball = YOLO(ball_weights) if ball_weights.exists() else None
        if ball is None:
            print("no ball model yet, using the players model for the ball")

    out_dir = cfg["runs_dir"] / "predict"
    out_dir.mkdir(parents=True, exist_ok=True)
    for clip in clips:
        annotate(clip, out_dir / f"{clip.stem}_{tag}.mp4", players, ball, args, cfg["train"]["imgsz"])


if __name__ == "__main__":
    main()
