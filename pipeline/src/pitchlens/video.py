"""Read and write videos."""
from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

VIDEO_TYPES = {".mp4", ".mkv", ".mov", ".avi", ".webm"}


def frames_of(clip: Path, limit: int | None = None):
    video = cv2.VideoCapture(str(clip))
    n = 0
    while limit is None or n < limit:
        ok, frame = video.read()
        if not ok:
            break
        yield frame
        n += 1
    video.release()


def save_video(out: Path, frames: Iterable[np.ndarray], fps: float) -> None:
    raw, writer = out.with_suffix(".raw.mp4"), None
    for frame in frames:
        if writer is None:
            writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
        writer.write(frame)
    if writer is None:
        raise ValueError(f"no frames to write to {out}")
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
