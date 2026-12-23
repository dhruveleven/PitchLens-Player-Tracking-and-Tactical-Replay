"""Fetch sampled SoccerNet frames and their labels. Safe to stop and run again."""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from pitchlens.config import load_config
from pitchlens.remote_zip import RemoteZip
from pitchlens.soccernet import frame_boxes
from pitchlens.splits import assign_split

LABELS = re.compile(r"(SNGS-\d+)/Labels-GameState\.json")
FRAME = re.compile(r"\d+\.jpg")


def save(path: Path, data: bytes) -> None:
    """Write through a temporary name, so an interrupted run never leaves half a file."""
    part = path.with_suffix(path.suffix + ".part")
    part.write_bytes(data)
    part.replace(path)


def fetch_clip(archive: RemoteZip, clip: str, out: Path, sn: dict) -> dict:
    """Save one clip's trimmed labels and return them."""
    path = out / clip / "labels.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["every"] == sn["every"][saved["split"]] and saved["split"] == assign_split(saved["game"], sn["splits"]):
            return saved
    labels = json.loads(archive.read(f"{clip}/Labels-GameState.json"))
    game = str(labels["info"]["game_id"])
    split = assign_split(game, sn["splits"])
    every = sn["every"][split]
    saved = {"clip": clip, "game": game, "split": split, "every": every, "frames": frame_boxes(labels, every)}
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, json.dumps(saved).encode())
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/detector.yaml")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cfg = load_config(args.config)
    sn, out = cfg["soccernet"], cfg["data_dir"] / "raw" / "soccernet"

    with httpx.Client(follow_redirects=True, timeout=60) as client, ThreadPoolExecutor(args.workers) as pool:
        for name in sn["archives"]:
            url = f"https://huggingface.co/datasets/{sn['repo']}/resolve/{sn['revision']}/{name}.zip"
            archive = RemoteZip(url, client)
            clips = sorted(m[1] for f in archive.entries if (m := LABELS.fullmatch(f)))
            print(f"{name}: reading labels of {len(clips)} clips", flush=True)
            saved = list(pool.map(lambda c: fetch_clip(archive, c, out, sn), clips))

            wanted = [(s["clip"], f) for s in saved for f in s["frames"]]
            if bad := [f for _, f in wanted if not FRAME.fullmatch(f)]:
                raise SystemExit(f"unexpected frame names: {bad[:3]}")
            todo = [(c, f) for c, f in wanted if not (out / c / f).exists()]
            print(f"{name}: {len(wanted)} frames, {len(todo)} to download", flush=True)

            def fetch(item: tuple[str, str]) -> None:
                clip, frame = item
                save(out / clip / frame, archive.read(f"{clip}/img1/{frame}"))

            for i, _ in enumerate(pool.map(fetch, todo), 1):
                if i % 200 == 0 or i == len(todo):
                    print(f"{name}: {i}/{len(todo)}", flush=True)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
