"""Combine the German frames with the SoccerNet frames into `players_v2` and `ball_v2`.

Train and val mix both sources. Test is SoccerNet only, because the German test
split stays where it is and is scored separately.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml

from pitchlens.config import load_config
from pitchlens.soccernet import yolo_label
from pitchlens.splits import SPLITS, clips_in_two_splits


def prepare(name: str, cfg: dict) -> None:
    names, processed = cfg["datasets"][name]["names"], cfg["data_dir"] / "processed"
    german, raw, out = processed / name, cfg["data_dir"] / "raw" / "soccernet", processed / f"{name}_v2"
    label_files = sorted(raw.glob("*/labels.json"))
    if not label_files:
        raise SystemExit(f"no SoccerNet frames in {raw}. Run get_soccernet.py first.")
    if not german.exists():
        raise SystemExit(f"{german} is missing. Run prepare_data.py first.")
    if out.exists():
        shutil.rmtree(out)

    files: dict[str, list[str]] = {s: [] for s in SPLITS}
    games: dict[str, set[str]] = {s: set() for s in SPLITS}
    objects: dict[str, Counter[int]] = {s: Counter() for s in SPLITS}
    empty: Counter[str] = Counter()
    for split in SPLITS:
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)

    def add(split: str, image: Path, stem: str, label: str) -> None:
        shutil.copy2(image, out / split / "images" / f"{stem}{image.suffix}")
        (out / split / "labels" / f"{stem}.txt").write_text(label, encoding="utf-8")
        files[split].append(f"{stem}{image.suffix}")
        objects[split].update(int(row.split()[0]) for row in label.splitlines() if row.strip())
        empty[split] += not label.strip()

    for split in ("train", "val"):
        for image in sorted((german / split / "images").glob("*.jpg")):
            add(split, image, image.stem, (german / split / "labels" / f"{image.stem}.txt").read_text())
    german_counts = {s: len(files[s]) for s in SPLITS}
    for path in label_files:
        clip = json.loads(path.read_text(encoding="utf-8"))
        games[clip["split"]].add(clip["game"])
        for frame, boxes in clip["frames"].items():
            stem = f"{clip['clip'].lower()}_{Path(frame).stem}"
            add(clip["split"], path.parent / frame, stem, yolo_label(boxes, names))

    if leaked := clips_in_two_splits(files):
        raise SystemExit(f"clips in two splits: {sorted(leaked)}")
    if shared := (games["train"] & games["val"]) | (games["train"] & games["test"]) | (games["val"] & games["test"]):
        raise SystemExit(f"matches in two splits: {sorted(shared)}")
    data = {"path": out.as_posix(), **{s: f"{s}/images" for s in SPLITS}, "names": dict(enumerate(names))}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    print(f"\n{out.name}")
    for split in SPLITS:
        per_class = ", ".join(f"{n} {objects[split][i]}" for i, n in enumerate(names))
        print(f"  {split:5} {len(files[split]):4} images ({german_counts[split]} German), "
              f"SoccerNet games {sorted(games[split])}, {empty[split]} without labels | {per_class}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/detector.yaml")
    cfg = load_config(parser.parse_args().config)
    for name in cfg["datasets"]:
        prepare(name, cfg)


if __name__ == "__main__":
    main()
