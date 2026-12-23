"""Rebuild the datasets with leak-free splits, in the layout Ultralytics expects."""
from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

import yaml

from pitchlens.config import load_config
from pitchlens.splits import SPLITS, assign_split, clip_id, clips_in_two_splits, frame_key


def check_labels(path: Path, n_classes: int) -> Counter[int]:
    """Count objects per class and fail loudly on a malformed label."""
    counts: Counter[int] = Counter()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        cls, *box = line.split()
        values = [float(v) for v in box]
        if len(values) != 4 or not all(0 <= v <= 1 for v in values) or not 0 <= int(cls) < n_classes:
            raise ValueError(f"bad label in {path}: {line}")
        counts[int(cls)] += 1
    return counts


def prepare(name: str, cfg: dict) -> None:
    names = cfg["datasets"][name]["names"]
    raw, out = cfg["data_dir"] / "raw" / name, cfg["data_dir"] / "processed" / name
    images = sorted(raw.rglob("*.jpg"))
    if not images:
        raise SystemExit(f"no images in {raw}. Run get_data.py first.")
    if out.exists():
        shutil.rmtree(out)

    files: dict[str, list[str]] = {s: [] for s in SPLITS}
    objects: dict[str, Counter[int]] = {s: Counter() for s in SPLITS}
    empty: Counter[str] = Counter()
    seen: set[str] = set()
    for split in SPLITS:
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)
    for image in images:
        if frame_key(image.name) in seen:
            continue
        seen.add(frame_key(image.name))
        split = assign_split(clip_id(image.name), cfg["splits"])
        label = image.parent.parent / "labels" / f"{image.stem}.txt"
        counts = check_labels(label, len(names))
        shutil.copy2(image, out / split / "images")
        shutil.copy2(label, out / split / "labels")
        files[split].append(image.name)
        objects[split] += counts
        empty[split] += not counts

    if leaked := clips_in_two_splits(files):
        raise SystemExit(f"clips in two splits: {sorted(leaked)}")
    data = {"path": out.as_posix(), **{s: f"{s}/images" for s in SPLITS}, "names": dict(enumerate(names))}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    print(f"\n{name}: {len(seen)} images, {len(images) - len(seen)} repeats skipped")
    for split in SPLITS:
        clips = len({clip_id(f) for f in files[split]})
        per_class = ", ".join(f"{n} {objects[split][i]}" for i, n in enumerate(names))
        print(f"  {split:5} {len(files[split]):4} images, {clips:2} clips, {empty[split]:3} without labels | {per_class}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/detector.yaml")
    cfg = load_config(parser.parse_args().config)
    for name in cfg["datasets"]:
        prepare(name, cfg)


if __name__ == "__main__":
    main()
