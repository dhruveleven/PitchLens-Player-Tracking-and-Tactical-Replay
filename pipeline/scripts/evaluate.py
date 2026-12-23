"""Score the trained models against the pretrained baseline on the held-out clips."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from pitchlens.config import load_config
from pitchlens.detection_metrics import ImageResult, Score, score

# Class names on either side that count as each group.
GROUPS = {
    "people": {"person", "player", "goalkeeper", "referee"},
    "ball": {"sports ball", "ball"},
}


def read_truth(label: Path, ids: set[int], width: int, height: int) -> np.ndarray:
    """YOLO label file to pixel boxes for the given class ids."""
    rows = [list(map(float, r.split())) for r in label.read_text().splitlines() if r.strip()]
    boxes = [
        ((x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height)
        for c, x, y, w, h in rows
        if int(c) in ids
    ]
    return np.array(boxes, dtype=float).reshape(-1, 4)


def class_ids(names: dict[int, str], group: str) -> set[int]:
    return {i for i, n in names.items() if n in GROUPS[group]}


def score_group(
    model: YOLO, split_dir: Path, truth_names: dict[int, str], group: str, imgsz: int, conf: float
) -> Score:
    wanted = class_ids(model.names, group)
    truth = class_ids(truth_names, group)
    results = []
    for path in sorted((split_dir / "images").glob("*.jpg")):
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        # Merging player, goalkeeper and referee needs class-agnostic NMS.
        boxes = model.predict(
            image, imgsz=imgsz, conf=0.001, classes=sorted(wanted), agnostic_nms=True, verbose=False
        )[0].boxes
        results.append(
            ImageResult(
                boxes.xyxy.cpu().numpy(),
                boxes.conf.cpu().numpy(),
                read_truth(split_dir / "labels" / f"{path.stem}.txt", truth, width, height),
            )
        )
    return score(results, conf)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/detector.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--conf", type=float, default=0.25, help="threshold for precision and recall")
    parser.add_argument("--baseline-only", action="store_true", help="skip the trained models")
    parser.add_argument("--v2", action="store_true", help="add the v2 models, and score on SoccerNet as well")
    args = parser.parse_args()
    cfg = load_config(args.config)
    imgsz = cfg["train"]["imgsz"]
    processed = cfg["data_dir"] / "processed"

    def trained(name: str) -> YOLO | None:
        weights = cfg["runs_dir"] / "train" / name / "weights" / "best.pt"
        if args.baseline_only:
            return None
        if not weights.exists():
            print(f"skipping {name}: no weights at {weights}")
            return None
        return YOLO(weights)

    (cfg["data_dir"] / "weights").mkdir(parents=True, exist_ok=True)
    versions = ["", "_v2"] if args.v2 else [""]
    models = {"pretrained": YOLO(cfg["data_dir"] / "weights" / cfg["train"]["base_weights"])}
    models |= {f"{n}{v}": trained(f"{n}{v}") for v in versions for n in ("players", "ball")}
    names = {n: dict(enumerate(d["names"])) for n, d in cfg["datasets"].items()}

    # The v2 test split holds only SoccerNet frames. Its val split mixes both sources.
    sets = [("German", "")]
    if args.v2:
        sets.append(("SoccerNet" if args.split == "test" else "German and SoccerNet", "_v2"))

    lines = [f"# Detector results ({args.split} split)", "",
             f"Precision and recall at confidence {args.conf}, IoU 0.5."]
    for title, data in sets:
        held_out = cfg["splits"][args.split] if not data else cfg["soccernet"]["splits"][args.split]
        lines += [
            "",
            f"## {title}",
            f"Held-out {'SoccerNet games' if data else 'clips'}: {', '.join(held_out)}.",
            "",
            "| Objects | Model | AP50 | Precision | Recall | Labelled objects |",
            "|---|---|---|---|---|---|",
        ]
        for group, dataset in (("people", "players"), ("ball", "ball")):
            for key, model in models.items():
                if model is None or (group == "people" and key.startswith("ball")):
                    continue
                split_dir = processed / f"{dataset}{data}" / args.split
                s = score_group(model, split_dir, names[dataset], group, imgsz, args.conf)
                lines.append(f"| {group} | {key} | {s.ap50:.3f} | {s.precision:.3f} | {s.recall:.3f} | {s.n_true} |")

        for key in (f"players{v}" for v in versions):
            if models[key] is None:
                continue
            metrics = models[key].val(
                data=processed / f"players{data}" / "data.yaml",
                split=args.split,
                imgsz=imgsz,
                batch=cfg["train"]["batch"],
                workers=0,
                project=cfg["runs_dir"] / "val",
                name=f"{key}_on_players{data}" if args.v2 else "players",
                exist_ok=True,
                verbose=False,
            )
            lines += ["", f"| Class ({key} model) | mAP50 | mAP50-95 |", "|---|---|---|"]
            for i, cls in enumerate(metrics.box.ap_class_index):
                _, _, ap50, ap = metrics.box.class_result(i)
                lines.append(f"| {names['players'][int(cls)]} | {ap50:.3f} | {ap:.3f} |")

    report = "\n".join(lines) + "\n"
    suffix = ("_v2" if args.v2 else "") + ("_baseline" if args.baseline_only else "")
    out = cfg["runs_dir"] / f"results_{args.split}{suffix}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"\n{report}\nSaved to {out}")


if __name__ == "__main__":
    main()
