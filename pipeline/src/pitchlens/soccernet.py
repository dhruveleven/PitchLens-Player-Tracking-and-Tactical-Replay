"""Turn SoccerNet game-state labels into the boxes our detectors use."""
from __future__ import annotations

from collections.abc import Sequence

# SoccerNet also has "other" (coaches, substitutes, staff). Our data leaves them unlabelled.
ROLES = ("ball", "goalkeeper", "player", "referee")


def frame_boxes(labels: dict, every: int) -> dict[str, list[dict]]:
    """Boxes for every n-th frame, keyed by file name. Frames without boxes are kept."""
    frames = sorted((i for i in labels["images"] if i["is_labeled"]), key=lambda i: i["file_name"])[::every]
    by_id = {i["image_id"]: i for i in frames}
    boxes: dict[str, list[dict]] = {i["file_name"]: [] for i in frames}
    for a in labels["annotations"]:
        role = (a.get("attributes") or {}).get("role")
        image = by_id.get(a["image_id"])
        if image is None or role not in ROLES or not a.get("bbox_image"):
            continue
        b, w, h = a["bbox_image"], image["width"], image["height"]
        x1, y1 = max(0, b["x"]), max(0, b["y"])
        x2, y2 = min(w, b["x"] + b["w"]), min(h, b["y"] + b["h"])
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        yolo = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
        boxes[image["file_name"]].append({"role": role, "box": yolo})
    return boxes


def yolo_label(boxes: Sequence[dict], names: Sequence[str]) -> str:
    """YOLO label text, keeping only the roles in `names`. Empty text means no objects."""
    rows = [(names.index(b["role"]), b["box"]) for b in boxes if b["role"] in names]
    return "".join(f"{c} " + " ".join(f"{v:.6f}" for v in box) + "\n" for c, box in rows)
