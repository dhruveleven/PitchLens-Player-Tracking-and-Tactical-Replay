"""Train one detector: `players` (4 classes) or `ball` (ball only). The `_v2` sets add SoccerNet."""
from __future__ import annotations

import argparse

from ultralytics import YOLO

from pitchlens.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["players", "ball", "players_v2", "ball_v2"])
    parser.add_argument("--config", default="configs/detector.yaml")
    parser.add_argument("--epochs", type=int, help="override the config")
    parser.add_argument("--batch", type=int, help="override the config, lower it if memory runs out")
    parser.add_argument("--imgsz", type=int, help="override the config")
    parser.add_argument("--name", help="run folder name, defaults to the model name")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run = args.name or args.model

    run_dir = cfg["runs_dir"] / "train" / run
    last = run_dir / "weights" / "last.pt"

    if args.resume:
        if not last.exists():
            raise SystemExit(f"nothing to resume at {last}")
        model = YOLO(last)
        # Ultralytics marks finished runs with epoch -1, and resuming one would
        # silently start a new run on its default dataset.
        if model.ckpt.get("epoch", -1) < 0:
            raise SystemExit(f"{run} already finished training, nothing to resume")
        model.train(resume=True)
        return
    if last.exists():
        raise SystemExit(f"{run_dir} already has weights. Use --resume, pass --name, or rename that folder.")

    settings = dict(cfg["train"])
    base = cfg["data_dir"] / "weights" / settings.pop("base_weights")
    base.parent.mkdir(parents=True, exist_ok=True)
    settings |= {k: v for k in ("epochs", "batch", "imgsz") if (v := getattr(args, k)) is not None}
    YOLO(base).train(
        data=cfg["data_dir"] / "processed" / args.model / "data.yaml",
        project=cfg["runs_dir"] / "train",
        name=run,
        exist_ok=True,
        seed=cfg["seed"],
        **settings,
    )


if __name__ == "__main__":
    main()
