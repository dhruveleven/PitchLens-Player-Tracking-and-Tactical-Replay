"""Download the open datasets at the revisions pinned in the config."""
from __future__ import annotations

import argparse

from huggingface_hub import snapshot_download

from pitchlens.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/detector.yaml")
    cfg = load_config(parser.parse_args().config)
    for name, ds in cfg["datasets"].items():
        target = cfg["data_dir"] / "raw" / name
        snapshot_download(
            ds["repo"],
            repo_type="dataset",
            revision=ds["revision"],
            local_dir=target,
            allow_patterns=["data/**"],
        )
        count = len(list(target.rglob("*.jpg")))
        print(f"{name}: {count} images in {target}")


if __name__ == "__main__":
    main()
