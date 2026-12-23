"""Split images by source clip so near-identical frames never cross splits."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

SPLITS = ("train", "val", "test")


def clip_id(filename: str) -> str:
    """Source clip of an image: `08fd33_3_6_png.rf.<hash>.jpg` -> `08fd33`."""
    clip, sep, _ = filename.partition("_")
    if not sep or not clip:
        raise ValueError(f"no clip id in file name: {filename}")
    return clip


def frame_key(filename: str) -> str:
    """Frame name without the Roboflow export hash, used to spot repeats."""
    return filename.split(".rf.")[0]


def assign_split(clip: str, held_out: Mapping[str, Iterable[str]]) -> str:
    """Return the split a clip belongs to. Clips not held out are training data."""
    hits = [name for name in ("val", "test") if clip in set(held_out[name])]
    if len(hits) > 1:
        raise ValueError(f"clip {clip} is in both val and test")
    return hits[0] if hits else "train"


def clips_in_two_splits(files: Mapping[str, Iterable[str]]) -> set[str]:
    """Clips that appear in more than one split. Should always be empty."""
    seen: dict[str, str] = {}
    leaked: set[str] = set()
    for split, names in files.items():
        for name in names:
            clip = clip_id(name)
            if seen.setdefault(clip, split) != split:
                leaked.add(clip)
    return leaked
