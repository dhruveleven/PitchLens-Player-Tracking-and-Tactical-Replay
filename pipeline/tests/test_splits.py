import pytest

from pitchlens.splits import assign_split, clip_id, clips_in_two_splits, frame_key

HELD_OUT = {"val": ["aaa"], "test": ["bbb"]}


def test_clip_and_frame_come_from_the_file_name():
    name = "08fd33_3_6_png.rf.fc5f6b62.jpg"
    assert clip_id(name) == "08fd33"
    assert frame_key(name) == "08fd33_3_6_png"


def test_unrecognised_name_is_an_error():
    with pytest.raises(ValueError):
        clip_id("frame.jpg")


@pytest.mark.parametrize(("clip", "split"), [("aaa", "val"), ("bbb", "test"), ("ccc", "train")])
def test_assign_split(clip, split):
    assert assign_split(clip, HELD_OUT) == split


def test_clip_held_out_twice_is_an_error():
    with pytest.raises(ValueError):
        assign_split("aaa", {"val": ["aaa"], "test": ["aaa"]})


def test_leak_detection():
    assert clips_in_two_splits({"train": ["a_1.jpg", "a_2.jpg"], "test": ["b_1.jpg"]}) == set()
    assert clips_in_two_splits({"train": ["a_1.jpg"], "test": ["a_2.jpg"]}) == {"a"}
