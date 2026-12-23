import io
import zipfile

import httpx
import pytest

from pitchlens.remote_zip import RemoteZip
from pitchlens.soccernet import frame_boxes, yolo_label


def annotation(image_id, role, x=0, y=0, w=10, h=20):
    return {"image_id": image_id, "attributes": {"role": role}, "bbox_image": {"x": x, "y": y, "w": w, "h": h}}


def labels(annotations, frames=4):
    images = [
        {"is_labeled": True, "image_id": str(i), "file_name": f"{i:06d}.jpg", "width": 100, "height": 200}
        for i in range(frames)
    ]
    return {"images": images, "annotations": annotations}


def test_samples_frames_and_keeps_empty_ones():
    boxes = frame_boxes(labels([annotation("0", "ball"), annotation("1", "player")]), every=2)
    assert list(boxes) == ["000000.jpg", "000002.jpg"]
    assert [b["role"] for b in boxes["000000.jpg"]] == ["ball"]
    assert boxes["000002.jpg"] == []


def test_staff_and_pitch_lines_are_ignored():
    pitch = {"image_id": "0", "lines": {}}
    assert frame_boxes(labels([annotation("0", "other"), pitch]), every=1)["000000.jpg"] == []


def test_boxes_are_clipped_to_the_image():
    boxes = frame_boxes(labels([annotation("0", "player", x=-10, y=0, w=20, h=20), annotation("0", "ball", x=100)]), 1)
    assert [b["box"] for b in boxes["000000.jpg"]] == [pytest.approx([0.05, 0.05, 0.1, 0.1])]


def test_yolo_label_uses_the_dataset_class_order():
    boxes = [{"role": "player", "box": [0.5, 0.5, 0.1, 0.2]}, {"role": "ball", "box": [0.1, 0.1, 0.01, 0.01]}]
    assert yolo_label(boxes, ["ball", "goalkeeper", "player", "referee"]).startswith("2 0.500000")
    assert yolo_label(boxes, ["ball"]) == "0 0.100000 0.100000 0.010000 0.010000\n"
    assert yolo_label(boxes[:1], ["ball"]) == ""


@pytest.mark.parametrize("index_bytes", [400, 10**6])
def test_remote_zip_reads_stored_and_compressed_files(index_bytes):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("a.txt", b"x" * 5000, zipfile.ZIP_DEFLATED)
        z.writestr("b.bin", b"stored" * 500, zipfile.ZIP_STORED)
    data = buffer.getvalue()

    def serve(request):
        start, end = map(int, request.headers["range"][6:].split("-"))
        part = data[start : end + 1]
        return httpx.Response(206, content=part, headers={"content-range": f"bytes {start}-{end}/{len(data)}"})

    archive = RemoteZip("https://example.test/a.zip", httpx.Client(transport=httpx.MockTransport(serve)), index_bytes)
    assert archive.read("a.txt") == b"x" * 5000
    assert archive.read("b.bin") == b"stored" * 500
