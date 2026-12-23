import numpy as np
import pytest

from pitchlens.detection_metrics import ImageResult, iou_matrix, score

BOX = [0, 0, 10, 10]
FAR = [50, 50, 60, 60]


def result(pred, conf, true):
    return ImageResult(
        np.array(pred, dtype=float).reshape(-1, 4),
        np.array(conf, dtype=float),
        np.array(true, dtype=float).reshape(-1, 4),
    )


def test_iou():
    a = np.array([BOX], dtype=float)
    b = np.array([BOX, FAR, [5, 0, 15, 10]], dtype=float)
    assert iou_matrix(a, b)[0] == pytest.approx([1, 0, 1 / 3])


def test_perfect_detection():
    s = score([result([BOX, FAR], [0.9, 0.8], [FAR, BOX])])
    assert (s.ap50, s.precision, s.recall, s.n_true) == pytest.approx((1, 1, 1, 2))


def test_duplicate_detection_is_a_false_positive():
    s = score([result([BOX, BOX], [0.9, 0.8], [BOX])])
    assert (s.precision, s.recall) == pytest.approx((0.5, 1))


def test_low_confidence_hit_counts_for_ap_but_not_recall():
    s = score([result([BOX], [0.1], [BOX])], conf=0.25)
    assert s.ap50 == pytest.approx(1)
    assert s.recall == 0


def test_higher_ranked_mistake_lowers_ap():
    s = score([result([FAR, BOX], [0.9, 0.8], [BOX])])
    assert s.ap50 == pytest.approx(0.5)


def test_missed_everything_and_nothing_to_find():
    assert score([result([], [], [BOX])]).recall == 0
    assert np.isnan(score([result([], [], [])]).ap50)
