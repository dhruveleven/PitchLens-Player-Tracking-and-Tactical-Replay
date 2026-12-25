import cv2
import numpy as np
import pytest

from pitchlens.tracks import (
    Ball, Person, ball_path, colour_signature, cumulative_warps, is_cut, near_pitch, near_touchline, pitch_outline,
    resting, settle_people,
)

BOX = (0.0, 0.0, 10.0, 20.0)


def path(candidates, steps=None, shots=None, max_gap=5, max_step=10.0, min_score=1.0):
    steps = steps or [np.eye(2, 3)] * len(candidates)
    return ball_path(candidates, cumulative_warps(steps), shots or [0] * len(candidates), max_gap, max_step, min_score)


def test_each_track_gets_its_majority_role():
    frames = [[Person(1, r, 0.8, BOX)] for r in ("referee", "player", "referee")]
    assert [f[0].role for f in settle_people(frames, 1)] == ["referee"] * 3


def test_role_votes_are_weighted_by_confidence():
    frames = [[Person(1, "player", 0.3, BOX)], [Person(1, "player", 0.3, BOX)], [Person(1, "goalkeeper", 0.9, BOX)]]
    assert settle_people(frames, 1)[0][0].role == "goalkeeper"


def test_short_tracks_are_dropped():
    frames = [[Person(1, "player", 0.9, BOX), Person(2, "player", 0.9, BOX)], [Person(1, "player", 0.9, BOX)]]
    assert [[p.track for p in f] for f in settle_people(frames, 2)] == [[1], [1]]


def test_consistent_path_beats_a_more_confident_flash_elsewhere():
    frames = [[Ball(10 + 5 * i, 50, 0.5)] for i in range(8)]
    frames[4].insert(0, Ball(500, 500, 0.95))
    assert [b.x for b in path(frames)] == [10 + 5 * i for i in range(8)]


def test_short_gap_is_filled_and_marked():
    result = path([[Ball(0, 0, 0.8)], [], [], [Ball(24, 12, 0.6)]])
    assert [(b.x, b.y, b.estimated) for b in result] == [
        (0, 0, False), pytest.approx((8, 4, True)), pytest.approx((16, 8, True)), (24, 12, False)]


def test_long_gap_stays_empty():
    ball = [Ball(0, 0, 0.8)]
    result = path([ball, ball, [], [], [], ball, ball], max_gap=2)
    assert [b is not None for b in result] == [True, True, False, False, False, True, True]


def test_weak_isolated_detection_is_dropped():
    assert path([[], [Ball(5, 5, 0.6)], []]) == [None] * 3


def test_camera_pan_does_not_break_or_bend_the_path():
    # The ball lies still while the camera pans 40 px a frame, four times the allowed ball speed.
    pan = np.array([[1.0, 0, -40], [0, 1.0, 0]])
    result = path([[Ball(400, 50, 0.8)], [], [Ball(320, 50, 0.8)]], steps=[np.eye(2, 3), pan, pan])
    assert (result[1].x, result[1].y, result[1].estimated) == pytest.approx((360, 50, True))


def test_nothing_is_filled_across_a_cut():
    result = path([[Ball(0, 0, 0.9)], [Ball(0, 0, 0.9)], [], [Ball(0, 0, 0.9)], [Ball(0, 0, 0.9)]], shots=[0, 0, 1, 1, 1])
    assert result[2] is None and result[1] and result[3]


def scene():
    frame = np.full((540, 960, 3), (90, 40, 40), np.uint8)
    cv2.rectangle(frame, (0, 200), (959, 450), (50, 140, 60), -1)
    return frame


def test_pitch_outline_separates_grass_from_stands():
    outline = pitch_outline(scene())
    assert near_pitch(outline, 480, 300, 5)
    assert not near_pitch(outline, 480, 100, 5) and not near_pitch(outline, 480, 520, 5)
    assert near_pitch(pitch_outline(np.zeros((540, 960, 3), np.uint8)), 5, 5, 0)


def test_cut_is_found_only_when_the_picture_changes():
    a = scene()
    b = np.roll(a, 30, axis=1)
    close_up = np.full_like(a, (30, 30, 200))
    assert not is_cut(colour_signature(a), colour_signature(b), 0.5)
    assert is_cut(colour_signature(a), colour_signature(close_up), 0.5)


def test_moving_ball_beats_a_spare_ball_that_never_moves():
    frames = [[Ball(400, 50, 0.9), Ball(10 + 5 * i, 50, 0.5)] for i in range(20)]
    warps, shots = cumulative_warps([np.eye(2, 3)] * 20), [0] * 20
    still = resting(frames, warps, shots, window=5, radius=4)
    assert all(flags == [True, False] for flags in still)
    result = ball_path(frames, warps, shots, 5, 10.0, 1.0, still, still_weight=0.3)
    assert [b.x for b in result] == [10 + 5 * i for i in range(20)]
    # A resting ball is still found when there is nothing better.
    alone = [[f[0]] for f in frames]
    assert all(ball_path(alone, warps, shots, 5, 10.0, 1.0, [[True]] * 20, still_weight=0.3))


def test_players_off_the_pitch_are_dropped_but_referees_stay():
    people = [Person(1, "player", 0.9, (0, 80, 10, 100)), Person(2, "player", 0.9, (0, 180, 10, 200)),
              Person(3, "referee", 0.9, (50, 180, 60, 200))]
    assert [p.track for p in settle_people([people], 1, [[False, True, True]])[0]] == [1, 3]


def test_near_touchline_is_found_and_dashes_are_not():
    frame = scene()
    assert near_touchline(frame) is None
    for x in range(100, 860, 60):
        cv2.line(frame, (x, 430), (x + 30, 430), (255, 255, 255), 3)
    assert near_touchline(frame) is None
    cv2.line(frame, (0, 380), (959, 400), (255, 255, 255), 3)
    slope, start = near_touchline(frame)
    assert slope * 480 + start == pytest.approx(390, abs=4)


def test_halfway_line_does_not_cut_the_pitch_in_two():
    frame = scene()
    cv2.line(frame, (600, 200), (640, 450), (255, 255, 255), 14)
    outline = pitch_outline(frame)
    assert near_pitch(outline, 100, 300, 0) and near_pitch(outline, 900, 300, 0)
