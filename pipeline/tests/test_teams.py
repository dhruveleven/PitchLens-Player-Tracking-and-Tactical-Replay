import cv2
import numpy as np
import pytest

from pitchlens.teams import is_clear, shirt_colour, split_teams, to_bgr, to_lab

GRASS, RED, NAVY, ORANGE = (60, 140, 70), (40, 30, 200), (90, 40, 30), (60, 130, 240)


def lab(bgr):
    return to_lab(np.array([bgr], np.uint8))[0]


def player(shirt, stripe=None):
    frame = np.full((120, 100, 3), GRASS, np.uint8)
    cv2.rectangle(frame, (42, 30), (58, 60), shirt, -1)
    if stripe:
        frame[30:61, 42:59:4] = frame[30:61, 43:59:4] = stripe
    return frame


def test_colour_survives_conversion():
    assert to_bgr(lab(RED)) == pytest.approx(RED, abs=2)


@pytest.mark.parametrize("shirt", [RED, NAVY, (250, 250, 250), (40, 90, 20)])
def test_shirt_is_separated_from_grass(shirt):
    # The box is wider than the player, so grass shows beside the shirt. The last shirt is dark green.
    assert np.linalg.norm(shirt_colour(player(shirt), (36, 20, 64, 100)) - lab(shirt)) < 3


def test_striped_shirt_mixes_both_stripes():
    colour = shirt_colour(player(NAVY, stripe=(250, 250, 250)), (36, 20, 64, 100))
    assert lab(NAVY)[0] + 10 < colour[0] < 90


def test_small_or_cut_off_people_are_skipped():
    frame = player(RED)
    assert shirt_colour(frame, (50, 50, 55, 60)) is None
    assert shirt_colour(frame, (0, 20, 30, 100)) is None


def test_overlapping_people_are_not_sampled():
    assert not is_clear((0, 0, 10, 10), [(5, 5, 20, 20)])
    assert is_clear((0, 0, 10, 10), [(11, 0, 20, 10)])


def test_two_teams_and_a_goalkeeper():
    shirts = {i: lab(RED) + i for i in range(5)} | {i: lab(NAVY) + (i - 10) for i in range(10, 15)} | {20: lab(ORANGE)}
    teams, colours = split_teams(shirts, dict.fromkeys(shirts, 10), 25)
    assert [teams[i] for i in range(5)] == [1] * 5  # navy is darker, so it is team 0
    assert [teams[i] for i in range(10, 15)] == [0] * 5
    assert teams[20] is None
    assert np.linalg.norm(colours[0] - lab(NAVY)) < 6


def test_too_few_players():
    assert split_teams({1: lab(RED)}, {1: 3}, 25) == ({1: None}, None)
