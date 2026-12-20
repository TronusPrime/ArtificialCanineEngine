"""Tests for the gaze geometry: turning the eye, and the arrows drawn for what it sees."""
import math

from builtin_interfaces.msg import Time
from pytest import approx

from ace_ros.convert import tick_to_msg
from ace_ros.geometry import direction_in_head, gaze_transform, markers_for


def test_pan_then_opposite_pan_returns_to_start():
    there = gaze_transform(0.3, 0.0, Time())
    back = gaze_transform(-0.3, 0.0, Time())
    b, e = direction_in_head(0.1, 0.05, there)
    b, e = direction_in_head(b, e, back)
    assert (b, e) == approx((0.1, 0.05))


def test_thing_dead_ahead_of_the_eye_is_where_the_eye_points():
    # The camera rides in the eye, so "straight ahead" for the camera is the gaze direction for the head.
    gaze = gaze_transform(0.4, 0.2, Time())
    assert direction_in_head(0.0, 0.0, gaze) == approx((0.4, 0.2))


def test_arrow_is_as_long_as_the_distance(make_tick):
    msg = tick_to_msg(make_tick(0, (0.2, 0.75)), Time())
    tip = markers_for(msg).markers[0].points[1]
    assert math.sqrt(tip.x ** 2 + tip.y ** 2 + tip.z ** 2) == approx(0.75)
    assert tip.y > 0                        # a positive bearing is to the left, and left is +y


def test_arrow_is_one_metre_when_the_distance_is_unknown(make_tick):
    msg = tick_to_msg(make_tick(0, (-0.1, None)), Time())
    tip = markers_for(msg).markers[0].points[1]
    assert math.sqrt(tip.x ** 2 + tip.y ** 2 + tip.z ** 2) == approx(1.0)


def test_no_arrows_when_nothing_is_seen(make_tick):
    assert markers_for(tick_to_msg(make_tick(0), Time())).markers == []
