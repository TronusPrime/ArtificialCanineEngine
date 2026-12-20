"""Tests for the vision node: which lines it accepts, and what it sends out for each."""
import time

from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from visualization_msgs.msg import MarkerArray

from ace_vision.wire import encode_tick
from ace_ros.vision_node import VisionNode


def line_for(tick):
    return encode_tick(tick["seq"], tick["t"], tick["entities"])


def test_only_good_lines_are_counted(ros, make_tick):
    good = line_for(make_tick(0, (0.1, 1.0)))
    node = VisionNode()
    try:
        # Windows line endings, blank lines and junk all arrive on a real pipe.
        count = node.feed_lines([good + "\r\n", "\r\n", "   ", "not json", '{"v": 2}', good])
    finally:
        node.destroy_node()
    assert count == 2


def test_each_tick_sends_one_arrow_per_thing(ros, make_tick):
    node = VisionNode()
    listener = Node("arrow_listener")
    got = []
    listener.create_subscription(MarkerArray, "/percept_markers", got.append, 10)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    ex.add_node(listener)
    try:
        end = time.monotonic() + 5.0
        while not got and time.monotonic() < end:
            node.publish_tick(make_tick(0, (0.3, 1.0), (-0.2, 2.0)))
            ex.spin_once(timeout_sec=0.05)
    finally:
        ex.shutdown()
        listener.destroy_node()
        node.destroy_node()
    assert got, "no arrows arrived within 5 s"
    assert len(got[0].markers) == 2
