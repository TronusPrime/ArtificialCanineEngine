"""Tests for reading a recording back and replaying it."""
import rosbag2_py
from builtin_interfaces.msg import Time
from rclpy.serialization import serialize_message
from std_msgs.msg import String

from ace.live.__main__ import test_pup as fresh_pup
from ace_ros.convert import msg_to_tick, tick_to_msg
from ace_ros.replay import read_percepts, replay_direct


def record(path, ticks):
    """Writes the ticks to a recording, one every 0.1 s, with a second topic mixed in."""
    w = rosbag2_py.SequentialWriter()
    w.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    w.create_topic(rosbag2_py.TopicMetadata(id=0, name="/percepts", type="ace_msgs/msg/Percepts",
                                            serialization_format="cdr"))
    w.create_topic(rosbag2_py.TopicMetadata(id=1, name="/thought", type="std_msgs/msg/String",
                                            serialization_format="cdr"))
    for i, tick in enumerate(ticks):
        t_ns = 500_000_000_000 + i * 100_000_000
        stamp = Time(sec=t_ns // 1_000_000_000, nanosec=t_ns % 1_000_000_000)
        w.write("/percepts", serialize_message(tick_to_msg(tick, stamp)), t_ns)
        w.write("/thought", serialize_message(String(data="not a percept")), t_ns + 1)
    del w


def test_only_percepts_are_read_and_in_order(tmp_path, make_tick):
    ticks = [make_tick(i, (0.3 - 0.02 * i, 1.0)) for i in range(20)]
    record(tmp_path / "run", ticks)
    msgs = read_percepts(str(tmp_path / "run"))
    assert [m.seq for m in msgs] == list(range(20))
    assert msg_to_tick(msgs[7]) == ticks[7]


def test_same_recording_gives_the_same_lines_twice(tmp_path, make_tick):
    # A ball drifts across the view; every fifth tick it is out of sight.
    ticks = [make_tick(i) if i % 5 == 4 else make_tick(i, (0.3 - 0.01 * i, 1.0)) for i in range(60)]
    record(tmp_path / "run", ticks)
    msgs = read_percepts(str(tmp_path / "run"))
    first = replay_direct(msgs, fresh_pup(None, 0))
    second = replay_direct(msgs, fresh_pup(None, 0))
    assert first and first == second
    assert any(line.startswith("want ") for line in first)
