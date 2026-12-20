import contextlib
import io
import sys

import rclpy
from ace.live.__main__ import test_pup
from ace_ros.brain_node import BrainNode

from ace.live.wire_in import entities_from_wire
from ace_ros.convert import msg_to_tick
import rosbag2_py
from rclpy.serialization import deserialize_message
from ace_msgs.msg import Percepts


def read_percepts(bag_path):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag_path, storage_id="mcap"),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    msgs = []
    while r.has_next():
        topic, data, t_ns = r.read_next()
        if topic == "/percepts":
            msg = deserialize_message(data, Percepts)
            msgs.append(msg)
    return msgs

def replay_through_node(msgs, node):
    lines = []
    for m in msgs:
        line = node.on_percepts(m)
        lines.extend(line)
    return lines

def replay_direct(msgs, loop):
    lines = []
    for m in msgs:
        tick = msg_to_tick(m)
        entities = entities_from_wire(tick, "desk")
        now_s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        lines.extend(loop.step(entities, now_s))
    return lines

def main():
    msgs = read_percepts(sys.argv[1])

    rclpy.init()
    node = BrainNode(loop=test_pup(None, 0))
    with contextlib.redirect_stdout(io.StringIO()):
        through = replay_through_node(msgs, node)
    node.destroy_node()
    rclpy.shutdown()

    direct = replay_direct(msgs, loop=test_pup(None, 0))

    print(f"{len(msgs)} messages, {len(through)} lines through the node, {len(direct)} lines direct")
    if through == direct:
        print("match")
    else:
        n = 0
        while n < len(through) and n < len(direct) and through[n] == direct[n]:
            n += 1
        print(f"differ at line {n + 1}")
