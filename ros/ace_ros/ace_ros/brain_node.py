from ace.core.reviewer import Reviewer
from ace.live.__main__ import test_pup
from ace.runtime.llm_client import LlamaCppClient
from ace_msgs.srv import GetStatus

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException

from ace_ros.qos import OUTPUT_QOS, PERCEPTS_QOS
from ace_msgs.msg import Want, Thought, Feeling, Percepts
from ace_ros.convert import msg_to_tick
from ace.live.wire_in import entities_from_wire
from ace_ros.lines import parse_line

class BrainNode(Node):
    def __init__(self, loop=None, **kwargs):
        super().__init__("brain", **kwargs)
        self.declare_parameter("no_llm", False)
        self.declare_parameter("seed", 0)
        self.declare_parameter("llm_url", "http://127.0.0.1:8090")
        self.declare_parameter("latency_log", "")
        self.declare_parameter("place", "desk")
        seed = self.get_parameter("seed").value
        no_llm = self.get_parameter("no_llm").value
        base_url = self.get_parameter("llm_url").value
        self.create_service(GetStatus, "/brain/status", self.on_status)
        if loop is None:
            if no_llm:
                self.reviewer = None
            else:
                self.reviewer = Reviewer(LlamaCppClient(base_url=base_url))
            self.loop = test_pup(self.reviewer, seed=seed)
        else:
            self.loop = loop
        self.pub_want = self.create_publisher(Want, "/want", OUTPUT_QOS)
        self.pub_feel = self.create_publisher(Feeling, "/feeling", OUTPUT_QOS)
        self.pub_thought = self.create_publisher(Thought, "/thought", OUTPUT_QOS)
        sub = self.create_subscription(Percepts, "/percepts", self.on_percepts, PERCEPTS_QOS)
        self.last_s = None
        
    def on_percepts(self, msg) -> list:
        place = self.get_parameter("place").value
        path = self.get_parameter("latency_log").value
        tick = msg_to_tick(msg)
        entities = entities_from_wire(tick, place)
        
        now_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        hop_s = self.get_clock().now().nanoseconds * 1e-9  - now_s
        age_s = max((e.age_s for e in entities), default=0.0)
        latency_ln = f"{hop_s} {age_s}\n"
        if path != "":
            with open(path, "a") as f:
                f.write(latency_ln)

        if self.last_s is not None and now_s < self.last_s:
            self.get_logger().warning("[on_percepts]: current time is less than last recorded timestamp")
            return []
        lines = self.loop.step(entities, now_s)
        for line in lines:
            print(line, flush=True)
            for m in parse_line(line):
                if isinstance(m, Want):
                    self.pub_want.publish(m)
                elif isinstance(m, Feeling):
                    self.pub_feel.publish(m)
                elif isinstance(m, Thought):
                    self.pub_thought.publish(m) 
        self.last_s = now_s
        return lines
    
    def on_status(self, request, response):
        st = self.loop.status()
        if st.goal is None:
            response.goal = ""
        else:
            response.goal = st.goal
        
        if st.target is None:
            response.target = ""
        else:
            response.target = st.target
            
        if st.score is None:
            response.score = float("nan")
        else:
            response.score = st.score
            
        response.emotion_names = list(st.emotions.keys())
        response.emotion_levels = list(st.emotions.values())
        
        response.ticks = st.ticks
        response.call_in_flight = st.call_in_flight
        return response
    
def main(args=None):
    rclpy.init(args=args)
    node = BrainNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except KeyboardInterrupt:
            pass
        rclpy.try_shutdown()
