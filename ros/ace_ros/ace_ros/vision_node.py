import subprocess
import threading
import sys
import shlex
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from ace_ros.qos import PERCEPTS_QOS
from ace_msgs.msg import Percepts
from ace_ros.convert import tick_to_msg
from ace_vision.wire import decode_tick
from visualization_msgs.msg import MarkerArray
from ace_ros.geometry import markers_for

class VisionNode(Node):
    def __init__(self, **kwargs):
        super().__init__("vision", **kwargs)
        self.declare_parameter("source", "command")
        self.declare_parameter("command", "python.exe -m ace_vision --index 0 --ball-m 0.057 --f-px 587")
        self.declare_parameter("index", 0)
        self.declare_parameter("f_px", 587.0)
        self.declare_parameter("ball_m", 0.057)
        self.declare_parameter("model", "yolox_s")
        pub_p = self.create_publisher(Percepts, "/percepts", PERCEPTS_QOS)
        pub_m = self.create_publisher(MarkerArray, "/percept_markers", 10)
        self.pub_p = pub_p
        self.pub_m = pub_m
        self.source_ended = False
        self.proc = None
        
    def publish_tick(self, tick):
        time =  self.get_clock().now()
        stamp = time.to_msg() 
        msg = tick_to_msg(tick, stamp)
        self.pub_p.publish(msg)
        self.pub_m.publish(markers_for(msg))
        return msg
    
    def feed_lines(self, lines) -> int:
        count = 0
        for line in lines:
            strip = line.strip()
            if strip == "":
                continue
            try:
                decoded_strip = decode_tick(strip)
                self.publish_tick(decoded_strip)
                count += 1
            except ValueError:
                self.get_logger().warning("[feed_lines]: ValueError from decoding line")
        return count
    
    def start(self):
        source = self.get_parameter("source").value
        if source == "stdin":
            stream = sys.stdin
        elif source == "command":
            command = self.get_parameter("command").value
            self.proc = subprocess.Popen(shlex.split(command), stdout=subprocess.PIPE, text=True)
            stream = self.proc.stdout
        else:
            raise RuntimeError("[start]: source is invalid")
        t = threading.Thread(target=self._read, args=(stream,), daemon=True)
        t.start()
    
    def _read(self, stream):
        self.feed_lines(stream)
        self.source_ended = True
        self.get_logger().info("vision source ended")

    def destroy_node(self):
        if self.proc:
            self.proc.terminate()
        return super().destroy_node()
    

def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    node.start()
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
