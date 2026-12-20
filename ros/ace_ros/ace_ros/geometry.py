import math
import numpy as np
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point, TransformStamped
from visualization_msgs.msg import Marker, MarkerArray

def quat_rpy(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (math.cos(roll/2), math.sin(roll/2), math.cos(pitch/2),
                              math.sin(pitch/2), math.cos(yaw/2), math.sin(yaw/2))
    return np.array([sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy, cr*cp*cy + sr*sp*sy])

def rotate(q, v):
    u, w = q[:3], q[3]
    return v + 2 * w * np.cross(u, v) + 2 * np.cross(u, np.cross(u, v))

def direction(b, e):
    return np.array([math.cos(e) * math.cos(b), math.cos(e) * math.sin(b), math.sin(e)])

def angles(d):
    return math.atan2(d[1], d[0]), math.atan2(d[2], math.hypot(d[0], d[1]))

def gaze_transform(pan_rad, tilt_rad, stamp):
    t = TransformStamped()
    t.header.stamp = stamp
    t.header.frame_id = "head"
    t.child_frame_id = "eye_gaze"
    
    q = quat_rpy(0.0, -tilt_rad, pan_rad)
    
    t.transform.rotation.x = float(q[0])
    t.transform.rotation.y = float(q[1])
    t.transform.rotation.z = float(q[2])
    t.transform.rotation.w = float(q[3])
    return t

def direction_in_head(bearing_rad, elevation_rad, t):
    r = t.transform.rotation
    q = np.array([r.x, r.y, r.z, r.w])
    
    d = direction(bearing_rad, elevation_rad)
    d_head = rotate(q, d)
    return angles(d_head)

def markers_for(msg):
    arr = MarkerArray()
    for i, e in enumerate(msg.entities):
        m = Marker()
        m.header.frame_id = "left_eye"
        m.header.stamp = msg.header.stamp
        m.ns = "percepts"
        m.id = i
        m.type = Marker.ARROW
        m.action = Marker.ADD

        dist = e.distance_m if not math.isnan(e.distance_m) else 1.0
        tip = dist * direction(e.bearing_rad, e.elevation_rad)
        m.points = [Point(), Point(x=float(tip[0]), y=float(tip[1]), z=float(tip[2]))]

        m.scale.x = 0.02
        m.scale.y = 0.04
        m.scale.z = 0.06
        m.color.r = 1.0
        m.color.g = 0.5
        m.color.a = 1.0
        m.lifetime = Duration(nanosec=500_000_000)
        arr.markers.append(m)
    return arr
