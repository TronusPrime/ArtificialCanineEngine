from ace_msgs.msg import Percepts, Percept
from builtin_interfaces.msg import Time
import math


def tick_to_msg(tick: dict, stamp: Time) -> Percepts:
    msg = Percepts()
    msg.header.stamp = stamp
    msg.header.frame_id = "left_eye"
    msg.seq = tick["seq"]
    msg.t = float(tick["t"])
    percepts = []
    for e in tick["entities"]:
        p = Percept()
        p.entity_id = e["entity_id"]
        p.category = e["category"]
        p.bearing_rad = float(e["bearing_rad"])
        p.elevation_rad = float(e["elevation_rad"])
        if e["distance_m"] is None:
            p.distance_m = float("nan")
        else:
            p.distance_m = float(e["distance_m"])
        if e["size_m"] is None:
            p.size_m = float("nan")
        else:
            p.size_m = float(e["size_m"])
            
        p.p_exists = float(e["p_exists"])
        p.p_category = float(e["p_category"])
        
        if e["p_identity"] is None:
            p.p_identity = float("nan")
        else:
            p.p_identity = float(e["p_identity"])
        
        p.status = e["status"]
        p.time_since_seen_s = float(e["time_since_seen_s"])
        p.approach_mps = float(e["approach_mps"])
        
        if e["bearing_sigma_rad"] is None:
            p.bearing_sigma_rad = float("nan")
        else:
            p.bearing_sigma_rad = float(e["bearing_sigma_rad"])
            
        if e["distance_sigma_m"] is None:
            p.distance_sigma_m = float("nan")
        else:
            p.distance_sigma_m = float(e["distance_sigma_m"])
        
        p.age_s = float(e["age_s"])
        p.color_words = e["color_words"]
        
        percepts.append(p)
    msg.entities = percepts
    return msg        

def msg_to_tick(msg: Percepts) -> dict:
    tick = {}
    tick["v"] = 1
    tick["seq"] = msg.seq
    tick["t"] = msg.t
    entities = []
    for p in msg.entities:
        e = {}
        e["entity_id"] = p.entity_id
        e["category"] = p.category
        e["bearing_rad"] = p.bearing_rad
        e["elevation_rad"] = p.elevation_rad
        
        if math.isnan(p.distance_m):
            e["distance_m"] = None
        else:
            e["distance_m"] = p.distance_m
        
        if math.isnan(p.size_m):
            e["size_m"] = None
        else:
            e["size_m"] = p.size_m
        
        e["p_exists"] = p.p_exists
        e["p_category"] = p.p_category
        
        if math.isnan(p.p_identity):
            e["p_identity"] = None
        else:
            e["p_identity"] = p.p_identity
        
        e["status"] = p.status
        e["time_since_seen_s"] = p.time_since_seen_s
        e["approach_mps"] = p.approach_mps

        if math.isnan(p.bearing_sigma_rad):
            e["bearing_sigma_rad"] = None
        else:
            e["bearing_sigma_rad"] = p.bearing_sigma_rad
            
        if math.isnan(p.distance_sigma_m):
            e["distance_sigma_m"] = None
        else:
            e["distance_sigma_m"] = p.distance_sigma_m
            
        e["age_s"] = p.age_s
        e["color_words"] = p.color_words
        
        entities.append(e)
        
    tick["entities"] = entities
    return tick
