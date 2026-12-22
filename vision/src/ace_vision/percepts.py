from collections import defaultdict
from dataclasses import dataclass
from ace_vision.geometry import bearing_rad, elevation_rad, distance_from_size
from ace_vision.frames import transform_points, bearing_elevation
from ace_vision.stereo import point_from_disparity, depth_sigma

import numpy as np

@dataclass(frozen=True, slots=True)
class Detection:
    box: tuple[float, float, float, float]
    score: float
    category: str
    
    def __post_init__(self):
        if not (0.0 <= self.score <= 1.0):
            raise ValueError("[Detection init]: score out of bounds")
        if self.box[2] <= self.box[0] or self.box[3] <= self.box[1]:
            raise ValueError("[Detection init]: degenerate box, x2 must be > x1 and y2 must be > y1.")
        
def entity_records(detections, image_size, f_px, known_size_m, t_capture_s, now_s) -> list[dict]:
    age_s = now_s - t_capture_s
    if age_s < 0.0:
        raise ValueError("[entity_records]: age of img is less than 0")
    
    results = []
    grouped_detections = defaultdict(list)
    cx = image_size[0] / 2
    cy = image_size[1] / 2
    
    for d in detections:
        grouped_detections[d.category].append(d)
    
    for category, d_list in grouped_detections.items():
        sorted_detections = sorted(d_list, key=lambda x: x.score, reverse=True)
        for k,d in enumerate(sorted_detections, start=1):
            x1, y1, x2, y2 = d.box
            u = (x1 + x2) / 2
            v = (y1 + y2) / 2
            b = bearing_rad(u, cx, f_px)
            e = elevation_rad(v, cy, f_px)
            distance_m = None
            size_m = None
            if category in known_size_m:
                distance_m = float(distance_from_size(x2 - x1, known_size_m[category], f_px))
                size_m = float(known_size_m[category])
            record = {
                "entity_id": f"{category.replace(' ', '_')}_{k}",
                "category": category,
                "bearing_rad": float(b),
                "elevation_rad": float(e),
                "distance_m": distance_m,
                "size_m": size_m,
                "p_exists": float(d.score),
                "p_category": float(d.score),
                "p_identity": None,
                "status": "visible",
                "time_since_seen_s": float(0.0),
                "approach_mps": float(0.0),
                "bearing_sigma_rad": None,
                "distance_sigma_m": None,
                "age_s": age_s,
                "color_words": []
            }
            results.append(record)
    return results

@dataclass(frozen=True, slots=True)
class StereoRig:
    f_px: float
    cx: float
    cy: float
    baseline_m: float
    T_body_cam: np.ndarray
    
    def __post_init__(self):
        if self.f_px <= 0 or self.baseline_m <= 0:
            raise ValueError("[post_init]: f_px or baseline_m are not positive")
        if np.shape(self.T_body_cam) != (4, 4):
            raise ValueError("[post_init]: T_body_cam is not (4,4)")
        
def locate(box, disparity, rig, pixel_sigma=1.0) -> dict:
    x1, y1, x2, y2 = box
    
    if x2 <= x1 or y2 <= y1:
        raise ValueError("[locate]: degenerate box, x2 must be > x1 and y2 must be > y1.")
    if pixel_sigma < 0:
        raise ValueError("[locate]: pixel sigma cant be negative")
    
    u = (x1 + x2) / 2
    v = (y1 + y2) / 2
    
    if disparity is None:
        ray_cam = np.array([(u - rig.cx) / rig.f_px, (v - rig.cy) / rig.f_px, 1.0])
        R = rig.T_body_cam[0:3, 0:3]
        ray_body = R @ ray_cam
        bearing, elevation = bearing_elevation(ray_body)
        return {
            "bearing_rad": float(bearing),
            "elevation_rad": float(elevation),
            "distance_m": None,
            "size_m": None,
            "distance_sigma_m": None,
            "bearing_sigma_rad": float(pixel_sigma / rig.f_px),
        }
        
    d_px, sigma_px = disparity
    p_cam =  point_from_disparity(u, v, d_px, rig.f_px, rig.cx, rig.cy, rig.baseline_m)
    p_body = transform_points(rig.T_body_cam, p_cam)
    bearing, elevation = bearing_elevation(p_body)
    distance = np.linalg.norm(p_body)
    Z = rig.f_px * rig.baseline_m / d_px

    return {
        "bearing_rad": float(bearing),
        "elevation_rad": float(elevation),
        "distance_m": float(distance),
        "size_m": float((x2 - x1) * Z / rig.f_px),
        "distance_sigma_m": float(depth_sigma(Z, rig.f_px, rig.baseline_m, sigma_px) * np.linalg.norm(p_cam) / Z),
        "bearing_sigma_rad": float(pixel_sigma / rig.f_px),
    }

def entity_records_stereo(detections, disparities, rig, known_size_m, t_capture_s, now_s, pixel_sigma=1.0) -> list[dict]:
    if len(disparities) != len(detections):
        raise ValueError("[entity_records_stereo]: need one disparity per detection")

    age_s = now_s - t_capture_s
    if age_s < 0.0:
        raise ValueError("[entity_records_stereo]: age of img is less than 0")

    results = []
    grouped_detections = defaultdict(list)

    for d, disp in zip(detections, disparities):
        grouped_detections[d.category].append((d, disp))

    for category, d_list in grouped_detections.items():
        sorted_detections = sorted(d_list, key=lambda pair: pair[0].score, reverse=True)
        for k, (d, disp) in enumerate(sorted_detections, start=1):
            x1, y1, x2, y2 = d.box
            loc = locate(d.box, disp, rig, pixel_sigma)

            distance_m = loc["distance_m"]
            size_m = loc["size_m"]
            if disp is None and category in known_size_m:
                distance_m = float(distance_from_size(x2 - x1, known_size_m[category], rig.f_px))
                size_m = float(known_size_m[category])

            record = {
                "entity_id": f"{category.replace(' ', '_')}_{k}",
                "category": category,
                "bearing_rad": loc["bearing_rad"],
                "elevation_rad": loc["elevation_rad"],
                "distance_m": distance_m,
                "size_m": size_m,
                "p_exists": float(d.score),
                "p_category": float(d.score),
                "p_identity": None,
                "status": "visible",
                "time_since_seen_s": float(0.0),
                "approach_mps": float(0.0),
                "bearing_sigma_rad": loc["bearing_sigma_rad"],
                "distance_sigma_m": loc["distance_sigma_m"],
                "age_s": float(age_s),
                "color_words": []
            }
            results.append(record)
    return results