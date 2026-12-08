from collections import defaultdict
from dataclasses import dataclass
from ace_vision.geometry import bearing_rad, elevation_rad, distance_from_size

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