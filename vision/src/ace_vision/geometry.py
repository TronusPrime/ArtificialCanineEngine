import math

def focal_px_from_diag_fov(width_px, height_px, diag_fov_rad) -> float:
    numerator = math.hypot(width_px, height_px) / 2
    denominator = math.tan(diag_fov_rad / 2)
    return numerator / denominator

def bearing_rad(u, cx, f_px) -> float:
    return math.atan((cx - u) / f_px)

def elevation_rad(v, cy, f_px) -> float:
    return math.atan((cy - v) / f_px)

def distance_from_size(size_px, size_m, f_px) -> float:
    if size_px <= 0 or size_m <= 0:
        raise ValueError("[distance_from_size]: size_m or size_px is less than 0")
    return f_px * size_m / size_px
