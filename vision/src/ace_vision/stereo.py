import numpy as np
import math

def depth_from_disparity(d_px, f_px, baseline_m) -> float:
    if d_px <= 0 or f_px <= 0 or baseline_m <= 0:
        raise ValueError("[depth_from_disparity]: invalid params")
    return f_px * baseline_m / d_px

def depth_sigma(z_m, f_px, baseline_m, disparity_sigma_px) -> float:
    if z_m <= 0 or baseline_m <= 0 or f_px <= 0:
        raise ValueError("[depth_sigma]: positive fields must not be negative or 0")
    if disparity_sigma_px < 0:
        raise ValueError("[depth_sigma]: non-negative field must not be negative")
    return (z_m * z_m) / (f_px * baseline_m) * disparity_sigma_px

def point_from_disparity(u, v, d_px, f_px, cx, cy, baseline_m) -> np.ndarray:
    Z = depth_from_disparity(d_px, f_px, baseline_m)
    X = (u - cx) * Z / f_px
    Y = (v - cy) * Z / f_px
    return np.array([X, Y, Z])

def max_disparity_for(min_depth_m, f_px, baseline_m) -> int:
    if min_depth_m <= 0 or baseline_m <= 0 or f_px <= 0:
        raise ValueError("[max_disparity_for]: positive fields must not be negative or 0")
    return math.ceil(f_px * baseline_m / min_depth_m)