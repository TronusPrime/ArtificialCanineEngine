import json
from pathlib import Path

import numpy as np

from ace_vision.percepts import StereoRig

CALIBRATION_VERSION = 1

ARRAY_SHAPES = {
    "K_left": (3, 3), "dist_left": (5,),
    "K_right": (3, 3), "dist_right": (5,),
    "R": (3, 3), "T": (3,),
    "R1": (3, 3), "R2": (3, 3),
}
RECTIFIED_KEYS = ("f_px", "cx", "cy", "baseline_m")

def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)

def _all_numbers(x) -> bool:
    if isinstance(x, list):
        return all(_all_numbers(item) for item in x)
    return _is_number(x)

def load_calibration(path) -> dict:
    try:
        data = json.loads(Path(path).read_text())
    except json.JSONDecodeError as e:
        raise ValueError("[load_calibration]: file is not valid JSON") from e
    if not isinstance(data, dict):
        raise ValueError("[load_calibration]: top level must be an object")

    for key in ("v", "image_size", "rectified", *ARRAY_SHAPES):
        if key not in data:
            raise ValueError(f"[load_calibration]: missing key '{key}'")

    v = data["v"]
    if isinstance(v, bool) or not isinstance(v, int) or v != CALIBRATION_VERSION:
        raise ValueError(f"[load_calibration]: v must be the integer {CALIBRATION_VERSION}")

    size = data["image_size"]
    if not isinstance(size, list) or len(size) != 2:
        raise ValueError("[load_calibration]: image_size must be [width, height]")
    for n in size:
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError("[load_calibration]: image_size must be two positive whole numbers")

    out = {"image_size": (size[0], size[1])}

    for key, shape in ARRAY_SHAPES.items():
        if not _all_numbers(data[key]):
            raise ValueError(f"[load_calibration]: '{key}' holds something that is not a number")
        try:
            arr = np.array(data[key], dtype=np.float64)
        except ValueError as e:
            raise ValueError(f"[load_calibration]: '{key}' is not a regular array") from e
        if arr.shape != shape:
            raise ValueError(f"[load_calibration]: '{key}' has shape {arr.shape}, expected {shape}")
        out[key] = arr

    rectified = data["rectified"]
    if not isinstance(rectified, dict):
        raise ValueError("[load_calibration]: rectified must be an object")
    for key in RECTIFIED_KEYS:
        if key not in rectified:
            raise ValueError(f"[load_calibration]: rectified is missing '{key}'")
        if not _is_number(rectified[key]):
            raise ValueError(f"[load_calibration]: rectified '{key}' is not a number")
        out[key] = float(rectified[key])

    if out["f_px"] <= 0 or out["baseline_m"] <= 0:
        raise ValueError("[load_calibration]: f_px and baseline_m must be positive")

    t_length = float(np.linalg.norm(out["T"]))
    if abs(out["baseline_m"] - t_length) > 0.001:
        raise ValueError("[load_calibration]: baseline_m does not match the length of T (wrong units?)")

    return out

def rig_from_calibration(cal, T_body_cam) -> StereoRig:
    return StereoRig(
        f_px=cal["f_px"],
        cx=cal["cx"],
        cy=cal["cy"],
        baseline_m=cal["baseline_m"],
        T_body_cam=np.asarray(T_body_cam, dtype=float),
    )
