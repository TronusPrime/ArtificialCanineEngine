import threading
import time
import numpy as np
import cv2
import sys

class LatestFrame:
    def __init__(self):
        self._frame = None
        self._counter = 0
        self._lock = threading.Lock()
        self._timestamp = 0.0
    
    def put(self, frame, t_capture_s) -> int:
        with self._lock:
            self._frame = frame
            self._timestamp = t_capture_s
            self._counter += 1
            return self._counter
    
    def get(self, after_seq=0) -> tuple[int, np.ndarray, float] | None:
        with self._lock:
            if self._counter > after_seq:
                return (self._counter, self._frame, self._timestamp)
            return None


def start_camera(buf, index=0, width=2560, height=720, fps=30) -> threading.Thread:
    """Open the stereo camera and feed its left eye into `buf` from a daemon thread.
    The mode is set before the first read; changing it on an open capture gives crops.
    """
    source = sys.platform
    if source == "win32":
        cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    elif source == "linux":
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    else:
        raise RuntimeError(f"[start_camera]: invalid source {source}")
    if not cap.isOpened():
        raise RuntimeError(f"[start_camera]: camera {index} did not open")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if got != (width, height):
        cap.release()
        raise RuntimeError(f"[start_camera]: camera {index} gave {got[0]}x{got[1]}, not {width}x{height}; wrong camera?")

    half = width // 2

    def run():
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)    # camera hiccup: don't spin
                continue
            # left eye only; .copy() because OpenCV may reuse the frame's memory
            buf.put(frame[:, :half].copy(), time.monotonic())

    t = threading.Thread(target=run, name="camera", daemon=True)
    t.start()
    return t
