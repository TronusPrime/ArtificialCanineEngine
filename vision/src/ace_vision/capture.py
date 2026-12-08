import numpy as np
import threading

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
        