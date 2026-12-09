from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True, slots=True)
class MotionResult:
    moved: bool
    area: float
    
class MotionCheck:
    def __init__(self, alpha=0.05, diff_threshold=25.0, min_area=0.01):
        if not (0 < alpha <= 1 and diff_threshold > 0 and 0 < min_area <= 1):
            raise ValueError("[motion check init]: failed")
        self._alpha = alpha
        self._diff_threshold = diff_threshold
        self._min_area = min_area
        self._background = None
    
    def update(self, gray) -> MotionResult:
        gray = gray.astype(np.float64)
        if self._background is None:
            self._background = gray
            return MotionResult(False, 0.0)
        if gray.shape != self._background.shape:
            raise ValueError("[update]: frame differs in shape from first frame")
        changed = abs(gray - self._background) > self._diff_threshold
        area = changed.mean()
        moved = area >= self._min_area
        self._background += self._alpha * (gray-self._background)
        return MotionResult(moved=moved, area=area)