"""Object detector behind one small class: detect(frame_bgr) -> list[Detection].

Backend: YOLOX-S, ONNX export from the official YOLOX release 0.1.1rc0
(github.com/Megvii-BaseDetection/YOLOX). Code and released weights: Apache-2.0.
Vocabulary: COCO 80. Weights live in models/ (gitignored) and are never committed:
    curl -L -o models/yolox_s.onnx \
      https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx

Swapping backends later means writing another class with the same detect().
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ace_vision.boxes import nms
from ace_vision.percepts import Detection

DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "models" / "yolox_s.onnx"

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


class YoloxDetector:
    def __init__(self, model_path=DEFAULT_MODEL, score_threshold=0.35, nms_iou=0.45):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"[YoloxDetector]: no weights at {model_path}; see this module's docstring")
        wanted = ("CUDAExecutionProvider", "CPUExecutionProvider")
        providers = [p for p in wanted if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        _, _, self.in_h, self.in_w = self.session.get_inputs()[0].shape
        self.score_threshold = score_threshold
        self.nms_iou = nms_iou
        self._grids, self._strides = self._make_grids()

    def _make_grids(self):
        grids, strides = [], []
        for s in (8, 16, 32):
            gh, gw = self.in_h // s, self.in_w // s
            ys, xs = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
            grids.append(np.stack((xs, ys), axis=-1).reshape(-1, 2))
            strides.append(np.full((gh * gw, 1), s))
        return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)

    def _preprocess(self, frame_bgr):
        # Letterbox: scale to fit, keep the aspect ratio, pad bottom/right with gray 114.
        # YOLOX 0.1.1rc0 ONNX takes raw BGR 0..255, no mean/std.
        h, w = frame_bgr.shape[:2]
        r = min(self.in_h / h, self.in_w / w)
        resized = cv2.resize(frame_bgr, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        padded = np.full((self.in_h, self.in_w, 3), 114, dtype=np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)
        return np.ascontiguousarray(blob), r

    def raw_candidates(self, frame_bgr):
        """Boxes (x1, y1, x2, y2 in frame pixels), scores and class ids above the score threshold, before NMS."""
        blob, r = self._preprocess(frame_bgr)
        out = self.session.run(None, {self.input_name: blob})[0][0]       # (8400, 85)
        xy = (out[:, :2] + self._grids) * self._strides
        wh = np.exp(out[:, 2:4]) * self._strides
        cls = out[:, 5:].argmax(axis=1)
        scores = out[:, 4] * out[np.arange(len(out)), 5 + cls]
        keep = scores >= self.score_threshold
        xy, wh, cls, scores = xy[keep], wh[keep], cls[keep], scores[keep]
        boxes = np.concatenate((xy - wh / 2, xy + wh / 2), axis=1) / r
        h, w = frame_bgr.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return boxes, scores, cls

    def detect(self, frame_bgr) -> list[Detection]:
        boxes, scores, cls = self.raw_candidates(frame_bgr)
        # Clipping can leave a zero-width box at the edge; Detection rightly refuses those.
        ok = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, scores, cls = boxes[ok], scores[ok], cls[ok]

        dets = []
        for c in np.unique(cls):                      # NMS within each class, with your own nms()
            idx = np.flatnonzero(cls == c)
            kept = nms([tuple(map(float, b)) for b in boxes[idx]], [float(s) for s in scores[idx]], self.nms_iou)
            for k in kept:
                i = idx[k]
                score = min(1.0, max(0.0, float(scores[i])))
                dets.append(Detection(tuple(float(v) for v in boxes[i]), score, COCO_CLASSES[int(c)]))
        dets.sort(key=lambda d: d.score, reverse=True)
        return dets
