"""Time the detector on live frames and compare your nms() with OpenCV's.

Run with the Windows venv (camera capture is on Windows):
    /mnt/c/Users/thetr/.venvs/ace-win/Scripts/python.exe tools/bench_detector.py
Prints no images and saves none.
"""
import argparse
import statistics
import time

import cv2
import numpy as np

from ace_vision.capture import LatestFrame, start_camera
from ace_vision.boxes import nms
from ace_vision.detector import YoloxDetector, COCO_CLASSES

ap = argparse.ArgumentParser()
ap.add_argument("--index", type=int, default=0)
ap.add_argument("--frames", type=int, default=100)
args = ap.parse_args()

det = YoloxDetector()
print("providers:", det.session.get_providers(), " input:", det.in_w, "x", det.in_h)

buf = LatestFrame()
start_camera(buf, index=args.index)
while buf.get() is None:
    time.sleep(0.01)

ms, seq = [], 0
for _ in range(args.frames):
    while (got := buf.get(seq)) is None:
        time.sleep(0.002)
    seq, frame, _ = got
    t0 = time.perf_counter()
    dets = det.detect(frame)
    ms.append((time.perf_counter() - t0) * 1000)
print(f"frame {frame.shape[1]}x{frame.shape[0]}: median {statistics.median(ms):.1f} ms, "
      f"p95 {sorted(ms)[int(0.95 * len(ms)) - 1]:.1f} ms over {len(ms)} frames")
print("last frame:", [(d.category, round(d.score, 2)) for d in dets] or "nothing detected")

# nms() vs OpenCV's NMSBoxes on the raw candidates of a few frames (per class, same thresholds).
same = 0
for n in range(5):
    seq, frame, _ = buf.get(seq) or buf.get()
    boxes, scores, cls = det.raw_candidates(frame)
    mine, cvs = set(), set()
    for c in np.unique(cls):
        idx = np.flatnonzero(cls == c)
        b = [tuple(map(float, x)) for x in boxes[idx]]
        s = [float(x) for x in scores[idx]]
        mine |= {int(idx[k]) for k in nms(b, s, det.nms_iou)}
        xywh = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in b]
        cvs |= {int(idx[k]) for k in np.array(cv2.dnn.NMSBoxes(xywh, s, 0.0, det.nms_iou)).flatten()}
    same += mine == cvs
    print(f"nms check {n + 1}: {len(boxes)} candidates -> yours kept {len(mine)}, OpenCV kept {len(cvs)}, "
          f"{'same' if mine == cvs else 'DIFFERENT'}")
    time.sleep(0.2)
print(f"nms agreement: {same}/5 frames")
