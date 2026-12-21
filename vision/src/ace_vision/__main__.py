"""Vision side: camera -> motion check -> detector -> entity records -> one JSON line per tick.

Runs on Windows Python (camera capture is on Windows; see LAB.md part B notes). From WSL:
    /mnt/c/Users/thetr/.venvs/ace-win/Scripts/python.exe -m ace_vision | .venv/bin/python -m ace.live

stdout carries only ticks; status goes to stderr.
"""
import argparse
import sys
import time
from collections import deque

import cv2

from ace_vision.capture import LatestFrame, start_camera
from ace_vision.detector import DEFAULT_MODEL, TrtDetector, YoloxDetector
from ace_vision.motion import MotionCheck
from ace_vision.percepts import entity_records
from ace_vision.wire import encode_tick

TICK_S = 0.1          # main loop at 10 Hz
DETECT_EVERY_S = 0.25  # detector cadence, plus right away when motion fires


def log(*a):
    print(*a, file=sys.stderr, flush=True)


TRAIL_S = 2.0  # how long a box center's trail stays on screen


def _color(category):
    # A stable color per category, so a ball is always the same color.
    h = sum(ord(c) * 31 ** i for i, c in enumerate(category)) & 0xFFFFFF
    return (64 + (h & 0x7F), 64 + ((h >> 8) & 0x7F), 64 + ((h >> 16) & 0x7F))


def draw_view(frame, dets, recs, trails, now, moved, fresh, age_s):
    """What ACE sees: the left eye, each detection's box and label, recent trails, and the bearing-0 line."""
    view = frame.copy()
    h, w = view.shape[:2]
    cv2.line(view, (w // 2, 0), (w // 2, h), (90, 90, 90), 1)             # bearing 0 (straight ahead)

    by_id = {r["entity_id"]: r for r in recs}
    ranked = {}
    for d in sorted(dets, key=lambda d: d.score, reverse=True):         # same id rule as entity_records
        k = ranked.get(d.category, 0) + 1
        ranked[d.category] = k
        r = by_id[f"{d.category.replace(' ', '_')}_{k}"]
        x1, y1, x2, y2 = (int(round(v)) for v in d.box)
        c = _color(d.category)
        cv2.rectangle(view, (x1, y1), (x2, y2), c, 2)
        dist = "?" if r["distance_m"] is None else f"{r['distance_m']:.2f} m"
        deg = round(abs(r["bearing_rad"]) * 57.29578)
        side = "ahead" if deg == 0 else ("left" if r["bearing_rad"] > 0 else "right")
        label = f"{r['entity_id']} {d.score:.2f} | {dist} | {deg} deg {side}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = y1 - 6 if y1 - th - 8 > 0 else y2 + th + 6
        lx = max(0, min(x1, w - tw - 6))                                  # keep the label inside the frame
        cv2.rectangle(view, (lx, ty - th - 4), (lx + tw + 6, ty + 4), c, -1)
        cv2.putText(view, label, (lx + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if fresh:
            trails.setdefault(r["entity_id"], deque()).append((now, ((x1 + x2) // 2, (y1 + y2) // 2), c))

    for eid in list(trails):                                              # fading trails of box centers
        pts = trails[eid]
        while pts and now - pts[0][0] > TRAIL_S:
            pts.popleft()
        if not pts:
            del trails[eid]
            continue
        for (_, p, c), (_, q, _) in zip(pts, list(pts)[1:]):
            cv2.line(view, p, q, c, 2, cv2.LINE_AA)
        cv2.circle(view, pts[-1][1], 4, pts[-1][2], -1)

    status = f"{len(dets)} seen | age {age_s * 1000:.0f} ms | motion {'YES' if moved else 'no'} | q to quit"
    (sw, sh), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(view, (4, h - sh - 22), (sw + 18, h - 4), (0, 0, 0), -1)
    cv2.putText(view, status, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    return view


def main():
    ap = argparse.ArgumentParser(description="ACE vision process (V1)")
    ap.add_argument("--index", type=int, default=0, help="camera index (MSMF); the Arducam was 0 on 2026-12-08")
    ap.add_argument("--f-px", type=float, default=528.5, help="focal length in pixels for one 1280-wide eye")
    ap.add_argument("--ball-m", type=float, default=0.065, help="real diameter of your ball, metres")
    ap.add_argument("--latency-log", help="append age_s of each freshly detected record here (part F)")
    ap.add_argument("--model", default="yolox_s", help="weights in models/, without .onnx (yolox_s, yolox_m)")
    ap.add_argument("--show", action="store_true", help="open a window with what ACE sees: boxes, labels, trails")
    args = ap.parse_args()

    known_size_m = {"sports ball": args.ball_m}
    engine = DEFAULT_MODEL.with_name(args.model + ".engine")
    if engine.exists():
        detector = TrtDetector(engine)
    else:
        detector = YoloxDetector(DEFAULT_MODEL.with_name(args.model + ".onnx"))

    motion = MotionCheck()
    buf = LatestFrame()
    start_camera(buf, index=args.index)
    lat = open(args.latency_log, "a") if args.latency_log else None
    log(f"[vision] detector on {detector.backend}, f_px={args.f_px}, waiting for frames...")
    
    while buf.get() is None:
        time.sleep(0.01)

    seq = 0                 # tick counter on the wire
    frame_seq = 0           # last frame taken from the buffer
    last_dets, last_t_capture, last_size = [], None, None
    last_detect_at = -1e9
    next_tick = time.monotonic()
    moved, frame, trails = False, None, {}

    while True:
        got = buf.get(frame_seq)
        if got is not None:
            frame_seq, frame, t_capture = got
            small = cv2.pyrDown(cv2.pyrDown(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))   # 1280x720 -> 320x180
            moved = motion.update(small).moved

            now = time.monotonic()
            if moved or now - last_detect_at >= DETECT_EVERY_S:
                last_dets = detector.detect(frame)
                last_t_capture = t_capture
                last_size = (frame.shape[1], frame.shape[0])
                last_detect_at = now
                fresh = True
            else:
                fresh = False
        else:
            fresh = False

        now = time.monotonic()
        if last_t_capture is not None:
            # No new detections: re-send the last ones; entity_records recomputes their (growing) age.
            recs = entity_records(last_dets, last_size, args.f_px, known_size_m, last_t_capture, now)
            seq += 1
            print(encode_tick(seq, now, recs), flush=True)
            if fresh and lat:
                for r in recs:
                    lat.write(f"{r['age_s']:.4f}\n")
                lat.flush()
            if args.show and frame is not None:
                cv2.imshow("ACE sees (left eye)", draw_view(frame, last_dets, recs, trails, now, moved, fresh, now - last_t_capture))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

        next_tick += TICK_S
        time.sleep(max(0.0, next_tick - time.monotonic()))


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
