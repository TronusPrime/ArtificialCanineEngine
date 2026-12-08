"""Live viewer for the Arducam B0574 stereo camera, run with Windows Python.

The Windows Settings camera preview stays gray for this camera (YUY2-only stereo
modes), so use this to look at both eyes. It draws a line between the two halves
and shows the live fps, plus a focus score per eye (sharpness of the boxed centre
region; turn each M12 lens until its score peaks). Keys: s saves the current frame (no overlay) next to where
you ran it, q or Esc quits.

Needs a Windows venv with opencv-python. From WSL:
    /mnt/c/Users/<you>/.venvs/ace-win/Scripts/python.exe -I tools/arducam_view.py
Options: --size 3840x1200 | 2560x720 (default) | 1280x480, --index N (default 1;
index 0 is usually the laptop's built-in webcam).

If the window shows no frames: close every other camera app, then unplug the
camera AND its USB hub for about 15 s. If it is on a hub, it must be on the
hub's USB3 side (Device Manager: parent "Generic SuperSpeed USB Hub").
"""
import argparse
import time

import cv2

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--size", default="2560x720", help="WIDTHxHEIGHT of the side-by-side frame")
ap.add_argument("--index", type=int, default=1, help="camera index (0 = built-in webcam)")
args = ap.parse_args()
W, H = (int(v) for v in args.size.lower().split("x"))

cap = cv2.VideoCapture(args.index, cv2.CAP_MSMF)
if not cap.isOpened():
    raise SystemExit(f"camera {args.index} did not open; try --index 0 or 2")
# Set the mode before the first read. Changing it on an open capture
# returned top-left crops of the full frame instead of a new mode.
cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
print(f"asked {W}x{H}, got {cap.get(3):.0f}x{cap.get(4):.0f}")

win = "Arducam B0574 (s = save, q = quit)"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
cv2.resizeWindow(win, 1600, int(1600 * H / W))

n, t0, fps, misses = 0, time.time(), 0.0, 0
while True:
    ok, frame = cap.read()
    if not ok:
        misses += 1
        if misses % 20 == 1:
            print("no frame from camera")
        if cv2.waitKey(100) & 0xFF in (ord("q"), 27):
            break
        continue
    misses = 0
    n += 1
    if time.time() - t0 >= 1:
        fps, n, t0 = n / (time.time() - t0), 0, time.time()

    raw = frame.copy()
    h, w = frame.shape[:2]
    s = max(1, w // 1280)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.line(frame, (w // 2, 0), (w // 2, h), (0, 0, 255), 2)
    cv2.putText(frame, "LEFT HALF", (20, 50 * s), font, 1.2 * s, (0, 255, 255), 2 * s)
    cv2.putText(frame, "RIGHT HALF", (w // 2 + 20, 50 * s), font, 1.2 * s, (0, 255, 255), 2 * s)
    cv2.putText(frame, f"{w}x{h}  {fps:.1f} fps", (20, h - 20 * s), font, 1.0 * s, (0, 255, 0), 2 * s)
    # Focus score per eye: variance of the Laplacian over the centre of each
    # half. Higher is sharper; turn the M12 lens until the number peaks.
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    for k, x0 in enumerate((0, w // 2)):
        cx, cy, rw, rh = x0 + w // 4, h // 2, w // 8, h // 4
        roi = gray[cy - rh:cy + rh, cx - rw:cx + rw]
        score = cv2.Laplacian(roi, cv2.CV_64F).var()
        cv2.rectangle(frame, (cx - rw, cy - rh), (cx + rw, cy + rh), (255, 255, 0), s)
        cv2.putText(frame, f"focus {score:.0f}", (x0 + 20, 100 * s), font, 1.2 * s, (255, 255, 0), 2 * s)
    cv2.imshow(win, frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        break
    if key == ord("s"):
        name = f"arducam_{w}x{h}_{time.strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(name, raw)
        print("saved", name)
    if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()
