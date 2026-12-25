#!/usr/bin/env python3
import json
import cv2
import numpy as np

rng = np.random.default_rng(3)
W, H, FPS, N_FRAMES, LINE_X = 320, 240, 20, 240, 160
# (enter_frame, lane_y, speed_px_per_frame, width, height, BGR_colour)
PARCELS = [
    (20, 50, 4, 36, 28, (40, 40, 210)),
    (35, 120, 3, 30, 30, (50, 190, 50)),
    (50, 190, 5, 40, 26, (210, 80, 30)),
    (65, 50, 4, 28, 28, (50, 190, 50)),
    (80, 120, 3, 34, 24, (40, 40, 210)),
]

bg = np.full((H, W, 3), 85, np.uint8)
for y in range(0, H, 24):
    bg[y : y + 2] = 70

writer = cv2.VideoWriter("data/belt.avi", cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
if not writer.isOpened():
    raise SystemExit("VideoWriter could not be opened")

for f in range(N_FRAMES):
    frame = bg.copy()
    for f0, y, v, w, h, col in PARCELS:
        if f < f0:
            continue
        x = -w + v * (f - f0)
        if x <= W:
            cv2.rectangle(frame, (int(x), y - h // 2), (int(x) + w, y + h // 2), col, -1)
    noisy = np.clip(frame.astype(np.float32) + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
    writer.write(noisy)
writer.release()

with open("data/belt_gt.json", "w", encoding="utf-8") as fh:
    json.dump({"line_x": LINE_X, "parcels": len(PARCELS), "frames": N_FRAMES}, fh)
print(f"wrote data/belt.avi: {N_FRAMES} frames {W}x{H} @ {FPS} fps, {len(PARCELS)} parcels")
