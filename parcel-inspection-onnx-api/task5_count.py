#!/usr/bin/env python3
import json
import time
import cv2
from tracker import CentroidTracker


def main():
    t = CentroidTracker(max_distance=30, max_missed=2, line_x=100)
    for x in range(80, 130, 5):
        t.update([(float(x), 50.0)])
    assert t.count == 1 and t.next_id == 1, f"tracker self-test failed: {t.count} {t.next_id}"
    print("tracker self-test passed")

    gt = json.load(open("data/belt_gt.json", encoding="utf-8"))
    WARMUP, MIN_AREA = 15, 200
    cap = cv2.VideoCapture("data/belt.avi")
    if not cap.isOpened():
        raise SystemExit("cannot open data/belt.avi")

    bgs = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=32, detectShadows=False)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    tracker = CentroidTracker(max_distance=30, max_missed=5, line_x=gt["line_x"])

    frames, t0 = 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        fg = bgs.apply(frame)
        if frames <= WARMUP:
            continue
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cents = []
        for c in contours:
            area = cv2.contourArea(c)
            if area >= MIN_AREA:
                m = cv2.moments(c)
                if m["m00"] != 0:
                    cents.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
        before = tracker.count
        tracker.update(cents)
        if tracker.count > before:
            print(f"frame {frames:3d}: line crossed -> count {tracker.count}")
        if frames == 100:
            cv2.imwrite("out/task5_fgmask_f100.png", fg)

    elapsed = time.perf_counter() - t0
    metrics = {
        "frames": frames,
        "counted": tracker.count,
        "ground_truth": gt["parcels"],
        "tracks_created": tracker.next_id,
        "processing_fps": round(frames / elapsed, 1),
    }
    with open("out/task5_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
