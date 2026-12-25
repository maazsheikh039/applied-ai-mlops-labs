#!/usr/bin/env python3
import json
import cv2
import numpy as np
from matching import match_and_estimate

rng = np.random.default_rng(7)


def make_label(h=200, w=300):
    lab = np.full((h, w), 255, np.uint8)
    cv2.rectangle(lab, (2, 2), (w - 3, h - 3), 0, 3)
    code = (rng.integers(0, 2, size=(12, 12)) * 255).astype(np.uint8)
    lab[16:112, 16:112] = cv2.resize(code, (96, 96), interpolation=cv2.INTER_NEAREST)
    x = 130
    while x < 285:
        bw = int(rng.integers(1, 5))
        if rng.random() < 0.5:
            lab[20:100, x : x + bw] = 0
        x += bw
    cv2.putText(lab, "PARCEL 7731-A", (16, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    cv2.putText(lab, "DEST: HUB-04 ZONE C", (16, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1)
    return cv2.cvtColor(lab, cv2.COLOR_GRAY2BGR)


def corner_errors(H, src, truth):
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    return proj, np.linalg.norm(proj - truth, axis=1)


def main():
    template = make_label()
    th, tw = template.shape[:2]
    src = np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]])
    dst = np.float32([[230, 110], [505, 150], [480, 365], [205, 320]])
    H_true = cv2.getPerspectiveTransform(src, dst)

    scene = np.full((480, 640, 3), 82, np.uint8)
    for y in range(0, 480, 24):
        scene[y : y + 2] = 67
    cv2.circle(scene, (90, 400), 35, (40, 40, 210), -1)
    cv2.circle(scene, (580, 60), 25, (50, 190, 50), -1)

    warped = cv2.warpPerspective(template, H_true, (640, 480))
    wmask = cv2.warpPerspective(np.full((th, tw), 255, np.uint8), H_true, (640, 480))
    scene[wmask > 0] = warped[wmask > 0]
    scene = np.clip(scene.astype(np.float32) + rng.normal(0, 4, scene.shape), 0, 255).astype(np.uint8)

    cv2.imwrite("out/task4_template.png", template)
    cv2.imwrite("out/task4_scene.png", scene)

    H, stats = match_and_estimate(template, scene)
    proj, err = corner_errors(H, src, dst)
    print("stats:", stats)
    print("corner errors px", np.round(err, 2).tolist(), "mean:", round(float(err.mean()), 3))

    vis = scene.copy()
    cv2.polylines(vis, [np.int32(proj)], True, (0, 255, 255), 2)
    cv2.imwrite("out/task4_located.png", vis)

    rectified = cv2.warpPerspective(scene, np.linalg.inv(H), (tw, th))
    cv2.imwrite("out/task4_rectified.png", rectified)
    psnr = cv2.PSNR(
        cv2.cvtColor(template, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY),
    )
    print("rectified vs template PSNR (dB):", round(psnr, 2))

    rot = cv2.rotate(scene, cv2.ROTATE_90_CLOCKWISE)
    dst_rot = np.float32([[479 - y, x] for x, y in dst])
    H_rot, stats_rot = match_and_estimate(template, rot)
    _, err_rot = corner_errors(H_rot, src, dst_rot)
    print("rotated stats:", stats_rot, "mean corner error:", round(float(err_rot.mean()), 3))

    metrics = {
        "stats": stats,
        "mean_corner_error_px": round(float(err.mean()), 3),
        "rotated_inliers": stats_rot["inliers"],
        "rotated_mean_corner_error_px": round(float(err_rot.mean()), 3),
        "rectified_psnr_db": round(psnr, 2),
    }
    with open("out/task4_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)


if __name__ == "__main__":
    main()
