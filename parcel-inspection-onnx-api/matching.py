"""Task 4 - ORB matching + RANSAC homography."""
import cv2
import numpy as np


def match_and_estimate(template_bgr, scene_bgr, ratio=0.75, ransac_px=5.0):
    t = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    s = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=3000)
    kt, dt = orb.detectAndCompute(t, None)
    ks, ds = orb.detectAndCompute(s, None)
    if dt is None or ds is None:
        raise RuntimeError("no descriptors found")
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(dt, ds, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 10:
        raise RuntimeError(f"only {len(good)} good matches - cannot estimate homography")
    src = np.float32([kt[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([ks[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    if H is None:
        raise RuntimeError("findHomography failed")
    return H, {
        "kp_template": len(kt),
        "kp_scene": len(ks),
        "good_matches": len(good),
        "inliers": int(inl.sum()),
    }
