#!/usr/bin/env python3
import glob
import json
import cv2
import numpy as np

ann = json.load(open("data/scenes/annotations.json", encoding="utf-8"))
stats = {"scenes": len(ann), "objects": 0, "by_shape": {}, "by_colour": {}}
widths, heights = [], []
for scene in ann:
    for obj in scene["objects"]:
        stats["objects"] += 1
        stats["by_shape"][obj["shape"]] = stats["by_shape"].get(obj["shape"], 0) + 1
        stats["by_colour"][obj["colour"]] = stats["by_colour"].get(obj["colour"], 0) + 1
        widths.append(obj["bbox"][2])
        heights.append(obj["bbox"][3])
stats["mean_bbox_wh"] = [round(float(np.mean(widths)), 1), round(float(np.mean(heights)), 1)]
ratios = [float((cv2.imread(p, cv2.IMREAD_GRAYSCALE) > 0).mean()) for p in sorted(glob.glob("data/scenes/masks/*.png"))]
stats["foreground_ratio"] = round(float(np.mean(ratios)), 4)
with open("out/task1_stats.json", "w", encoding="utf-8") as fh:
    json.dump(stats, fh, indent=2)
print(json.dumps(stats, indent=2))
