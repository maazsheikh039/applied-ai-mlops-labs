#!/usr/bin/env python3
import json
import time
import numpy as np
import torch
from skimage import data
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.ops import batched_nms
from nms import nms_numpy


def main():
    b = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], np.float32)
    s = np.array([0.9, 0.8, 0.7], np.float32)
    assert nms_numpy(b, s, 0.5) == [0, 2], "nms self-test failed"
    print("nms self-test passed")

    torch.set_num_threads(2)
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    categories = weights.meta["categories"]

    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=weights,
        box_score_thresh=0.05,
        box_nms_thresh=1.0,
    )
    model.eval()
    preprocess = weights.transforms()

    images = {
        "astronaut": data.astronaut(),
        "chelsea": data.chelsea(),
        "coffee": data.coffee(),
    }
    score_t, iou_t = 0.5, 0.5
    report, all_match = {"images": {}, "latency_ms": {}}, True

    for name, img in images.items():
        x = preprocess(torch.from_numpy(img).permute(2, 0, 1))
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model([x])[0]
        ms = (time.perf_counter() - t0) * 1000

        boxes, scores, labels = out["boxes"], out["scores"], out["labels"]
        keep_tv = batched_nms(boxes, scores, labels, iou_t).tolist()
        keep_mine = []
        for lab in labels.unique():
            idx = torch.where(labels == lab)[0]
            k = nms_numpy(boxes[idx].numpy(), scores[idx].numpy(), iou_t)
            keep_mine.extend(idx[torch.as_tensor(k, dtype=torch.long)].tolist())

        match = set(keep_mine) == set(keep_tv)
        all_match &= match
        final = [i for i in keep_tv if float(scores[i]) >= score_t]
        dets = [
            {
                "label": categories[int(labels[i])],
                "score": round(float(scores[i]), 3),
                "box": [round(float(v), 1) for v in boxes[i]],
            }
            for i in final
        ]
        report["images"][name] = dets
        report["latency_ms"][name] = round(ms, 1)
        print(
            f"{name}: {img.shape} raw={len(scores)} after_nms={len(keep_tv)} "
            f"final(score>={score_t})={len(final)} nms_match={match} ({ms:.0f} ms)"
        )
        for d in dets:
            print(f"  {d['label']:12s} {d['score']:.3f} box={d['box']}")

    report["nms_match"] = bool(all_match)
    with open("out/task7_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
