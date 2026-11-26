"""Detection AP and image-paired bootstrap using per-image match caches."""
from __future__ import annotations

import numpy as np

IOU_LEVELS = tuple(round(float(x), 2) for x in np.arange(0.5, 0.951, 0.05))


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_image(pred, gt, iou_threshold):
    order = sorted(range(len(pred["scores"])), key=lambda i: pred["scores"][i], reverse=True)
    matched = set()
    scores, hits = [], []
    for index in order:
        if pred["labels"][index] != 1:
            continue
        box = pred["boxes"][index]
        overlap, gt_index = max(((iou(box, truth["box"]), j)
                                  for j, truth in enumerate(gt) if j not in matched),
                                 default=(0.0, -1))
        hit = overlap >= iou_threshold
        if hit:
            matched.add(gt_index)
        scores.append(float(pred["scores"][index]))
        hits.append(int(hit))
    return np.asarray(scores, dtype=float), np.asarray(hits, dtype=np.int8), len(gt)


def cache_matches(predictions, truths, levels=IOU_LEVELS):
    by_id = {str(p["image_id"]): p for p in predictions}
    if set(by_id) != set(truths):
        raise ValueError("Prediction and truth image IDs differ")
    image_ids = list(truths)
    caches = {thr: [match_image(by_id[iid], truths[iid], thr) for iid in image_ids]
              for thr in levels}
    return image_ids, caches


def ap_from_cache(entries):
    support = sum(entry[2] for entry in entries)
    if support == 0:
        return float("nan")
    scores = np.concatenate([entry[0] for entry in entries])
    if scores.size == 0:
        return 0.0
    tp = np.concatenate([entry[1] for entry in entries])
    order = np.argsort(-scores, kind="stable")
    tp = tp[order]
    recall = np.cumsum(tp) / support
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.where(indices < len(precision), precision[np.minimum(indices, len(precision)-1)], 0).mean())


def average_precision(predictions, truths, iou_threshold=0.5):
    _, cache = cache_matches(predictions, truths, (iou_threshold,))
    return ap_from_cache(cache[iou_threshold])


def mean_ap(predictions, truths):
    _, cache = cache_matches(predictions, truths)
    return float(np.nanmean([ap_from_cache(cache[thr]) for thr in IOU_LEVELS]))


def map_from_cache(cache, sample=None):
    return float(np.nanmean([ap_from_cache(cache[thr] if sample is None else
                                          [cache[thr][i] for i in sample])
                             for thr in IOU_LEVELS]))


def operating_point(cache, threshold):
    tp = fp = support = 0
    for scores, hits, count in cache:
        selected = hits[scores >= threshold]
        tp += int(selected.sum())
        fp += len(selected) - int(selected.sum())
        support += count
    fn = support - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / support if support else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1}


def best_f1_threshold(cache):
    candidates = np.r_[np.array([.001, .002, .005, .01, .015, .02, .03, .04]),
                       np.arange(0.05, 0.951, 0.025)]
    return max(((float(t), operating_point(cache, float(t))) for t in candidates),
               key=lambda item: item[1]["f1"])


def paired_bootstrap(cache_a, cache_b, n=1000, seed=42, metric="map"):
    if any(len(cache_a[t]) != len(cache_b[t]) for t in IOU_LEVELS):
        raise ValueError("Paired caches must contain the same images")
    size = len(cache_a[0.5])
    rng = np.random.default_rng(seed)
    diffs, values_a, values_b = [], [], []
    for _ in range(n):
        sample = rng.integers(0, size, size)
        if metric == "map":
            a = map_from_cache(cache_a, sample)
            b = map_from_cache(cache_b, sample)
        elif metric == "ap50":
            a = ap_from_cache([cache_a[0.5][i] for i in sample])
            b = ap_from_cache([cache_b[0.5][i] for i in sample])
        else:
            raise ValueError(metric)
        values_a.append(a)
        values_b.append(b)
        diffs.append(a-b)
    return {"delta": (map_from_cache(cache_a) - map_from_cache(cache_b) if metric == "map"
                       else ap_from_cache(cache_a[0.5]) - ap_from_cache(cache_b[0.5])),
            "ci95": np.percentile(diffs, [2.5, 97.5]).tolist(),
            "ci95_combined": np.percentile(values_a, [2.5, 97.5]).tolist(),
            "ci95_baseline": np.percentile(values_b, [2.5, 97.5]).tolist(),
            "replicates": n, "seed": seed, "unit": "image"}
