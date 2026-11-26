"""Weighted box fusion, NMS, and score-level stacking for a single target class."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from metrics import iou


def _nms(rows, threshold=0.5):
    rows = sorted(rows, key=lambda x: x["score"], reverse=True)
    kept = []
    for row in rows:
        if all(iou(row["box"], prior["box"]) < threshold for prior in kept):
            kept.append(row)
    return kept


def fuse_image(members, weights, match_iou=0.55, min_score=0.01,
               nms_iou=0.5, max_boxes_per_model=150):
    if len(members) != len(weights):
        raise ValueError("A weight is required for each detector")
    weighted = []
    for member_id, pred in enumerate(members):
        order = sorted(range(len(pred["scores"])),
                       key=lambda i: pred["scores"][i], reverse=True)[:max_boxes_per_model]
        for i in order:
            box, score, label = pred["boxes"][i], pred["scores"][i], pred["labels"][i]
            if label == 1 and score >= min_score:
                weighted.append((float(score), member_id, box))
    weighted.sort(reverse=True, key=lambda row: row[0])
    clusters = []
    for score, member_id, box in weighted:
        best_iou, best_idx = max(((iou(box, c["box"]), index)
                                  for index, c in enumerate(clusters)
                                  if all(item[1] != member_id for item in c["items"])),
                                 default=(0.0, -1))
        if best_iou < match_iou:
            clusters.append({"items": [], "box": list(box)})
            best_idx = len(clusters) - 1
        cluster = clusters[best_idx]
        cluster["items"].append((score, member_id, box))
        coords = np.asarray([row[2] for row in cluster["items"]], dtype=float)
        item_weights = np.asarray([row[0] * weights[row[1]] for row in cluster["items"]])
        cluster["box"] = np.average(coords, axis=0, weights=item_weights).tolist()
    fused = []
    total_weight = sum(weights)
    for cluster in clusters:
        # Each cluster holds at most one contribution per detector.
        member_scores = [0.0] * len(members)
        for score, member_id, _ in cluster["items"]:
            member_scores[member_id] = max(member_scores[member_id], score)
        fused_score = sum(w * s for w, s in zip(weights, member_scores)) / total_weight
        fused.append({"box": cluster["box"], "score": fused_score,
                      "features": member_scores})
    return _nms(fused, nms_iou)


def fuse_dataset(prediction_sets, weights, **kwargs):
    index = [{str(p["image_id"]): p for p in preds} for preds in prediction_sets]
    if any(set(part) != set(index[0]) for part in index[1:]):
        raise ValueError("Detector image IDs differ")
    output, features = [], {}
    for image_id in index[0]:
        rows = fuse_image([part[image_id] for part in index], weights, **kwargs)
        output.append({"image_id": image_id, "boxes": [r["box"] for r in rows],
                       "scores": [r["score"] for r in rows], "labels": [1] * len(rows)})
        features[image_id] = [r["features"] for r in rows]
    return output, features


def union_nms_dataset(prediction_sets, score_floor=0.01, nms_iou=0.5,
                      max_boxes_per_model=150):
    """A hard selection baseline: concatenate detector boxes, then keep NMS winners."""
    index = [{str(p["image_id"]): p for p in preds} for preds in prediction_sets]
    if any(set(part) != set(index[0]) for part in index[1:]):
        raise ValueError("Detector image IDs differ")
    output = []
    for image_id in index[0]:
        rows = []
        for part in index:
            pred = part[image_id]
            order = sorted(range(len(pred["scores"])), key=lambda i: pred["scores"][i],
                           reverse=True)[:max_boxes_per_model]
            rows.extend({"box": pred["boxes"][i], "score": float(pred["scores"][i])}
                        for i in order if pred["labels"][i] == 1
                        and pred["scores"][i] >= score_floor)
        kept = _nms(rows, nms_iou)
        output.append({"image_id": image_id,
                       "boxes": [row["box"] for row in kept],
                       "scores": [row["score"] for row in kept],
                       "labels": [1] * len(kept)})
    return output


def train_stacker(val_predictions, val_features, truths):
    X, y = [], []
    for pred in val_predictions:
        image_id = pred["image_id"]
        for box, features in zip(pred["boxes"], val_features[image_id]):
            X.append(features)
            y.append(int(any(iou(box, truth["box"]) >= 0.5
                             for truth in truths[image_id])))
    if len(set(y)) < 2:
        raise ValueError("Stacking requires both positive and negative validation proposals")
    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    model.fit(X, y)
    return model, {"proposals": len(y), "positive": int(sum(y)),
                   "coefficients": model.coef_[0].tolist(),
                   "intercept": float(model.intercept_[0])}


def apply_stacker(model, predictions, features):
    output = []
    for pred in predictions:
        member_features = features[pred["image_id"]]
        scores = model.predict_proba(member_features)[:, 1].tolist() if member_features else []
        output.append({**pred, "scores": scores})
    return output
