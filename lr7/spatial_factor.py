"""Optional independent spatial annotations in original-image pixel coordinates.

Input JSON example:
{"val": {"1": {"roads": [[[0, 100], [500, 100]]], "buildings": []}},
 "test": {"1": {"roads": [[[0, 100], [500, 100]]], "buildings": []}}}

Each road is a polyline; each building is a polygon. Missing annotations for any
image are an error, so a partially populated map cannot silently bias evaluation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt


def load_spatial(path: Path, split: str, image_ids, *, kind="road"):
    if Path(path).suffix.lower() == ".npz":
        if kind not in ("road", "building", "road_or_building"):
            raise ValueError(f"Unknown semantic context: {kind}")
        with np.load(path, allow_pickle=False) as content:
            keys = content["keys"].tolist()
            indices = {key: i for i, key in enumerate(keys)}
            road = content["road_masks"]
            building = content["building_masks"]
            widths, heights = content["widths"], content["heights"]
            missing = set(image_ids) - {key.split(":", 1)[1] for key in keys
                                        if key.startswith(split + ":")}
            if missing:
                raise ValueError(f"Missing {split} semantic masks for {len(missing)} images")
            result = {}
            for iid in image_ids:
                index = indices[f"{split}:{iid}"]
                mask = (road[index] if kind == "road" else building[index]
                        if kind == "building" else road[index] | building[index]).astype(bool)
                height, width = mask.shape
                image_width, image_height = int(widths[index]), int(heights[index])
                if mask.any():
                    distances = distance_transform_edt(
                        ~mask, sampling=(image_height / height, image_width / width))
                else:
                    distances = np.full(mask.shape, math.hypot(image_width, image_height))
                result[iid] = {"distance_map": distances.astype(np.float32),
                               "image_width": image_width, "image_height": image_height,
                               "visible_pixels": int(mask.sum())}
            return result
    spatial = json.loads(Path(path).read_text(encoding="utf-8"))
    if split not in spatial:
        raise ValueError(f"Spatial file has no {split} split")
    mapping = spatial[split]
    missing = set(image_ids) - set(mapping)
    if missing:
        raise ValueError(f"Missing {split} spatial annotations for {len(missing)} images")
    empty = [iid for iid in image_ids
             if not mapping[iid].get("roads") and not mapping[iid].get("buildings")]
    if empty:
        raise ValueError(f"Missing road/building geometry for {len(empty)} {split} images")
    return mapping


def point_segment_distance(p, a, b):
    vx, vy = b[0] - a[0], b[1] - a[1]
    denominator = vx * vx + vy * vy
    t = max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) /
                         denominator)) if denominator else 0.0
    return math.hypot(p[0] - (a[0] + t * vx), p[1] - (a[1] + t * vy))


def inside_polygon(point, polygon):
    x, y = point
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if (a[1] > y) != (b[1] > y):
            crossing = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x < crossing:
                inside = not inside
    return inside


def distance_to_context(box, annotation):
    point = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    if "distance_map" in annotation:
        grid = annotation["distance_map"]
        row = min(grid.shape[0] - 1, max(0, int(point[1] * grid.shape[0] /
                                                   annotation["image_height"])))
        col = min(grid.shape[1] - 1, max(0, int(point[0] * grid.shape[1] /
                                                   annotation["image_width"])))
        return float(grid[row, col])
    distances = []
    for line in annotation.get("roads", []):
        if len(line) >= 2:
            distances.extend(point_segment_distance(point, a, b)
                             for a, b in zip(line, line[1:]))
    for polygon in annotation.get("buildings", []):
        if len(polygon) >= 3:
            if inside_polygon(point, polygon):
                distances.append(0.0)
            else:
                distances.extend(point_segment_distance(point, a, b)
                                 for a, b in zip(polygon, polygon[1:] + polygon[:1]))
    if not distances:
        raise ValueError("Each image needs at least one road or building")
    return min(distances)


def apply_factor(predictions, spatial, width_height, *, weight=0.75, scale=250.0,
                 mode="weighted", prior=0.5):
    if not 0 <= weight <= 1 or scale <= 0:
        raise ValueError("Invalid factor parameters")
    output = []
    for pred in predictions:
        image_id = str(pred["image_id"])
        width, height = width_height[image_id]
        annotation = spatial[image_id]
        # scale denotes the expected distance in pixels at the original image
        # resolution. Normalization by image diagonal makes mixed sizes comparable.
        length = math.hypot(width, height)
        factor_scores = [max(1e-3, math.exp(-distance_to_context(b, annotation) /
                                            (scale * length / 5000.0)))
                         for b in pred["boxes"]]
        if mode == "weighted":
            scores = [weight * p + (1 - weight) * f
                      for p, f in zip(pred["scores"], factor_scores)]
        elif mode == "product":
            if not 0 < prior < 1:
                raise ValueError("The product prior must be strictly between zero and one")
            scores = []
            for p, f in zip(pred["scores"], factor_scores):
                p = min(1 - 1e-3, max(1e-3, p))
                f = min(1 - 1e-3, max(1e-3, f))
                positive = p * f / prior
                negative = (1 - p) * (1 - f) / (1 - prior)
                scores.append(positive / (positive + negative))
        else:
            raise ValueError(mode)
        output.append({**pred, "scores": scores})
    return output
