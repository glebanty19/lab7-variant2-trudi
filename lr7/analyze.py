"""Validation-selected WBF, stacking, optional spatial factor, and test audit."""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2

from data import DEFAULT_DATA, LAB6_ROOT, records
from fusion import apply_stacker, fuse_dataset, train_stacker, union_nms_dataset
from metrics import (IOU_LEVELS, ap_from_cache, best_f1_threshold, cache_matches,
                     iou, map_from_cache, paired_bootstrap, operating_point)
from spatial_factor import apply_factor, load_spatial

LR6_RUN = LAB6_ROOT / "lab4" / "runs" / "trudi_lr4_scale_aug"
LR6_NATIVE_RUN = LAB6_ROOT / "lab4" / "runs" / "trudi_lr4_continue_native"
DEFAULT_FAST_RCNN_VAL = LR6_RUN / "val" / "val_detections.json.gz"
DEFAULT_FAST_RCNN_TEST = LR6_RUN / "test_native" / "test_native_detections.json.gz"
DEFAULT_NATIVE_VAL = LR6_NATIVE_RUN / "val" / "val_detections.json.gz"
DEFAULT_NATIVE_TEST = LR6_NATIVE_RUN / "test_native" / "test_native_detections.json.gz"


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def save(path, predictions, truths, metadata):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump({"predictions": predictions, "truths": truths,
                   "metadata": metadata}, stream)


def validate_sets(a, b):
    if a["truths"] != b["truths"]:
        raise ValueError("Detector annotations disagree; check the TRUDI split")
    ids_a = [str(p["image_id"]) for p in a["predictions"]]
    ids_b = [str(p["image_id"]) for p in b["predictions"]]
    if ids_a != ids_b or set(ids_a) != set(a["truths"]):
        raise ValueError("Detector image ordering/IDs disagree")


def measurements(predictions, truths, threshold=None):
    ids, cache = cache_matches(predictions, truths)
    result = {"images": len(ids), "objects": sum(map(len, truths.values())),
              "detections": sum(len(p["scores"]) for p in predictions),
              "AP50": ap_from_cache(cache[0.5]), "mAP50_95": map_from_cache(cache)}
    if threshold is not None:
        result["threshold"] = float(threshold)
        result["operating_point"] = operating_point(cache[0.5], threshold)
    return result, cache


def hit_flags(predictions, truths, threshold):
    by_id = {str(p["image_id"]): p for p in predictions}
    result = {}
    for iid, gt in truths.items():
        flags = [False] * len(gt)
        pred = by_id[iid]
        order = sorted(range(len(pred["scores"])), key=lambda i: pred["scores"][i], reverse=True)
        for index in order:
            if pred["scores"][index] < threshold or pred["labels"][index] != 1:
                continue
            overlap, gt_index = max(((iou(pred["boxes"][index], truth["box"]), j)
                                      for j, truth in enumerate(gt) if not flags[j]),
                                     default=(0.0, -1))
            if overlap >= 0.5:
                flags[gt_index] = True
        result[iid] = flags
    return result


def diversity(a, b):
    total = both = neither = a_only = b_only = 0
    for iid in a:
        if len(a[iid]) != len(b[iid]):
            raise ValueError("GT flag lengths differ")
        for ah, bh in zip(a[iid], b[iid]):
            total += 1
            if ah and bh: both += 1
            elif ah: a_only += 1
            elif bh: b_only += 1
            else: neither += 1
    return {"gt_count": total, "both_hit": both, "both_miss": neither,
            "first_only": a_only, "second_only": b_only,
            "disagreement_fraction": (a_only + b_only) / total if total else 0}


def subclass_recall(predictions, truths, threshold, data_root, split):
    _, images, annotations = records(data_root, split)
    # TRUDI's positive category IDs differ between split files, so use names.
    coco = json.loads((Path(data_root) / split / "annotations.json").read_text(encoding="utf-8"))
    names = {entry["id"]: entry["name"] for entry in coco["categories"]}
    flags = hit_flags(predictions, truths, threshold)
    counts = {"container": [0, 0], "tank_container": [0, 0]}
    for rec in images:
        iid = str(rec["id"])
        positives = annotations.get(rec["id"], [])
        if len(flags[iid]) != len(positives):
            raise ValueError("Subclass annotations do not align with truths")
        for found, ann in zip(flags[iid], positives):
            label = names[ann["category_id"]]
            counts[label][0] += int(found)
            counts[label][1] += 1
    return {name: {"matched": hit, "support": support,
                   "recall": hit / support if support else None}
            for name, (hit, support) in counts.items()}


def mcnemar_image_presence(a, b, truths, threshold_a, threshold_b):
    """Paired correctness for the image-level container-presence decision."""
    by_a = {str(pred["image_id"]): pred for pred in a}
    by_b = {str(pred["image_id"]): pred for pred in b}
    pairs = []
    for iid, gt in truths.items():
        actual = bool(gt)
        predicted_a = any(score >= threshold_a for score in by_a[iid]["scores"])
        predicted_b = any(score >= threshold_b for score in by_b[iid]["scores"])
        pairs.append((predicted_a == actual, predicted_b == actual))
    ab = sum(int(x and not y) for x, y in pairs)
    ba = sum(int(y and not x) for x, y in pairs)
    discordant = ab + ba
    chi_stat = max(0, abs(ab - ba) - 1) ** 2 / discordant if discordant else 0.0
    return {"endpoint": "correct image-level container presence classification",
            "images": len(pairs), "combined_only": ab, "baseline_only": ba,
            "chi_square_continuity": chi_stat,
            "p_chi_square": float(chi2.sf(chi_stat, 1)) if discordant else 1.0,
            "p_exact": float(binomtest(min(ab, ba), discordant, 0.5).pvalue)
            if discordant else 1.0}


def sizes(data_root, split):
    _, images, _ = records(data_root, split)
    return {str(x["id"]): (x["width"], x["height"]) for x in images}


def best_spatial(val_preds, val_truths, val_spatial, val_sizes):
    best = None
    trials = []
    for scale in (100, 250, 500):
        for mode, weight in [("product", 1.0)] + [
            ("weighted", w) for w in (0.0, .25, .5, .75, .9, 1.0)
        ]:
            preds = apply_factor(val_preds, val_spatial, val_sizes,
                                 scale=scale, mode=mode, weight=weight)
            score = measurements(preds, val_truths)[0]["mAP50_95"]
            row = {"mode": mode, "weight": weight, "scale": scale,
                   "val_mAP50_95": score}
            trials.append(row)
            if best is None or score > best["val_mAP50_95"]:
                best = row
    return best, trials


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast-val", type=Path, default=DEFAULT_FAST_RCNN_VAL)
    parser.add_argument("--fast-test", type=Path, default=DEFAULT_FAST_RCNN_TEST)
    parser.add_argument("--native-val", type=Path, default=DEFAULT_NATIVE_VAL)
    parser.add_argument("--native-test", type=Path, default=DEFAULT_NATIVE_TEST)
    parser.add_argument("--retina-val", type=Path, default=Path("runs/retinanet/val_predictions.json.gz"))
    parser.add_argument("--retina-test", type=Path, default=Path("runs/retinanet/test_predictions.json.gz"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--spatial", type=Path, default=None)
    parser.add_argument("--spatial-kind", choices=("road", "building", "road_or_building"),
                        default="road")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--faster-cost", type=Path, default=Path("results/faster_rcnn_cost.json"))
    parser.add_argument("--native-cost", type=Path, default=Path("results/faster_native_cost.json"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fast_val, fast_test = load(args.fast_val), load(args.fast_test)
    native_val, native_test = load(args.native_val), load(args.native_test)
    retina_val, retina_test = load(args.retina_val), load(args.retina_test)
    validate_sets(fast_val, native_val)
    validate_sets(fast_test, native_test)
    validate_sets(fast_val, retina_val)
    validate_sets(fast_test, retina_test)
    val_truths, test_truths = fast_val["truths"], fast_test["truths"]
    val_parts = [fast_val["predictions"], native_val["predictions"], retina_val["predictions"]]
    test_parts = [fast_test["predictions"], native_test["predictions"], retina_test["predictions"]]

    candidates = []
    weight_grid = [(.5, .45, .05), (.45, .45, .1), (.4, .4, .2),
                   (.35, .35, .3), (.6, .3, .1), (.3, .6, .1),
                   (.7, .2, .1), (.2, .7, .1)]
    for weights in weight_grid:
        for match_iou in (.5, .6):
            fused, _ = fuse_dataset(val_parts, weights, match_iou=match_iou)
            metrics, _ = measurements(fused, val_truths)
            row = {"weights": list(weights), "match_iou": match_iou,
                   "val_mAP50_95": metrics["mAP50_95"], "val_AP50": metrics["AP50"]}
            candidates.append(row)
            print(json.dumps({"WBF_validation": row}), flush=True)
    chosen = max(candidates, key=lambda x: x["val_mAP50_95"])
    kwargs = {"match_iou": chosen["match_iou"]}
    weights = chosen["weights"]
    val_wbf, val_features = fuse_dataset(val_parts, weights, **kwargs)
    start = time.perf_counter()
    test_wbf, test_features = fuse_dataset(test_parts, weights, **kwargs)
    fusion_seconds = time.perf_counter() - start
    two_candidates = []
    for native_weight in (.2, .35, .5, .65, .8):
        for match_iou in (.5, .6):
            fused, _ = fuse_dataset(val_parts[:2], (1-native_weight, native_weight),
                                    match_iou=match_iou)
            score = measurements(fused, val_truths)[0]["mAP50_95"]
            two_candidates.append({"native_weight": native_weight,
                                   "match_iou": match_iou, "val_mAP50_95": score})
    chosen_two = max(two_candidates, key=lambda x: x["val_mAP50_95"])
    two_weights = (1-chosen_two["native_weight"], chosen_two["native_weight"])
    val_two, _ = fuse_dataset(val_parts[:2], two_weights,
                              match_iou=chosen_two["match_iou"])
    test_two, _ = fuse_dataset(test_parts[:2], two_weights,
                               match_iou=chosen_two["match_iou"])
    val_union = union_nms_dataset(val_parts)
    test_union = union_nms_dataset(test_parts)
    stacker, stack_info = train_stacker(val_wbf, val_features, val_truths)
    test_stack = apply_stacker(stacker, test_wbf, test_features)
    val_stack = apply_stacker(stacker, val_wbf, val_features)

    val_config = {"faster_rcnn": val_parts[0], "faster_native": val_parts[1],
                  "retinanet": val_parts[2], "wbf_two_faster": val_two,
                  "union_nms": val_union, "wbf": val_wbf,
                  "stacking_in_sample": val_stack}
    test_config = {"faster_rcnn": test_parts[0], "faster_native": test_parts[1],
                   "retinanet": test_parts[2], "wbf_two_faster": test_two,
                   "union_nms": test_union, "wbf": test_wbf,
                   "stacking": test_stack}
    spatial_info = {"status": "unavailable: no independent road/building annotations"}
    if args.spatial is not None:
        val_spatial = load_spatial(args.spatial, "val", val_truths,
                                   kind=args.spatial_kind)
        test_spatial = load_spatial(args.spatial, "test", test_truths,
                                    kind=args.spatial_kind)
        chosen_factor, trials = best_spatial(val_wbf, val_truths, val_spatial,
                                             sizes(args.data, "val"))
        config = {k: chosen_factor[k] for k in ("mode", "weight", "scale")}
        val_config["wbf_plus_factor"] = apply_factor(val_wbf, val_spatial,
                                                     sizes(args.data, "val"), **config)
        test_config["wbf_plus_factor"] = apply_factor(test_wbf, test_spatial,
                                                       sizes(args.data, "test"), **config)
        for name, val_pred, test_pred in [
            ("faster_plus_factor", val_parts[0], test_parts[0]),
            ("retina_plus_factor", val_parts[2], test_parts[2]),
        ]:
            val_config[name] = apply_factor(val_pred, val_spatial,
                                            sizes(args.data, "val"), **config)
            test_config[name] = apply_factor(test_pred, test_spatial,
                                             sizes(args.data, "test"), **config)
        # Also evaluate the second equation, even when its validation metric
        # does not win the overall factor configuration.
        for mode in ("weighted", "product"):
            mode_best = max((x for x in trials if x["mode"] == mode),
                            key=lambda x: x["val_mAP50_95"])
            params = {k: mode_best[k] for k in ("mode", "weight", "scale")}
            name = "factor_" + mode
            val_config[name] = apply_factor(val_wbf, val_spatial,
                                            sizes(args.data, "val"), **params)
            test_config[name] = apply_factor(test_wbf, test_spatial,
                                             sizes(args.data, "test"), **params)
        source = {"type": "manual polygons and polylines"}
        if args.spatial.suffix.lower() == ".npz":
            with np.load(args.spatial, allow_pickle=False) as masks:
                source = {"type": "RGB semantic segmentation proxy",
                          "model": str(masks["model"].item()),
                          "revision": str(masks["revision"].item()),
                          "class": args.spatial_kind,
                          "mask_height": int(masks["road_masks"].shape[1]),
                          "mask_width": int(masks["road_masks"].shape[2])}
                if "elapsed_seconds" in masks.files:
                    source["elapsed_seconds"] = float(masks["elapsed_seconds"].item())
                    source["peak_gpu_allocated_mib"] = float(
                        masks["peak_gpu_allocated_mib"].item())
        spatial_info = {"status": "evaluated", "file": str(args.spatial),
                        "source": source,
                        "coverage_val": sum(x.get("visible_pixels", 1) > 0
                                            for x in val_spatial.values()),
                        "coverage_test": sum(x.get("visible_pixels", 1) > 0
                                             for x in test_spatial.values()),
                        "selected": chosen_factor, "validation_trials": trials}

    val_results = {}
    thresholds = {}
    for name, preds in val_config.items():
        result, cache = measurements(preds, val_truths)
        # In-sample stacking is descriptive only, never used to select a
        # configuration or claim an unbiased validation estimate.
        threshold, point = best_f1_threshold(cache[0.5])
        val_results[name] = {**result, "best_f1_threshold": threshold,
                             "operating_point": point}
        thresholds[name] = threshold

    test_results, test_caches = {}, {}
    for name, preds in test_config.items():
        threshold_name = "stacking_in_sample" if name == "stacking" else name
        result, cache = measurements(preds, test_truths, thresholds[threshold_name])
        result["subclass_recall_at_threshold"] = subclass_recall(
            preds, test_truths, thresholds[threshold_name], args.data, "test")
        test_results[name] = result
        test_caches[name] = cache
        save(args.output / f"{name}_test_predictions.json.gz", preds, test_truths,
             {"configuration": name, "validation_threshold": thresholds[threshold_name]})
    val_a = hit_flags(val_parts[0], val_truths, thresholds["faster_rcnn"])
    val_native = hit_flags(val_parts[1], val_truths, thresholds["faster_native"])
    val_b = hit_flags(val_parts[2], val_truths, thresholds["retinanet"])
    test_base = hit_flags(test_parts[0], test_truths, thresholds["faster_rcnn"])
    # The best combined configuration is selected only by unbiased validation
    # scores. Stacking is excluded because its validation score is in-sample.
    eligible = [name for name in val_results if name not in
                ("stacking_in_sample", "faster_rcnn", "faster_native", "retinanet")]
    best = max(eligible, key=lambda name: val_results[name]["mAP50_95"])
    overall = max((name for name in val_results if name != "stacking_in_sample"),
                  key=lambda name: val_results[name]["mAP50_95"])
    comparison = {"configuration": best,
                  "paired_bootstrap_mAP50_95": paired_bootstrap(test_caches[best],
                                                                test_caches["faster_rcnn"],
                                                                args.bootstrap),
                  "mcnemar": mcnemar_image_presence(
                      test_config[best], test_parts[0], test_truths,
                      thresholds[best], thresholds["faster_rcnn"])}
    faster_cost = json.loads(args.faster_cost.read_text(encoding="utf-8")) if args.faster_cost.exists() else {}
    native_cost = json.loads(args.native_cost.read_text(encoding="utf-8")) if args.native_cost.exists() else {}
    report = {"protocol": {"data": str(args.data), "split": "TRUDI official train/val/test",
                           "target": "container + tank_container; trailer excluded",
                           "faster_rcnn_checkpoint": str(LR6_RUN / "best.pt"),
                           "faster_native_checkpoint": str(LR6_NATIVE_RUN / "best.pt"),
                           "retinanet_checkpoint": retina_test.get("metadata", {}).get("checkpoint"),
                           "selection": "WBF and factor hyperparameters selected on val mAP50_95; test once",
                           "bootstrap_unit": "image", "confidence_selection": "val F1 at IoU 0.5"},
              "wbf_selection": chosen, "wbf_validation_grid": candidates,
              "two_faster_selection": chosen_two,
              "two_faster_validation_grid": two_candidates,
              "stacking": stack_info, "spatial_factor": spatial_info,
              "validation": val_results, "test": test_results,
              "diversity_validation": diversity(val_a, val_b),
              "diversity_validation_pairwise": {
                  "scale_aug_vs_native": diversity(val_a, val_native),
                  "scale_aug_vs_retinanet": diversity(val_a, val_b),
                  "native_vs_retinanet": diversity(val_native, val_b)},
              "diversity_test": diversity(test_base, hit_flags(test_parts[2], test_truths,
                                                               thresholds["retinanet"])),
              "comparison_with_lr6_baseline": comparison,
              "best_overall_by_validation": overall,
              "cost": {"wbf_test_seconds": fusion_seconds,
                       "retinanet_inference_seconds": retina_test.get("metadata", {}).get("seconds"),
                       "retinanet_peak_gpu_allocated_mb": retina_test.get("metadata", {}).get("peak_gpu_allocated_mb"),
                       "retinanet_checkpoint_mb": args.retina_test.parent.joinpath("best.pt").stat().st_size / 2**20
                       if args.retina_test.parent.joinpath("best.pt").exists() else None,
                       "faster_rcnn_checkpoint_mb": LR6_RUN.joinpath("best.pt").stat().st_size / 2**20,
                       "faster_rcnn_inference_seconds": faster_cost.get("test_seconds_including_metric"),
                       "faster_rcnn_peak_gpu_allocated_mb": faster_cost.get("peak_gpu_allocated_mb"),
                       "faster_native_checkpoint_mb": LR6_NATIVE_RUN.joinpath("best.pt").stat().st_size / 2**20,
                       "faster_native_inference_seconds": native_cost.get("test_seconds_including_metric"),
                       "faster_native_peak_gpu_allocated_mb": native_cost.get("peak_gpu_allocated_mb")}}
    (args.output / "analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                  encoding="utf-8")
    print(json.dumps({"selected": best, "test": test_results,
                      "comparison": comparison}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
