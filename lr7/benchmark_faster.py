"""Measure the LR6 Faster R-CNN cost on the same TRUDI test split."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from data import LAB6_ROOT

import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

LAB6_CODE = LAB6_ROOT / "lab4"
DEFAULT_CKPT = LAB6_CODE / "runs" / "trudi_lr4_scale_aug" / "best.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--output", type=Path, default=Path("results/faster_rcnn_cost.json"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    sys.path.insert(0, str(LAB6_CODE))
    from trudi_lr6 import evaluate, make_model
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = make_model(torchvision, FastRCNNPredictor, resume=args.checkpoint,
                       min_size=ck.get("min_size", 640), max_size=ck.get("max_size", 1024))
    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result, _, _ = evaluate(model, "test", device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    cost = {"test_seconds_including_metric": elapsed,
            "test_images": result["images"], "checkpoint_mb": args.checkpoint.stat().st_size / 2**20,
            "AP50": result["AP50"], "mAP50_95": result["mAP50_95"],
            "peak_gpu_allocated_mb": torch.cuda.max_memory_allocated() / 2**20
            if device.type == "cuda" else None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cost, indent=2), encoding="utf-8")
    print(json.dumps(cost, indent=2))


if __name__ == "__main__":
    main()
