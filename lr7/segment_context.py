"""Infer road/building masks for the spatial factor from TRUDI RGB frames.

The ADE20K segmenter is a separate pretrained model. Its masks are an image
derived proxy for roads/buildings, not independent GIS annotations. No TRUDI
container labels or test detections are used to produce the masks.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import DEFAULT_DATA, records

MODEL = "nvidia/segformer-b0-finetuned-ade-512-512"
REVISION = "489d5cd81a0b59fab9b7ea758d3548ebe99677da"


def generate(data_root: Path, output: Path, *, model_name=MODEL, revision=REVISION):
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    processor = AutoImageProcessor.from_pretrained(model_name, revision=revision,
                                                   use_fast=False)
    model = SegformerForSemanticSegmentation.from_pretrained(model_name,
                                                             revision=revision)
    label_to_id = {label: int(index) for index, label in model.config.id2label.items()}
    for label in ("road", "building"):
        if label not in label_to_id:
            raise ValueError(f"The context model has no {label!r} class")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    keys, widths, heights, road_masks, building_masks = [], [], [], [], []
    for split in ("val", "test"):
        folder, images, _ = records(data_root, split)
        for index, record in enumerate(images, 1):
            with Image.open(folder / record["file_name"]) as source:
                rgb = source.convert("RGB")
            inputs = processor(images=rgb, return_tensors="pt")
            with torch.inference_mode():
                labels = model(pixel_values=inputs["pixel_values"].to(device)).logits
                labels = labels.argmax(dim=1)[0].cpu().numpy()
            keys.append(f"{split}:{record['id']}")
            widths.append(record["width"])
            heights.append(record["height"])
            road_masks.append((labels == label_to_id["road"]).astype(np.uint8))
            building_masks.append((labels == label_to_id["building"]).astype(np.uint8))
            if index % 25 == 0 or index == len(images):
                print(f"{split}: {index}/{len(images)}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    elapsed = time.perf_counter() - start
    peak_mib = (torch.cuda.max_memory_allocated(device) / 2**20
                if device.type == "cuda" else 0.0)
    np.savez_compressed(output, keys=np.asarray(keys), widths=np.asarray(widths),
                        heights=np.asarray(heights), road_masks=np.stack(road_masks),
                        building_masks=np.stack(building_masks), model=np.asarray(model_name),
                        revision=np.asarray(revision), elapsed_seconds=np.asarray(elapsed),
                        peak_gpu_allocated_mib=np.asarray(peak_mib))
    print(json.dumps({"output": str(output), "images": len(keys),
                      "road_visible": sum(bool(x.any()) for x in road_masks),
                      "building_visible": sum(bool(x.any()) for x in building_masks),
                      "mask_size": list(road_masks[0].shape),
                      "elapsed_seconds": elapsed,
                      "peak_gpu_allocated_mib": peak_mib}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=Path("results/context_masks.npz"))
    args = parser.parse_args()
    generate(args.data, args.output)
