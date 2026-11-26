"""TRUDI aerial COCO split shared by the LR7 detectors."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

LAB6_ROOT = Path(os.environ.get("LAB6_ROOT", str(Path(__file__).resolve().parents[2] / "lab6")))
DEFAULT_DATA = Path(os.environ.get("TRUDI_DATA_ROOT", str(LAB6_ROOT / "datasets" / "trudi" / "coco" / "aerial")))
POSITIVE_NAMES = {"container", "tank_container"}


def records(data_root: Path, split: str):
    folder = Path(data_root) / split
    coco = json.loads((folder / "annotations.json").read_text(encoding="utf-8"))
    names = {item["id"]: item["name"] for item in coco["categories"]}
    annotations = {}
    for ann in coco["annotations"]:
        if names[ann["category_id"]] in POSITIVE_NAMES:
            annotations.setdefault(ann["image_id"], []).append(ann)
    return folder, coco["images"], annotations


def truths(data_root: Path, split: str):
    _, images, annotations = records(data_root, split)
    return {
        str(rec["id"]): [
            {"box": [a["bbox"][0], a["bbox"][1],
                     a["bbox"][0] + a["bbox"][2],
                     a["bbox"][1] + a["bbox"][3]], "label": 1}
            for a in annotations.get(rec["id"], [])
        ]
        for rec in images
    }


class TrudiDataset(torch.utils.data.Dataset):
    def __init__(self, data_root: Path, split: str, training: bool = False,
                 max_side: int = 1024, seed: int = 42):
        self.folder, self.images, self.annotations = records(data_root, split)
        self.training = training
        self.max_side = max_side
        self.seed = seed

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        rec = self.images[index]
        with Image.open(self.folder / rec["file_name"]) as source:
            image = source.convert("RGB")
        width, height = image.size
        ratio = min(1.0, self.max_side / max(width, height))
        if ratio < 1:
            image = image.resize((round(width * ratio), round(height * ratio)),
                                 Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.uint8)
        tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).float().div_(255)
        sx, sy = image.width / width, image.height / height
        boxes = []
        for ann in self.annotations.get(rec["id"], []):
            x, y, w, h = ann["bbox"]
            x0, y0 = max(0.0, x * sx), max(0.0, y * sy)
            x1, y1 = min(float(image.width), (x + w) * sx), min(float(image.height), (y + h) * sy)
            if x1 - x0 >= 1 and y1 - y0 >= 1:
                boxes.append([x0, y0, x1, y1])
        box_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.training and random.Random(self.seed + index + torch.initial_seed()).random() < 0.5:
            tensor = tensor.flip(-1)
            if len(box_tensor):
                left = box_tensor[:, 0].clone()
                box_tensor[:, 0] = image.width - box_tensor[:, 2]
                box_tensor[:, 2] = image.width - left
        target = {"boxes": box_tensor,
                  "labels": torch.ones(len(box_tensor), dtype=torch.int64),
                  "image_id": torch.tensor([rec["id"]], dtype=torch.int64)}
        return tensor, target, (sx, sy)


def collate(batch):
    return tuple(zip(*batch))
