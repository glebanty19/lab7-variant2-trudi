"""Train and export a one-stage RetinaNet to complement LR6's Faster R-CNN.

No test data are read while training or selecting the checkpoint.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.models.detection import retinanet_resnet50_fpn

from data import DEFAULT_DATA, LAB6_ROOT, TrudiDataset, collate, truths

DEFAULT_SOURCE = LAB6_ROOT / "lab4" / "runs" / "trudi_lr4_scale_aug" / "best.pt"


def build_model(source: Path | None = None, checkpoint: Path | None = None):
    model = retinanet_resnet50_fpn(weights=None, weights_backbone=None,
                                   num_classes=2, min_size=640, max_size=1024,
                                   detections_per_img=250, score_thresh=0.01)
    transferred = 0
    if source is not None:
        source_state = torch.load(source, map_location="cpu", weights_only=False)["model"]
        target_state = model.state_dict()
        shared = {k: v for k, v in source_state.items()
                  if k.startswith("backbone.") and k in target_state
                  and target_state[k].shape == v.shape}
        model.load_state_dict(shared, strict=False)
        transferred = len(shared)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
    return model, transferred


@torch.inference_mode()
def predict(model, dataset, device):
    model.eval()
    output = []
    for i in range(len(dataset)):
        image, target, (sx, sy) = dataset[i]
        pred = model([image.to(device)])[0]
        keep = pred["labels"] == 1
        boxes = pred["boxes"][keep].cpu().numpy()
        if len(boxes):
            boxes[:, [0, 2]] /= sx
            boxes[:, [1, 3]] /= sy
        scores = pred["scores"][keep].cpu().tolist()
        output.append({"image_id": str(int(target["image_id"].item())),
                       "boxes": boxes.tolist(), "scores": scores,
                       "labels": [1] * len(scores)})
        if (i + 1) % 25 == 0:
            print(json.dumps({"predicted": i + 1, "split_size": len(dataset)}), flush=True)
    return output


def save_predictions(path: Path, predictions, gt, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump({"predictions": predictions, "truths": gt, "metadata": meta}, stream)


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = TrudiDataset(args.data, "train", training=True, max_side=args.max_side, seed=args.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=True, num_workers=0,
                                         collate_fn=collate, pin_memory=device.type == "cuda")
    model, transferred = build_model(source=args.source if args.resume is None else None,
                                    checkpoint=args.resume)
    if args.resume is None and transferred < 100:
        raise RuntimeError(f"Only {transferred} backbone tensors transferred")
    model.to(device)
    if args.head_only:
        for name, param in model.named_parameters():
            if name.startswith("backbone."):
                param.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=1e-4)
    args.output.mkdir(parents=True, exist_ok=True)
    history = []
    best_ap = -1.0
    from metrics import average_precision, mean_ap
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        start = time.perf_counter()
        for index, (images, targets, _) in enumerate(loader, 1):
            images = [image.to(device, non_blocking=True) for image in images]
            targets = [{k: v.to(device, non_blocking=True) for k, v in target.items()}
                       for target in targets]
            loss = sum(model(images, targets).values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}, batch {index}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if index % 50 == 0:
                print(json.dumps({"epoch": epoch, "batch": index,
                                  "loss": float(np.mean(losses[-50:]))}), flush=True)
        val_ds = TrudiDataset(args.data, "val", max_side=args.max_side)
        val_preds = predict(model, val_ds, device)
        val_truths = truths(args.data, "val")
        ap50 = average_precision(val_preds, val_truths, 0.5)
        map_ = mean_ap(val_preds, val_truths)
        row = {"epoch": epoch, "loss": float(np.mean(losses)),
               "val_AP50": ap50, "val_mAP50_95": map_,
               "elapsed_seconds": time.perf_counter() - start}
        print(json.dumps(row), flush=True)
        history.append(row)
        state = {"model": {k: v.cpu() for k, v in model.state_dict().items()},
                 "epoch": epoch, "seed": args.seed, "source": str(args.source),
                 "max_side": args.max_side, "head_only": args.head_only,
                 "architecture": "torchvision RetinaNet ResNet50 FPN"}
        torch.save(state, args.output / "last.pt")
        if map_ > best_ap:
            best_ap = map_
            torch.save(state, args.output / "best.pt")
            save_predictions(args.output / "val_predictions.json.gz", val_preds,
                             val_truths, {"checkpoint": "best.pt", "split": "val"})
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def evaluate(args):
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = build_model(checkpoint=args.checkpoint)
    model.score_thresh = args.score_thresh
    model.detections_per_img = args.max_detections
    model.to(device)
    ds = TrudiDataset(args.data, args.split, max_side=args.max_side)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    preds = predict(model, ds, device)
    gt = truths(args.data, args.split)
    from metrics import average_precision, mean_ap
    result = {"split": args.split, "AP50": average_precision(preds, gt, .5),
              "mAP50_95": mean_ap(preds, gt), "seconds": time.perf_counter() - start,
              "images": len(ds), "checkpoint": str(args.checkpoint),
              "score_thresh": args.score_thresh, "max_detections": args.max_detections}
    if device.type == "cuda":
        result["peak_gpu_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
    save_predictions(args.output, preds, gt, result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--data", type=Path, default=DEFAULT_DATA)
    tr.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    tr.add_argument("--resume", type=Path, default=None,
                    help="Start a new run from an existing RetinaNet checkpoint")
    tr.add_argument("--output", type=Path, default=Path("runs/retinanet"))
    tr.add_argument("--epochs", type=int, default=2)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--lr", type=float, default=2e-4)
    tr.add_argument("--max-side", type=int, default=1024)
    tr.add_argument("--threads", type=int, default=4)
    tr.add_argument("--head-only", action="store_true")
    tr.set_defaults(func=train)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ev.add_argument("--checkpoint", type=Path, required=True)
    ev.add_argument("--output", type=Path, required=True)
    ev.add_argument("--split", choices=("val", "test"), required=True)
    ev.add_argument("--max-side", type=int, default=1024)
    ev.add_argument("--threads", type=int, default=4)
    ev.add_argument("--score-thresh", type=float, default=0.01)
    ev.add_argument("--max-detections", type=int, default=250)
    ev.set_defaults(func=evaluate)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
