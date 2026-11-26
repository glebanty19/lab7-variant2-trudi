"""Publish only the test predictions needed to inspect the LR7 result.

COCO ground truth, source images, checkpoints and local machine paths are not
included in the hand-in snapshot.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def export(results: Path, destination: Path):
    analysis = json.loads((results / "analysis.json").read_text(encoding="utf-8"))
    names = list(analysis["test"])
    aliases = {}
    spatial = analysis["spatial_factor"]
    if spatial["status"] == "evaluated":
        duplicate = "factor_" + spatial["selected"]["mode"]
        if duplicate in names and "wbf_plus_factor" in names:
            names.remove(duplicate)
            aliases[duplicate] = "wbf_plus_factor"
    destination.mkdir(parents=True, exist_ok=True)
    files = []
    for name in names:
        source = results / f"{name}_test_predictions.json.gz"
        with gzip.open(source, "rt", encoding="utf-8") as stream:
            original = json.load(stream)
        predictions = original["predictions"]
        if len(predictions) != 75 or len({str(p["image_id"]) for p in predictions}) != 75:
            raise ValueError(f"Unexpected test image count for {name}")
        output = destination / source.name
        payload = json.dumps({"configuration": name, "split": "TRUDI aerial test",
                              "predictions": predictions}, separators=(",", ":"))
        output.write_bytes(gzip.compress(payload.encode("utf-8"), mtime=0))
        files.append({"name": output.name, "images": len(predictions),
                      "sha256": hashlib.sha256(output.read_bytes()).hexdigest()})
    manifest = json.dumps({"format": "prediction-only JSON compressed with gzip",
                           "test_images": 75, "aliases": aliases, "files": files}, indent=2)
    (destination.parent / "manifest.json").write_bytes((manifest + "\n").encode("utf-8"))
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--destination", type=Path,
                        default=Path("submission/test_predictions"))
    args = parser.parse_args()
    print(json.dumps(export(args.results, args.destination), indent=2))
