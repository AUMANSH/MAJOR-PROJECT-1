"""Generate offline ground truth and a classical baseline from Penn-Fudan."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path, help="Extracted PennFudanPed directory")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    images = sorted((args.dataset / "PNGImages").glob("*.png"))
    if not images:
        cli.error("no PNG images found under PNGImages")
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    args.output.mkdir(parents=True, exist_ok=True)
    # A palette mask must remain indexed; converting its colors to grayscale loses IDs.
    from PIL import Image

    truths, predictions = [], []
    for image_path in images:
        image = cv2.imread(str(image_path))
        with Image.open(args.dataset / "PedMasks" / f"{image_path.stem}_mask.png") as mask_file:
            mask = np.asarray(mask_file)
        if image is None or mask.ndim != 2 or mask.shape != image.shape[:2]:
            cli.error(f"image/mask unreadable or dimension mismatch: {image_path.name}")
        boxes = []
        for idx in np.unique(mask):
            if idx == 0:
                continue
            ys, xs = np.where(mask == idx)
            boxes.append([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
        rects, margins = hog.detectMultiScale(
            image, hitThreshold=-0.75, winStride=(8, 8), padding=(8, 8), scale=1.05
        )
        guesses = [{
            "bbox": [int(x), int(y), int(x + w), int(y + h)],
            # Monotonic transformation for the evaluator, not a calibrated probability.
            "score": 1 / (1 + math.exp(-float(margin))),
        } for (x, y, w, h), margin in zip(rects, margins)]
        truths.append({"image_id": image_path.stem, "boxes": boxes})
        predictions.append({"image_id": image_path.stem, "boxes": guesses})
    for name, rows in (("truth.jsonl", truths), ("predictions.jsonl", predictions)):
        (args.output / name).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
