"""Offline, single-class bounding-box evaluation. No images or model required."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

Box = tuple[float, float, float, float]


def rectangle(raw: object) -> Box:
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError("expected [x1, y1, x2, y2]")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in raw):
        raise ValueError("box coordinates must be finite numbers")
    x1, y1, x2, y2 = raw
    if min(x1, y1) < 0 or x2 <= x1 or y2 <= y1:
        raise ValueError("box must be nonnegative and have positive area")
    return x1, y1, x2, y2


def load(path: Path, *, scored: bool) -> dict:
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("record must be an object")
                frame = item.get("image_id")
                if not isinstance(frame, str) or not frame.strip() or frame in rows:
                    raise ValueError("image_id must be a unique nonempty string")
                boxes = item.get("boxes")
                if not isinstance(boxes, list):
                    raise ValueError("boxes must be a list (empty is allowed)")
                if not scored:
                    rows[frame] = [rectangle(box) for box in boxes]
                    continue
                detections = []
                for det in boxes:
                    if not isinstance(det, dict):
                        raise ValueError("prediction must contain bbox and score")
                    score = det.get("score")
                    if type(score) not in (int, float) or not 0 <= score <= 1:
                        raise ValueError("score must be a number in [0,1]")
                    detections.append((rectangle(det.get("bbox")), score))
                rows[frame] = detections
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    return rows


def iou(a: Box, b: Box) -> float:
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union


def metrics(tp: int, fp: int, fn: int) -> dict:
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }


def evaluate(truth: dict, predictions: dict, thresholds: list[float], match_iou: float) -> dict:
    if not truth:
        raise ValueError("ground truth contains no images")
    if truth.keys() != predictions.keys():
        missing = sorted(truth.keys() - predictions.keys())
        unknown = sorted(predictions.keys() - truth.keys())
        raise ValueError(
            f"image IDs differ: {len(missing)} missing {missing[:3]!r}; "
            f"{len(unknown)} unknown {unknown[:3]!r}"
        )
    if not math.isfinite(match_iou) or not 0 < match_iou <= 1:
        raise ValueError("IoU threshold must be in (0,1]")
    if not thresholds or any(not 0 <= score <= 1 for score in thresholds):
        raise ValueError("score thresholds must be in [0,1]")

    # Lower-scoring detections never change earlier matches, so compute once.
    matched = {}
    for frame, boxes in truth.items():
        remaining = set(range(len(boxes)))
        results = []
        for box, score in sorted(predictions[frame], key=lambda d: -d[1]):
            best = max(sorted(remaining), key=lambda j: iou(box, boxes[j]), default=None)
            hit = best is not None and iou(box, boxes[best]) >= match_iou
            if hit:
                remaining.remove(best)
            results.append((score, hit))
        matched[frame] = results

    summaries, frames = [], []
    for cutoff in sorted(set(thresholds)):
        counts: Counter = Counter()
        for frame in sorted(truth):
            selected = [hit for score, hit in matched[frame] if score >= cutoff]
            tp = sum(selected)
            fp, fn = len(selected) - tp, len(truth[frame]) - tp
            counts.update(tp=tp, fp=fp, fn=fn)
            frames.append({"threshold": cutoff, "image_id": frame, "tp": tp, "fp": fp, "fn": fn})
        summaries.append({"threshold": cutoff, **metrics(counts["tp"], counts["fp"], counts["fn"])})
    return {
        "images": len(truth), "ground_truth_boxes": sum(map(len, truth.values())),
        "iou_threshold": match_iou, "thresholds": summaries, "frames": frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    try:
        report = evaluate(
            load(options.ground_truth, scored=False), load(options.predictions, scored=True),
            options.thresholds, options.iou,
        )
        options.output.mkdir(parents=True, exist_ok=True)
        frames = report.pop("frames")
        (options.output / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        with (options.output / "per_image.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["threshold", "image_id", "tp", "fp", "fn"])
            writer.writeheader()
            # Preserve IDs in JSONL inputs, but neutralize spreadsheet formula prefixes in CSV.
            for row in frames:
                image_id = row["image_id"]
                if image_id.lstrip().startswith(("=", "+", "-", "@")) or image_id.startswith(("\t", "\r", "\n")):
                    row = {**row, "image_id": "'" + image_id}
                writer.writerow(row)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
