# Major Project 1 · Computer Vision Evaluation Lab

An academic computer vision project with an offline evaluation workflow. Score bounding-box predictions against annotations, measure the precision–recall trade-off, and find which images account for missed or extra detections.

- `evaluate.py` scores predictions from any detector that exports the JSONL format below. It needs only Python 3.10+.
- `penn_fudan_baseline.py` reproduces a classical OpenCV HOG baseline on public pedestrian images. A fresh evaluator run does not need a camera, image upload, cloud credentials, or model downloads.
- `Codeeee.ipynb` and the original report and slides preserve the original coursework. That notebook is experimental; the results below do not validate its models or real-time claims.

## Verified baseline: Penn–Fudan

This run used the 170 images and 423 instance-mask boxes in the [Penn–Fudan archive](https://www.cis.upenn.edu/~jshi/ped_html/). Ground-truth boxes are the tight bounds of each nonzero mask ID, including supplemental objects present in the masks. Different annotation versions or filtering choices may yield different counts.

| Score threshold | Precision | Recall | F1 | True positives | Extra detections | Misses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.40 | 28.3% | 55.1% | 37.4% | 233 | 589 | 190 |
| 0.60 | 46.9% | 38.8% | 42.4% | 164 | 186 | 259 |
| 0.80 | 58.2% | 16.8% | 26.1% | 71 | 51 | 352 |
| 0.90 | 67.5% | 6.4% | 11.7% | 27 | 13 | 396 |

At 0.90, the detector made fewer extra detections but missed 396 of 423 boxes. The HOG margin is mapped to [0,1] for comparison and is **not** a probability. These are dataset-specific baseline numbers, not production performance or validation of identity, intent, or security decisions. Nothing is trained or selected using these results; use a separate dataset for final evaluation if you tune on this one.

## Run on your data

```bash
python evaluate.py truth.jsonl predictions.jsonl --thresholds 0.4 0.6 0.8 0.9 --iou 0.5 --output reports
python -m unittest -v
```

Use one JSON record per image per file, with matching, unique IDs, even when there are no boxes. Use continuous pixel-edge coordinates `[x1, y1, x2, y2]`, with nonnegative coordinates and positive width and height.

Ground truth:
```json
{"image_id":"frame-001","boxes":[[12,30,44,96]]}
```

Predictions:
```json
{"image_id":"frame-001","boxes":[{"bbox":[13,30,45,94],"score":0.82}]}
```

The evaluator matches detections in descending score order, one-to-one within each image, using intersection-over-union. The cutoff is inclusive. It rejects missing image IDs rather than silently treating them as empty predictions. `summary.json` gives micro-averaged precision, recall and F1 by threshold; undefined values are `null`. `per_image.csv` gives the counts behind those metrics. Ground truth should include negatives for meaningful false-positive estimates; this baseline is primarily a positive-image benchmark. Use opaque image IDs when sharing reports.

## Reproduce the baseline

Download and extract `PennFudanPed.zip` from the dataset page above. Keep images and annotations local; they are not part of this repository.

```bash
python -m pip install -r requirements-baseline.txt
python penn_fudan_baseline.py /path/to/PennFudanPed scratch
python evaluate.py scratch/truth.jsonl scratch/predictions.jsonl --thresholds 0.4 0.6 0.8 0.9 --output reports
```
