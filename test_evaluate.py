import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evaluate import evaluate, iou, load, rectangle

A = (0, 0, 10, 10)
B = (20, 20, 30, 30)


class EvaluatorTests(unittest.TestCase):
    def test_iou_uses_intersection_over_union(self):
        self.assertEqual(iou(A, A), 1)
        self.assertEqual(iou(A, B), 0)
        self.assertAlmostEqual(iou(A, (5, 0, 15, 10)), 1 / 3)

    def test_one_to_one_and_thresholds(self):
        report = evaluate(
            {"frame": [A, B], "empty": []},
            {"frame": [(A, .9), (A, .8), (B, .4)], "empty": [(A, .7)]},
            [.4, .85], .5,
        )
        lower, higher = report["thresholds"]
        self.assertEqual((lower["tp"], lower["fp"], lower["fn"]), (2, 2, 0))
        self.assertEqual((higher["tp"], higher["fp"], higher["fn"]), (1, 0, 1))

    def test_score_ties_are_stable(self):
        report = evaluate({"frame": [A]}, {"frame": [(A, .5), (A, .5)]}, [.5], 1)
        result = report["thresholds"][0]
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))

    def test_no_predictions(self):
        result = evaluate({"frame": [A]}, {"frame": []}, [.5], .5)["thresholds"][0]
        self.assertIsNone(result["precision"])
        self.assertEqual(result["recall"], 0)

    def test_missing_and_unknown_images(self):
        with self.assertRaisesRegex(ValueError, "1 missing.*1 unknown"):
            evaluate({"a": []}, {"b": []}, [.5], .5)

    def test_bad_coordinates(self):
        for box in ([0, 0, 0, 10], [0, 0, float("inf"), 1], [True, 0, 10, 10]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                rectangle(box)

    def test_duplicate_ids_and_out_of_range_score(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "records.jsonl"
            path.write_text('{"image_id":"a","boxes":[]}\n' * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "records.jsonl:2"):
                load(path, scored=False)
            path.write_text(
                '{"image_id":"a","boxes":[{"bbox":[0,0,1,1],"score":2}]}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "score must be"):
                load(path, scored=True)

    def test_command_line_reports_counts_and_protects_csv_id(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            key = "=formula"
            for name, boxes in (("truth", [A]), ("pred", [{"bbox": A, "score": .9}])):
                (base / name).write_text(
                    json.dumps({"image_id": key, "boxes": boxes}) + "\n", encoding="utf-8"
                )
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("evaluate.py")),
                 str(base / "truth"), str(base / "pred"), "--output", str(base / "results")],
                check=True,
            )
            summary = json.loads((base / "results" / "summary.json").read_text())
            self.assertEqual(summary["thresholds"][0]["precision"], 1)
            with (base / "results" / "per_image.csv").open(newline="", encoding="utf-8") as csv_file:
                self.assertEqual(next(csv.DictReader(csv_file))["image_id"], "'" + key)


if __name__ == "__main__":
    unittest.main()
