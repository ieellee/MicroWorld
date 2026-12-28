import json
import tempfile
import unittest
from pathlib import Path

from score_predictions import score


class TestScoring(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.gold = Path(tmp.name) / "gold.jsonl"
        self.pred = Path(tmp.name) / "pred.jsonl"

    def evaluate(self, tasks, values, benchmark="microvqa", subset=True):
        rows = [{"id": str(i), "task": task, "answer": 1} for i, task in enumerate(tasks)]
        preds = [{"id": str(i), "run_id": "r", "prediction": value} for i, value in enumerate(values)]
        self.gold.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.pred.write_text("".join(json.dumps(row) + "\n" for row in reversed(preds)), encoding="utf-8")
        return score(benchmark, "r", self.gold, self.pred, subset=subset)

    def test_weighted_microbench(self):
        tasks = ["Modality"] * 3 + ["sub_modality", "Domain", "Sub-domain", "Stain", "Classification"]
        result = self.evaluate(tasks, [1, 0, 0, 0, 0, "1", 0, "1"], "microbench", False)
        self.assertEqual(result["coarse"], {"correct": 2, "n": 7, "failed": 0, "accuracy_pct": 200/7})
        self.assertEqual(result["overall"]["accuracy_pct"], 300/8)
        self.assertEqual(result["tasks"]["Modality"]["accuracy_pct"], 100/3)

    def test_full_vqa_and_split_guard(self):
        tasks = ["hypothesis_generation"] * 420 + ["Perception"] * 392 + ["Experiment Proposal"] * 230
        result = self.evaluate(tasks, ["1"] * 400 + [2] * 642, subset=False)
        self.assertEqual(result["overall"]["accuracy_pct"], 40000/1042)
        self.assertEqual(result["tasks"]["Perception"]["correct"], 0)
        with self.assertRaisesRegex(ValueError, "task counts"):
            self.evaluate(tasks[:-1], ["1"] * 1041, subset=False)

    def test_failed_predictions_stay_in_denominator(self):
        result = self.evaluate(["Perception"] * 4, [" 1 ", None, "  ", 2])
        self.assertEqual(result["overall"], {"n": 4, "failed": 2, "correct": 1, "accuracy_pct": 25})
        self.pred.write_text(self.pred.read_text().replace('"prediction": " 1 "', '"prediction": 1, "status": "failed"'))
        result = score("microvqa", "r", self.gold, self.pred, subset=True)
        self.assertEqual(result["overall"]["failed"], 3)
        self.assertEqual(result["overall"]["correct"], 0)

    def test_reject_invalid_records(self):
        self.evaluate(["Perception", "Perception"], [1, 2])
        original = self.pred.read_text()
        for bad in (original + original, original.splitlines()[0],
                    original.replace('"0"', '"2"'), original.replace('"r"', '"r2"', 1),
                    original.replace('"prediction"', '"other"', 1),
                    original.replace('"id": "0"', '"id": "9", "id": "0"'),
                    original.replace('"prediction": 1', '"prediction": true')):
            self.pred.write_text(bad)
            with self.assertRaises(ValueError):
                score("microvqa", "r", self.gold, self.pred, subset=True)
        self.pred.write_text(original)
        self.gold.write_text(self.gold.read_text() * 2)
        with self.assertRaisesRegex(ValueError, "duplicate id"):
            score("microvqa", "r", self.gold, self.pred, subset=True)

    def test_reject_unknown_categories_and_empty_files(self):
        with self.assertRaises(ValueError):
            self.evaluate(["Other"], [1])
        with self.assertRaisesRegex(ValueError, "empty"):
            self.evaluate([], [])


if __name__ == "__main__":
    unittest.main()
