import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path

from sample_corpus import sample_corpus


class SamplingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "corpus.jsonl"
        self.rows = [{"uid": f"img_{i}", "meta": {"text": "显微图", "n": i}} for i in range(20)]
        self.write(self.rows)

    def write(self, rows):
        self.source.write_bytes(b"\r\n".join(json.dumps(r, ensure_ascii=False).encode() for r in rows))

    def draw(self, name, count=5, seed=10):
        return sample_corpus(self.source, self.root / name, pool="example-v1",
                             id_field="uid", seed=seed, count=count)

    def test_reorder_full_records_and_manifest(self):
        state = random.getstate()
        a = self.draw("a")
        sample = (self.root / "a/sample.jsonl").read_bytes()
        self.assertEqual(random.getstate(), state)
        self.assertEqual(a, json.loads((self.root / "a/manifest.json").read_text()))
        self.assertEqual(a["sample_sha256"], hashlib.sha256(sample).hexdigest())
        self.assertEqual(a["source_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertEqual(len(set(a["selected_ids"])), 5)
        index = {r["uid"]: r for r in self.rows}
        self.assertEqual([json.loads(line) for line in sample.splitlines()],
                         [index[x] for x in a["selected_ids"]])
        self.write(reversed(self.rows))
        b = self.draw("b")
        self.assertEqual(a["selected_ids"], b["selected_ids"])
        self.assertEqual(sample, (self.root / "b/sample.jsonl").read_bytes())
        self.assertNotEqual(a["source_sha256"], b["source_sha256"])

    def test_nested_scales_and_seed(self):
        small = self.draw("small")["selected_ids"]
        full = self.draw("full", 20)["selected_ids"]
        self.assertEqual(small, full[:5])
        self.assertEqual(set(full), {row["uid"] for row in self.rows})
        self.assertNotEqual(small, self.draw("other", seed=11)["selected_ids"])

    def test_no_overwrite(self):
        self.draw("a")
        with self.assertRaises(FileExistsError):
            self.draw("a", seed=11)

    def test_invalid_pool_or_parameters(self):
        for count, seed in [(0, 12), (21, 12), (5, -1)]:
            with self.assertRaises(ValueError):
                self.draw("bad", count, seed)
        for row in [self.rows[0], {}, {"uid": 1}, {"uid": " "}, None]:
            self.write(self.rows + [row])
            with self.assertRaises(ValueError):
                self.draw("bad")
        for raw in [b'{"uid":"a","uid":"b"}', b'{']:
            self.source.write_bytes(raw)
            with self.assertRaises(ValueError):
                self.draw("bad", 1)
        self.assertFalse((self.root / "bad").exists())


if __name__ == "__main__":
    unittest.main()
