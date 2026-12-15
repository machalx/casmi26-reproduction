"""Small training harness checks. No external spectra or accelerator required."""

import hashlib
import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import train


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.data = self.root / "new"

    def stub(self, key, group):
        content = b"example"
        file = self.source / key
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
        return {
            key: {
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
                "group": group,
            }
        }

    def test_init_checks_bytes_before_import_and_isolates_weights(self):
        key = "train.parquet"
        with mock.patch.object(train, "RAW", self.stub(key, "competition")):
            (self.source / "weights.pt").write_bytes(b"old")
            (self.source / key).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "wrong bytes"):
                train.initialize(self.source, self.data, None)
            self.assertFalse(self.data.exists())
            (self.source / key).write_bytes(b"example")
            train.initialize(self.source, self.data, ["competition"])
            self.assertTrue((self.data / key).samefile(self.source / key))
            self.assertFalse((self.data / "weights.pt").exists())
            with self.assertRaises(ValueError):
                train.initialize(self.source, self.data, None)

    def test_attach_never_replaces_new_outputs(self):
        key = "validation/roster.parquet"
        self.data.mkdir()
        with mock.patch.object(train, "CHECKS", self.stub(key, "panel")):
            train.attach(self.source, self.data, ["panel"])
            self.assertFalse((self.data / key).is_symlink())
            with self.assertRaisesRegex(ValueError, "overwrite"):
                train.attach(self.source, self.data, ["panel"])

    def test_input_paths_and_digests(self):
        self.assertFalse(train.RAW.keys() & train.CHECKS.keys())
        for key, spec in (train.RAW | train.CHECKS).items():
            self.assertGreater(spec["bytes"], 0)
            self.assertRegex(spec["sha256"], "^[a-f0-9]{64}$")
            self.assertNotIn("models", train.rel(key).parts)
        for key in ("../escape", "/absolute", "sub/../../outside"):
            with self.assertRaises(ValueError):
                train.rel(key)

    def test_all_recipes_resolve_in_the_materialized_source_tree(self):
        train.materialize(self.root)
        prior = {k: 0.25 for k in ("references", "database", "pubchem", "nowhere")}
        selector = self.data / train.SELECTOR
        selector.parent.mkdir(parents=True)
        selector.write_text(json.dumps({"fitted_prior": prior}))
        for name, recipe in train.RECIPES.items():
            self.assertTrue(recipe["steps"])
            for step in recipe["steps"]:
                with self.subTest(stage=name, step=step):
                    cmd = train.argv(shlex.split(step), self.root, self.data)
                    self.assertEqual(cmd[:2], [sys.executable, "-Bs"])
                    self.assertNotIn("{prior}", cmd)
                    self.assertNotIn("--allow-decoy-flooding", cmd)

    def test_rebuild_order_and_resume(self):
        both = train.sequence("both")
        self.assertEqual(len(both), len(set(both)))
        self.assertTrue(set(both).issubset(train.RECIPES))
        self.assertLess(both.index("exclusions"), both.index("fp4-dev"))
        self.assertLess(both.index("panel"), both.index("exclusions"))
        self.assertLess(both.index("selector-scores"), both.index("s109-rank"))
        self.assertLess(both.index("s119-judges"), both.index("s119-refit"))
        self.assertNotIn("s119-fusion", both)
        self.assertEqual(
            train.sequence("S109", "s109-rank"), ["s109-rank", "s109-predict"]
        )
        self.assertEqual(
            train.sequence("S119", through="catalog"), ["structure", "catalog"]
        )
        with self.assertRaises(ValueError):
            train.sequence("S109", "s119-rank")
        with self.assertRaises(ValueError):
            train.sequence("both", "judge", "prior")

    def test_every_served_input_has_a_training_stage(self):
        for release in train.RELEASES:
            rows = list(train.compare_assets(release, self.root))
            self.assertTrue(rows)
            self.assertTrue(all(row["status"] == "missing" for row in rows))
            self.assertTrue(
                {row["stage"] for row in rows}.issubset(train.sequence(release))
            )
        self.assertNotIn("wr1", train.sequence("S109"))
        self.assertNotIn("s109-rank", train.sequence("S119"))

    def test_smoke_and_fusion_modes_are_separate(self):
        self.assertIn("--steps 2 ", train.RECIPES["smoke"]["steps"][0])
        strict = " ".join(train.RECIPES["s119-fusion"]["steps"])
        self.assertIn("--expected-run NEON-ASTRA-B18", strict)
        self.assertIn("install-verified", strict)
        self.assertEqual(train.RECIPES["s119-refit"]["steps"], ["refit_fusion fit"])
        pinned = json.loads((train.ROOT / "manifests/S119.json").read_text())
        refit = (train.TRAINING / "cli/refit_fusion.py").read_text()
        self.assertIn(
            pinned["inputs"]["models/rank_correction/b-wide-v6-super-engine-s117.json"][
                "sha256"
            ],
            refit,
        )


if __name__ == "__main__":
    unittest.main()
