"""Integrity checks that require neither the competition files nor a GPU."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import reproduce as run


class ReleaseTests(unittest.TestCase):
    def test_artifacts_match_profile(self):
        for release, sizes in {"S109": (29, 129), "S119": (36, 159)}.items():
            with self.subTest(release=release), tempfile.TemporaryDirectory() as work:
                plan = run.manifest(release)
                run.prepare_source(release, Path(work))
                profile = json.loads((Path(work) / "src/pipeline/release.json").read_bytes())
                values = [item for item in profile["files"] if item["exists"]]
                self.assertEqual((len(values), len(plan["inputs"])), sizes)
                self.assertEqual(profile["settings_fingerprint"], plan["settings"])
                self.assertEqual(profile["run_fingerprint"], plan["run"])
                self.assertEqual(profile["profile"]["name"], plan["profile"])
                for item in values:
                    self.assertEqual(item["sha256"], plan["inputs"][item["hashed"]]["sha256"])

    def test_runtime_imports_and_identity(self):
        script = """
import sys
import cli.retrieve
from src.pipeline.factory import named_profile
p = named_profile(sys.argv[1])
if p.settings_fingerprint != sys.argv[2]:
    raise RuntimeError("Unexpected settings")
"""
        for release in run.RELEASES:
            with self.subTest(release=release), tempfile.TemporaryDirectory() as work:
                run.prepare_source(release, Path(work))
                plan = run.manifest(release)
                subprocess.run(
                    [sys.executable, "-Bs", "-c", script, plan["profile"], plan["settings"]],
                    cwd=work,
                    check=True,
                )

    def test_reject_unsafe_paths(self):
        for name in ("/absolute", "../sibling", "models/../outside", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                run.relative(name)

    def test_export_checks_bytes_deduplicates_and_excludes_other_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source"
            src.mkdir()
            (src / "train.parquet").write_bytes(b"not an asset")
            sample = src / "weights"
            sample.write_bytes(b"model")
            key = hashlib.sha256(b"model").hexdigest()
            spec = {"source": "weights", "sha256": key, "size": 5}
            plan = {"inputs": {"models/a": spec, "models/b": spec}}
            dest = Path(tmp) / "pack"
            with patch.object(run, "manifest", return_value=plan):
                run.pack(src, dest, run.RELEASES)
                self.assertEqual([x.name for x in dest.iterdir()], [key])
                self.assertEqual(run.checked_asset(dest, spec).read_bytes(), b"model")
                with self.assertRaises(ValueError):
                    run.pack(src, dest, run.RELEASES)
                (dest / key).write_bytes(b"other")
                with self.assertRaises(ValueError):
                    run.checked_asset(dest, spec)
                sample.unlink()
                with self.assertRaises(FileNotFoundError):
                    run.pack(src, dest.parent / "missing", run.RELEASES)
                self.assertFalse((dest.parent / "missing").exists())

    def test_preview_requires_official_test_or_explicit_alternative(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            train, test = d / "train.parquet", d / "test.parquet"
            train.write_bytes(b"train")
            test.write_bytes(b"other")
            with patch.object(run, "TRAIN", run.digest(train)):
                with self.assertRaises(ValueError):
                    run.inputs({"inputs": {}}, d, d, None)
                paths = run.inputs({"inputs": {}}, d, d, test)
                self.assertEqual(paths[Path("test.parquet")], test.resolve())


if __name__ == "__main__":
    unittest.main()
