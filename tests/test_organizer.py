"""Checks for the organizer entry point. The fixtures contain no competition records."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check_predictions
import reproduce
import run
import train


class OrganizerChecks(unittest.TestCase):
    def setUp(self):
        scope = tempfile.TemporaryDirectory()
        self.addCleanup(scope.cleanup)
        self.root = Path(scope.name)

    def test_check_full_csv(self):
        path = self.root / "example.csv"
        path.write_text("molecule_id,smiles\nb,CC;CCO\na,CO\n")
        result = run.check_csv(path, {"a", "b"})
        self.assertEqual(result["guesses"], 3)
        self.assertEqual(result["min_guesses"], 1)
        self.assertEqual(result["max_guesses"], 2)

    def test_connectivity_and_rank_agreement(self):
        path = self.root / "example.csv"
        keyer = check_predictions.ConnectivityKeyer()
        path.write_text("molecule_id,smiles\na,CCO;OCC\n")
        with self.assertRaisesRegex(ValueError, "repeats a connectivity key"):
            check_predictions.keyed(path, keyer)
        path.write_text("molecule_id,smiles\na,CCO;CCN\n")
        a = check_predictions.keyed(path, keyer)
        path.write_text("molecule_id,smiles\na,NCC;OCC\n")
        b = check_predictions.keyed(path, keyer)
        stats = check_predictions.agreement(a, b)
        self.assertEqual(stats["same_first"], 0)
        self.assertEqual(stats["mean_shared_guesses"], 2.0)

    def test_invalid_predictions(self):
        path = self.root / "example.csv"
        for rows in [
            [["a", "CC"]],
            [["a", "CC"], ["a", "CO"]],
            [["a", "CC"], ["c", "CO"]],
            [["a", "C"], ["b", "OC"]],
            [["a", "CC;CC"], ["b", "CO"]],
            [["a", "CC;"], ["b", "CC"]],
            [["a", "CC"], ["b", ";".join(["C" * n for n in range(1, 27)])]],
        ]:
            with self.subTest(rows=len(rows)):
                with path.open("w", newline="") as stream:
                    csv.writer(stream).writerows([["molecule_id", "smiles"], *rows])
                with self.assertRaises(ValueError):
                    run.check_csv(path, {"a", "b"})

    def test_rebuild_omits_submitted_formula(self):
        with patch.object(reproduce, "inputs", return_value={}) as collect:
            run.collect(("S109", "S119"), self.root, self.root, None, True)
            selected = collect.call_args.args[0]["inputs"]
            self.assertNotIn(str(run.FORMULA), selected)
            self.assertTrue(set(run.FORMULA_INPUTS).issubset(selected))
            self.assertEqual(len(selected), 163)
            self.assertEqual(len({record["sha256"] for record in selected.values()}), 158)

    def test_refit_requires_fresh_output_and_pinned_bytes(self):
        corpus = self.root / "corpus"
        corpus.write_bytes(b"synthetic rows")
        sources = {Path("train.parquet"): corpus, **{Path(k): corpus for k in run.FORMULA_INPUTS}}
        with self.assertRaises(ValueError):
            run.fit_formula({**sources, run.FORMULA: corpus}, corpus, self.root / "dirty", "0" * 64)

        def output(folder, name):
            self.assertEqual(name, "formula")
            self.assertFalse((folder / run.FORMULA).exists())
            (folder / run.FORMULA).parent.mkdir(exist_ok=True, parents=True)
            (folder / run.FORMULA).write_bytes(b"synthetic model")

        with (
            patch.object(run, "CORPUS_SHA", reproduce.digest(corpus)),
            patch.object(train, "run_stage", side_effect=output),
        ):
            with self.assertRaisesRegex(ValueError, "refit differs"):
                run.fit_formula(sources, corpus, self.root / "changed", "0" * 64)
            report = json.loads((self.root / "changed/comparison.json").read_text())
            self.assertNotEqual(report["expected"], report["observed"])
            model = run.fit_formula(sources, corpus, self.root / "correct", report["observed"])
            self.assertEqual(model.read_bytes(), b"synthetic model")

    def test_production_and_development_formula_samplers(self):
        for name, threads, native in [("formula", 14, True), ("formula-dev", 8, False)]:
            tokens = train.RECIPES[name]["steps"][1].split()
            self.assertEqual(int(tokens[tokens.index("--threads") + 1]), threads)
            self.assertEqual("--native-query-bagging" in tokens, native)
            self.assertEqual(tokens[tokens.index("--bag") + 1], "5")

    def test_prediction_fingerprint_uses_the_fitted_file(self):
        for name in ("S109", "S119"):
            plan = reproduce.manifest(name)
            old = plan["inputs"][str(run.FORMULA)]["sha256"]
            self.assertEqual(run.prediction_fingerprint(plan, old), plan["run"])
            self.assertNotEqual(run.prediction_fingerprint(plan, "0" * 64), plan["run"])
            self.assertEqual(reproduce.manifest(name), plan)

    def test_formula_cpu_setting_stays_local(self):
        original = {"CUDA_VISIBLE_DEVICES": "0"}
        for k in ["formula", "formula-dev"]:
            args = train.RECIPES[k]["steps"][0].split()
            self.assertEqual(train.environment_for_step(original, args)["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(
            train.environment_for_step(original, ["fingerprint", "train"])["CUDA_VISIBLE_DEVICES"], "0"
        )
        self.assertEqual(original, {"CUDA_VISIBLE_DEVICES": "0"})

    def test_organizer_outputs_are_isolated(self):
        with self.assertRaises(ValueError):
            run.new_folder(self.root)
        with self.assertRaises(ValueError):
            run.new_folder(train.ROOT / "predictions")
