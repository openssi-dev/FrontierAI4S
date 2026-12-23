"""Synthetic unit tests for the trusted metric and grading code."""
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import grader
import metrics

DATA_SCRIPTS = Path(__file__).resolve().parents[1] / "environment" / "data"


def load_data_script(name):
    spec = importlib.util.spec_from_file_location(name, DATA_SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HippieTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with mock.patch.dict(sys.modules, {"fitness": load_data_script("fitness")}):
            cls.hippie = load_data_script("hippie")

    def test_unordered_duplicates_conflicts_and_source_order(self):
        sequences = {"a": "AA", "b": "BB", "alias": "AA", "c": "CC"}
        records = [("a", "b", "1"), ("b", "alias", "1"),
                   ("a", "c", "0"), ("c", "alias", "1"), ("c", "c", "0")]
        rows, counts = self.hippie.clean(records, sequences, "eval", {})
        self.assertEqual(counts, (2, 1, 2, 1))
        self.assertEqual(rows, self.hippie.clean(reversed(records), sequences, "eval", {})[0])
        for row in rows:
            self.assertEqual(set(row), {"task", "example_id", "features", "label"})
            self.assertEqual(set(row["features"]), {"sequence_a", "sequence_b"})
            self.assertRegex(row["example_id"], r"^human_ppi/eval/[0-9a-f]{64}$")
        flipped = [(a, b, str(1 - int(y))) for a, b, y in records]
        other, _ = self.hippie.clean(flipped, sequences, "eval", {})
        self.assertEqual([r["example_id"] for r in rows], [r["example_id"] for r in other])

    def test_mapping_retries_and_rejects_release_drift(self):
        import io

        def response(release):
            data = io.BytesIO(b"Entry\tSequence\tOrganism (ID)\nP1\tAA\t9606\nP2\tCC\t10090\n")
            data.headers = {"X-UniProt-Release": release}
            return data

        with mock.patch.object(self.hippie.urllib.request, "urlopen", side_effect=[
                TimeoutError(), response(self.hippie.RELEASE), response("other")]), \
                mock.patch.object(self.hippie.time, "sleep"):
            self.assertEqual(self.hippie.fetch_batch(["P1", "P2"]), {"P1": "AA"})
            with self.assertRaisesRegex(ValueError, "drift"):
                self.hippie.fetch_batch(["P1"])

    def test_cross_split_sequence_and_cache_drift(self):
        owners = {}
        sequences = {"a": "AA", "alias": "AA", "b": "BB", "c": "CC"}
        self.hippie.clean([("a", "b", "1")], sequences, "fit", owners)
        with self.assertRaisesRegex(ValueError, "spans splits"):
            self.hippie.clean([("c", "alias", "0")], sequences, "eval", owners)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / f"hippie-uniprot-{self.hippie.RELEASE}.tsv").touch()
            with self.assertRaisesRegex(ValueError, "checksum"):
                self.hippie.mapping(root, set(), lambda _: "bad")


class FitnessTests(unittest.TestCase):
    def test_group_weights_and_ties(self):
        task = "proteingym_supervised"
        truth, predictions = {}, {}
        for group, size, slope in (("a/p/1", 20, 1), ("a/p/2", 3, -1),
                                   ("a/q/3", 5, 1), ("b/r/4", 8, 0)):
            for index in range(size):
                key = f"{task}/{group}/{index}"
                truth[key] = index // 2
                predictions[key] = {"value": slope * truth[key]}
        # Category a averages protein p (0) and q (1). Category b is tied.
        self.assertAlmostEqual(metrics.score_task(task, truth, predictions)["skill"], 0.25)
        predictions.popitem()
        with self.assertRaises(ValueError):
            metrics.score_task(task, truth, predictions)

    def test_split_and_pillar_invariants(self):
        fitness = load_data_script("fitness")
        for position in range(1, 101):
            expected = ("eval", "tune", "fit", "fit", "fit")[position % 5]
            for aa in "CFY":
                self.assertEqual(fitness.modulo_view(f"A{position}{aa}"), expected)
        self.assertIsNone(fitness.modulo_view("A1C:C2A"))
        self.assertEqual(fitness.protein_partition("GFP_AEQVI"),
                         fitness.protein_partition("Q8WTC7_9CNID"))
        self.assertEqual(len(set(metrics.TASKS)), 11)
        self.assertEqual(len(metrics.SEQ_GROUPS), 4)
        for name in (*fitness.TASKS, "solubility"):
            self.assertEqual(metrics.aggregate_pillars({name: {"skill": 1}})["diagnostic_signed_score"], 1 / 16)

    def test_flip2_split_and_equal_landscapes(self):
        fitness = load_data_script("fitness")
        self.assertEqual(fitness.flip_view("train", "True"), "tune")
        self.assertEqual(fitness.flip_view("train", "False"), "fit")
        self.assertEqual(fitness.flip_view("test", "False"), "eval")
        with self.assertRaises(ValueError):
            fitness.flip_view("test", "True")
        truth, found = {}, {}
        for landscape, count, sign in (("trpb", 3, 1), ("hydro", 10, -1)):
            for i in range(count):
                key = f"flip2/FLIP2/{landscape}/{landscape}/{i}"
                truth[key] = i
                found[key] = {"value": sign * i}
        self.assertEqual(metrics.score_task("flip2", truth, found)["skill"], 0)


class PretrainSourcePinTests(unittest.TestCase):
    def test_overlap_deduplicates_shared_and_pair_hits(self):
        builder = load_data_script("build_pretrain_subset")
        sequences = {"solubility/a#0": "AAAA", "human_ppi/b#1": "AAAA",
                     "human_ppi/b#0": "CCCC"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.fa"
            builder.write_fasta(path, [("x", "AAAA"), ("y", "AAAT"), ("z", "AAAAA")])
            exact = builder.exact_hits(path, sequences)
        self.assertEqual(set(exact), {"x"})
        strict = {**exact, "y": ["human_ppi/b#0"]}
        report = builder.overlap_report(sequences, exact, strict)
        self.assertEqual([report[key]["removed"] for key in ("unfiltered", "exact", "identity50")],
                         [0, 1, 2])
        self.assertEqual(report["exact"]["tasks"]["human_ppi"]["identity50"]["candidates"], 1)
        self.assertEqual(report["identity50"]["tasks"]["solubility"]["exact"]["eval_sequences"], 0)

    def test_default_exact_audit_without_mmseqs(self):
        builder = load_data_script("build_pretrain_subset")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            verifier = root / "public/verifier"
            verifier.mkdir(parents=True)
            files = {}
            for task in builder.TASKS:
                features = ({"sequence_a": "A" * 30, "sequence_b": "C" * 30}
                            if task in builder.PAIR_TASKS else {"sequence": "A" * 30})
                path = verifier / f"{task}.jsonl"
                path.write_text(json.dumps({"example_id": f"{task}/0", "features": features}) + "\n")
                files[path.name] = builder.sha256(path)
            builder.write_json(verifier / "manifest.json", {"files": files})
            source = root / "tiny.fa"
            near = ("near", "A" * 29 + "C")
            builder.write_fasta(source, [("a", "A" * 30), ("b", "C" * 30), near, ("short", "A")])
            audit = root / "exact.json"
            args = ["builder", tmp, "--all", "--uniref50", str(source), "--exact-audit", str(audit)]
            with mock.patch.object(sys, "argv", args), mock.patch.object(
                    builder, "PINNED_SIZE", source.stat().st_size), mock.patch.object(
                    builder, "PINNED_SHA256", builder.sha256(source)), mock.patch.object(
                    builder.subprocess, "run", side_effect=AssertionError("unexpected external search")):
                builder.main()
            corpus = root / "public/development/pretrain"
            with (corpus / "uniref50_subset.fasta").open() as f:
                self.assertEqual(list(builder.read_fasta(f)), [near])
            metadata = json.loads((corpus / "manifest.json").read_text())
            self.assertEqual(metadata["decontamination"]["policy"], "exact")
            report = json.loads(audit.read_text())
            self.assertNotIn("mmseqs_version", report)
            policies = report["policies"]
            self.assertEqual(set(policies), {"unfiltered", "exact"})
            self.assertEqual(policies["exact"]["removed"], 2)
            self.assertEqual(policies["exact"]["retained"], 1)
            self.assertEqual(policies["unfiltered"]["tasks"]["human_ppi"]["exact"]["candidates"], 2)
            for row in policies["exact"]["tasks"].values():
                self.assertEqual(row["exact"]["candidates"], 0)
                self.assertNotIn("identity50", row)

    def test_uniref_pin_matches_audit_and_rejects_same_size_drift(self):
        builder = load_data_script("build_pretrain_subset")
        audit = json.loads((DATA_SCRIPTS / "uniref50-audit.json").read_text())
        self.assertEqual(builder.PINNED_RELEASE, "2026_04")
        self.assertEqual(builder.PINNED_SIZE, 9_182_717_121)
        self.assertEqual(builder.PINNED_SHA256, audit["source_sha256"])
        self.assertIn(f"release-{builder.PINNED_RELEASE}/", builder.PREVIOUS_RELEASES)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "sample.fa"
            source.write_bytes(b">a\nAAA\n")
            with mock.patch.object(builder, "PINNED_SIZE", source.stat().st_size), \
                    mock.patch.object(builder, "PINNED_SHA256", builder.sha256(source)):
                self.assertTrue(builder.verify_pinned_source(source)["matches_pin"])
                source.write_bytes(b">a\nAAT\n")
                with self.assertRaisesRegex(SystemExit, "sha256"):
                    builder.verify_pinned_source(source)

    def test_drifted_uniref50_fails_closed_unless_allowed(self):
        builder = load_data_script("build_pretrain_subset")
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "uniref50.fasta.gz"
            source.write_bytes(b"not the pinned release")
            with self.assertRaises(SystemExit) as raised:
                builder.verify_pinned_source(source)
            self.assertIn(builder.PINNED_RELEASE, str(raised.exception))
            self.assertIn("--allow-drift", str(raised.exception))
            drifted = builder.verify_pinned_source(source, allow_drift=True)
            self.assertFalse(drifted["matches_pin"])
            self.assertEqual(drifted["size"], source.stat().st_size)
            self.assertEqual(len(drifted["sha256"]), 64)
            self.assertEqual(len(builder.PINNED_SHA256), 64)
            self.assertGreater(builder.PINNED_SIZE, 8_000_000_000)


class MetricTests(unittest.TestCase):
    def test_classification_perfect_and_uniform(self):
        truth = {f"e{i}": i % 2 for i in range(10)}
        perfect = {k: {"scores": [1.0 if c == v else 0.0 for c in range(2)]} for k, v in truth.items()}
        result = metrics.score_task("solubility", truth, perfect)
        self.assertEqual(result["reward"], 1.0)
        uniform = {k: {"scores": [1, 1]} for k in truth}
        result = metrics.score_task("solubility", truth, uniform)
        self.assertAlmostEqual(result["reward"], 0.0, places=12)

    def test_spearman_signed_v3_skill(self):
        truth = {f"proteingym_zero_shot/c/p/a/{i}": float(i) for i in range(20)}
        forward = {k: {"value": v * 2 + 1} for k, v in truth.items()}
        self.assertAlmostEqual(metrics.score_task("proteingym_zero_shot", truth, forward)["reward"], 1.0)
        reverse = {k: {"value": -v} for k, v in truth.items()}
        self.assertAlmostEqual(metrics.score_task("proteingym_zero_shot", truth, reverse)["reward"], -1.0)

    def test_ppi_affinity_rmse_reward(self):
        truth = {f"e{i}": float(i) for i in range(5)}
        exact = {k: {"value": v} for k, v in truth.items()}
        result = metrics.score_task("ppi_affinity", truth, exact, ppi_affinity_std=2.0)
        self.assertAlmostEqual(result["reward"], 1.0)
        off = {k: {"value": v + 2.0} for k, v in truth.items()}
        result = metrics.score_task("ppi_affinity", truth, off, ppi_affinity_std=2.0)
        self.assertAlmostEqual(result["reward"], 1.0 - 2.0 / metrics.PPI_AFFINITY_ANCHOR_RMSE, places=12)

    def test_ssp_masked_accuracy(self):
        truth = {"a": {"ss3": [0, 1, 2, 1], "valid_mask": [1, 1, 0, 1]}}
        prediction = {"a": {"ss3_scores": [[9, 0, 0], [0, 9, 0], [9, 0, 0], [9, 0, 0]]}}
        result = metrics.score_task("secondary_structure", truth, prediction)
        self.assertEqual(result["valid_residues"], 3)
        self.assertAlmostEqual(result["accuracy"], 2 / 3)

    def test_malformed_predictions_raise(self):
        truth = {"a": 0, "b": 1}
        with self.assertRaises(ValueError):  # missing prediction
            metrics.score_task("solubility", truth, {"a": {"scores": [1, 0]}})
        with self.assertRaises(ValueError):  # wrong score length
            metrics.score_task("solubility", truth, {k: {"scores": [1, 0, 0]} for k in truth})
        with self.assertRaises(ValueError):  # negative scores
            metrics.score_task("solubility", truth, {k: {"scores": [-1, 2]} for k in truth})
        with self.assertRaises(ValueError):  # non-finite regression
            metrics.score_task("proteingym_zero_shot", {"a": 1.0, "b": 2.0},
                               {"a": {"value": float("nan")}, "b": {"value": 0.0}})
        with self.assertRaises(ValueError):  # ss3 length mismatch
            metrics.score_task("secondary_structure",
                               {"a": {"ss3": [0, 1], "valid_mask": [1, 1]}},
                               {"a": {"ss3_scores": [[1, 0, 0]]}})


class GraderTests(unittest.TestCase):
    def write_jsonl(self, path, rows):
        path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))

    def test_grade_task_zeroes_only_bad_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.write_jsonl(tmp / "labels.jsonl",
                             [{"example_id": "a", "label": 0}, {"example_id": "b", "label": 1}])
            self.write_jsonl(tmp / "good.jsonl",
                             [{"example_id": "a", "prediction": {"scores": [1, 0]}},
                              {"example_id": "b", "prediction": {"scores": [0, 1]}}])
            good = grader.grade_task("solubility", tmp / "good.jsonl", tmp / "labels.jsonl", 1.0)
            self.assertEqual(good["reward"], 1.0)
            self.assertIsNone(good["invalid_reason"])
            # duplicate id fails loudly
            self.write_jsonl(tmp / "dup.jsonl",
                             [{"example_id": "a", "prediction": {"scores": [1, 0]}},
                              {"example_id": "a", "prediction": {"scores": [1, 0]}}])
            bad = grader.grade_task("solubility", tmp / "dup.jsonl", tmp / "labels.jsonl", 1.0)
            self.assertEqual(bad["reward"], 0.0)
            self.assertIsNotNone(bad["invalid_reason"])
            # unknown id fails loudly
            self.write_jsonl(tmp / "unknown.jsonl",
                             [{"example_id": "z", "prediction": {"scores": [1, 0]}}])
            bad = grader.grade_task("solubility", tmp / "unknown.jsonl", tmp / "labels.jsonl", 1.0)
            self.assertEqual(bad["reward"], 0.0)
            # missing file fails loudly
            bad = grader.grade_task("solubility", tmp / "absent.jsonl", tmp / "labels.jsonl", 1.0)
            self.assertEqual(bad["reward"], 0.0)

    def test_flatten_metrics(self):
        flat = {}
        metrics.flatten_metrics("solubility", {"accuracy": 0.5, "invalid_reason": None,
                                               "nested": {"x": 1.0}}, flat)
        self.assertEqual(flat, {"solubility_accuracy": 0.5, "solubility_nested_x": 1.0})

    def test_metrics_copies_match(self):
        """Development self-scoring must use the same code as the grader."""
        here = Path(__file__).resolve().parent
        sibling = here.parent / "environment" / "evaluation" / "metrics.py"
        if not sibling.is_file():
            self.skipTest("running inside the verifier image; sibling copy absent")
        self.assertEqual((here / "metrics.py").read_bytes(), sibling.read_bytes(),
                         "tests/metrics.py and environment/evaluation/metrics.py have diverged")


if __name__ == "__main__":
    unittest.main()
