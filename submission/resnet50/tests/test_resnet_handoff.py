"""Synthetic unit fixtures only; these tests are not FLAME model results."""

import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

MODULE_PATH = Path(__file__).resolve().parents[1] / "resnet_handoff.py"
spec = importlib.util.spec_from_file_location("resnet_handoff_under_test", MODULE_PATH)
handoff = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = handoff
spec.loader.exec_module(handoff)


def synthetic_rows(archive, counts):
    return pd.DataFrame([
        {"sample_id": f"{archive}/{label}/frame{frame_id}.jpg", "archive": archive,
         "member": f"{['No_Fire', 'Fire'][label]}/frame{frame_id}.jpg", "label": label,
         "frame_id": frame_id, "class_name": ["No_Fire", "Fire"][label]}
        for label, count in counts.items() for frame_id in range(count)
    ])


class MetricTests(unittest.TestCase):
    def test_confusion_counts_and_inclusive_threshold_ties(self):
        labels, scores = [0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9]
        result = handoff.binary_metrics(labels, scores, 0.5)
        self.assertEqual([result[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 0, 2])
        self.assertAlmostEqual(result["fire_precision"], 2 / 3)
        self.assertEqual(result["fire_recall"], 1)
        self.assertAlmostEqual(result["fire_f1"], 0.8)
        self.assertEqual(result["ties_at_threshold"], 2)
        self.assertEqual((np.asarray(scores) > 0.5).tolist(), [False, False, False, True])

    def test_cutoff_preserves_precision_and_chooses_minimum_false_positive_rate(self):
        threshold = handoff.select_threshold([0, 0, 1, 1], [0.11, 0.43, 0.870000123456, 0.96])
        self.assertEqual(threshold, 0.870000123456)
        self.assertNotEqual(threshold, round(threshold, 6))
        self.assertEqual(handoff.binary_metrics([0, 0, 1, 1], [0.11, 0.43, threshold, 0.96], threshold)["fp"], 0)

    def test_recall_constraint_allows_only_eligible_roc_points(self):
        labels = [0, 0] + [1] * 100
        scores = [0.6, 0.7] + [0.8] * 99 + [0.1]
        threshold = handoff.select_threshold(labels, scores)
        self.assertEqual(threshold, 0.8)
        metrics = handoff.binary_metrics(labels, scores, threshold)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["fp"], 0)

    def test_invalid_labels_scores_and_thresholds(self):
        pairs = [([0, 2], [0.2, 0.8]), ([0, np.nan], [0.2, 0.8]),
                 ([0, 0], [0.2, 0.8]), ([0, 1], [0.2, np.nan]),
                 ([0, 1], [0.2, np.inf]), ([0, 1], [-0.1, 0.8]),
                 ([0, 1], [0.2, 1.1]), ([0, 1], [0.2]), ([], []),
                 ([[0, 1]], [[0.2, 0.8]])]
        for labels, scores in pairs:
            with self.subTest(labels=labels, scores=scores), self.assertRaises(ValueError):
                handoff.binary_metrics(labels, scores, 0.5)
        for threshold in (np.nan, np.inf, -0.1, 1.1):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                handoff.binary_metrics([0, 1], [0.2, 0.8], threshold)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.archive = Path(self.temp.name) / "synthetic_fixture.zip"

    def write_zip(self, names):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with ZipFile(self.archive, "w") as handle:
                for name in names:
                    handle.writestr(name, b"synthetic fixture, not an image")

    def test_nested_labels_and_counts_without_extraction(self):
        self.write_zip(["Test/Test/No_Fire/resized_frame1.jpg", "Test/Test/Fire/resized_frame2.jpg"])
        indexed = handoff.index_archive(self.archive, "Test", {0: 1, 1: 1})
        self.assertEqual(indexed["label"].tolist(), [0, 1])
        self.assertEqual(indexed["frame_id"].tolist(), [1, 2])
        self.assertEqual(len(list(Path(self.temp.name).iterdir())), 1)
        with self.assertRaisesRegex(ValueError, "class counts"):
            handoff.index_archive(self.archive, "Test", {0: 2, 1: 1})

    def test_duplicate_and_unsafe_members_are_rejected(self):
        cases = [(["Fire/frame1.jpg", "Fire/frame1.jpg"], "Duplicate"),
                 (["./Fire/frame1.jpg", "Fire/frame1.jpg"], "Duplicate"),
                 (["../Fire/frame1.jpg"], "Unsafe"), (["/Fire/frame1.jpg"], "Unsafe"),
                 (["Fire\\frame1.jpg"], "Unsafe")]
        for names, expected in cases:
            with self.subTest(names=names):
                self.write_zip(names)
                with self.assertRaisesRegex(ValueError, expected):
                    handoff.index_archive(self.archive, "Training", {1: 1})

    def test_ambiguous_labels_and_missing_frame_ids_are_rejected(self):
        for name in ["Fire/No_Fire/frame1.jpg", "unknown/frame1.jpg", "Fire/sample.jpg"]:
            with self.subTest(name=name):
                self.write_zip([name])
                with self.assertRaisesRegex(ValueError, "unambiguous class and numeric"):
                    handoff.index_archive(self.archive, "Training", {1: 1})

    def test_reader_converts_grayscale_to_rgb_and_drops_handles_when_pickled(self):
        image = io.BytesIO()
        Image.new("L", (3, 2), color=120).save(image, format="PNG")
        with ZipFile(self.archive, "w") as handle:
            handle.writestr("Fire/frame1.png", image.getvalue())
        indexed = handoff.index_archive(self.archive, "Training", {1: 1})
        dataset = handoff._ZipImages(indexed, {"Training": self.archive}, np.asarray)
        self.addCleanup(dataset.close)
        tensor, label = dataset[0]
        self.assertEqual(tensor.shape, (2, 3, 3))
        self.assertEqual(label, 1)
        self.assertTrue(dataset.handles)
        self.assertEqual(dataset.__getstate__()["handles"], {})


class SplitTests(unittest.TestCase):
    def test_exact_boundary_inclusive_validation_exclusive_training_and_gap(self):
        training = synthetic_rows("Training", {0: 200, 1: 200})
        test = synthetic_rows("Test", {0: 2, 1: 2})
        manifest = handoff.make_manifest(training, test)
        self.assertEqual(manifest["subset"].value_counts().to_dict(), {"gap": 200, "train": 120, "validation": 80, "test": 4})
        for label in (0, 1):
            group = manifest.loc[manifest["archive"].eq("Training") & manifest["label"].eq(label)].set_index("frame_id")
            self.assertEqual(group.loc[59, "subset"], "train")
            self.assertEqual(group.loc[60, "subset"], "gap")
            self.assertEqual(group.loc[159, "subset"], "gap")
            self.assertEqual(group.loc[160, "subset"], "validation")
        partitions = {name: set(group["sample_id"]) for name, group in manifest.groupby("subset")}
        for first in partitions:
            for second in partitions:
                if first != second:
                    self.assertTrue(partitions[first].isdisjoint(partitions[second]))
        self.assertTrue(manifest.loc[manifest["archive"].eq("Test"), "subset"].eq("test").all())

    def test_duplicate_manifest_ids_and_empty_gap_result_are_rejected(self):
        training = synthetic_rows("Training", {0: 200, 1: 200})
        test = synthetic_rows("Test", {0: 2, 1: 2})
        training.loc[1, "sample_id"] = training.loc[0, "sample_id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            handoff.make_manifest(training, test)
        with self.assertRaisesRegex(ValueError, "empty partition"):
            handoff.make_manifest(synthetic_rows("Training", {0: 20, 1: 20}), test)


class EvaluationGatesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.checkpoint = self.root / "synthetic_checkpoint.bin"
        self.checkpoint.write_bytes(b"synthetic test fixture; no model weights")
        self.digest = handoff.sha256_file(self.checkpoint)

    def test_hash_mismatch_and_missing_archives_stop_before_torch(self):
        with patch.object(handoff, "_load_model") as load_model:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                handoff.evaluate(self.checkpoint, self.root, self.root / "out", expected_sha256="0" * 64)
            with self.assertRaisesRegex(FileNotFoundError, "dataset archives"):
                handoff.evaluate(self.checkpoint, self.root, self.root / "out", expected_sha256=self.digest)
            load_model.assert_not_called()

    def test_each_archive_hash_mismatch_stops_before_indexing_or_torch(self):
        for name in handoff.COUNTS:
            (self.root / f"{name}.zip").write_bytes(f"synthetic {name} identity".encode())
        actual = {name: handoff.sha256_file(self.root / f"{name}.zip") for name in handoff.COUNTS}
        for wrong in handoff.COUNTS:
            with self.subTest(archive=wrong), \
                 patch.object(handoff, "ARCHIVE_SHA256", {**actual, wrong: "0" * 64}), \
                 patch.object(handoff, "index_archive") as index_archive, \
                 patch.object(handoff, "_load_model") as load_model:
                with self.assertRaisesRegex(ValueError, f"{wrong} archive SHA-256 mismatch"):
                    handoff.evaluate(self.checkpoint, self.root, self.root / "out", expected_sha256=self.digest)
                index_archive.assert_not_called()
                load_model.assert_not_called()

    def mocked_run(self, invalid_validation=False):
        # Full-count synthetic IDs let the actual split checks run, with mocked inference.
        for name in handoff.COUNTS:
            (self.root / f"{name}.zip").write_bytes(b"synthetic archive identity")
        synthetic_hashes = {name: handoff.sha256_file(self.root / f"{name}.zip") for name in handoff.COUNTS}
        indexed = {name: synthetic_rows(name, counts) for name, counts in handoff.COUNTS.items()}
        events = []
        original_select = handoff.select_threshold

        def predict(_torch, _model, _device, _transform, rows, _archives, _batch_size, _workers):
            partition = rows["subset"].iloc[0]
            events.append(partition)
            if partition == "test":
                self.assertEqual(events, ["validation", "select_validation_threshold", "test"])
                expected_order = rows.sort_values(["label", "frame_id", "member"], kind="stable")["sample_id"].tolist()
                self.assertEqual(rows["sample_id"].tolist(), expected_order)
                self.assertEqual(rows.iloc[0]["label"], 0)
                self.assertEqual(rows.iloc[2]["frame_id"], 2)  # Numeric frame2 precedes frame10.
                metadata_path = next((self.root / "out").glob("*/run_metadata.json"))
                metadata = json.loads(metadata_path.read_text())
                self.assertEqual(metadata["threshold_selection_partition"], "historical_validation")
                self.assertEqual(metadata["test_order"], "label, numeric frame_id, member (matches original test_predictions.csv)")
                self.assertEqual(metadata["selected_threshold"], 0.9478174448013306)
                self.assertEqual(metadata["diagnostic_validation_threshold"], 0.870000123456)
            scores = np.where(rows["label"].to_numpy() == 1, 0.870000123456, 0.2)
            return 1 - scores if invalid_validation and partition == "validation" else scores

        def select(labels, scores):
            self.assertEqual(len(labels), 7876)
            events.append("select_validation_threshold")
            return original_select(labels, scores)

        with patch.object(handoff, "ARCHIVE_SHA256", synthetic_hashes), \
             patch.object(handoff, "index_archive", side_effect=lambda _path, name, _counts: indexed[name]), \
             patch.object(handoff, "_load_model", return_value=(None, None, {"epoch": 1, "val_accuracy": 1.0}, None, None, {"device": "synthetic-test-only"})), \
             patch.object(handoff, "_predict", side_effect=predict), \
             patch.object(handoff, "select_threshold", side_effect=select) as selection:
            if invalid_validation:
                with self.assertRaisesRegex(ValueError, "Validation accuracy mismatch"):
                    handoff.evaluate(self.checkpoint, self.root, self.root / "out", expected_sha256=self.digest)
                self.assertEqual(events, ["validation"])
                selection.assert_not_called()
                return
            output = handoff.evaluate(self.checkpoint, self.root, self.root / "out", expected_sha256=self.digest)
            selection.assert_called_once()
        self.assertEqual(events, ["validation", "select_validation_threshold", "test"])
        return output

    def test_validation_gate_prevents_test_inference(self):
        self.mocked_run(invalid_validation=True)

    def test_cutoff_fixed_before_test_and_output_identity_preserved(self):
        output = self.mocked_run()
        metadata = json.loads((output / "run_metadata.json").read_text())
        self.assertEqual(metadata["status"], "complete")
        self.assertEqual(metadata["selected_threshold"], 0.9478174448013306)
        self.assertEqual(metadata["diagnostic_validation_threshold"], 0.870000123456)
        self.assertFalse(metadata["diagnostic_threshold_used_for_test"])
        self.assertFalse(metadata["test_used_for_selection"])
        self.assertEqual(metadata["checkpoint_sha256"], self.digest)
        self.assertEqual(len(pd.read_csv(output / "metrics.csv")), 4)
        self.assertEqual(len(pd.read_csv(output / "test_scores.csv")), 8617)
        metrics = pd.read_csv(output / "metrics.csv")
        selected = metrics.loc[metrics["operating_point"].eq("validation_selected")]
        np.testing.assert_array_equal(selected["threshold"].to_numpy(), [0.9478174448013306] * 2)
        self.assertTrue(selected["tp"].eq(0).all())  # Diagnostic cutoff would classify the synthetic positives as Fire.
        comparison = pd.read_csv(output / "historical_comparison.csv")
        np.testing.assert_allclose(comparison.loc[comparison["metric"].eq("roc_auc"), "reported"], 0.8098301929432403, rtol=0, atol=1e-16)
        self.assertEqual(comparison.loc[comparison["metric"].eq("threshold") & comparison["operating_point"].eq("validation_selected"), "reported"].iloc[0], 0.9478174448013306)
        self.assertFalse(list(output.glob("*.pt")))


if __name__ == "__main__":
    unittest.main()
