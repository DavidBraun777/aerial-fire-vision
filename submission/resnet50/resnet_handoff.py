"""Evaluate David Braun's existing FLAME ResNet-50 checkpoint; never train.

Run ``python resnet_handoff.py --help`` for the standalone command. PyTorch is
loaded only by evaluate(), so archive and metric checks need no GPU framework.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

EXPECTED_CHECKPOINT_SHA256 = "c579ce0706c04955f283a8acdec31ab9f05e9e09dd037813cdd0d3e4a606ee14"
ARCHIVE_SHA256 = {
    "Training": "0846b62d86a3b071ebbf60190853790756c3e6ea2ce82565f727c82fdb046c59",
    "Test": "5201a0c7a2f97d57b785df153f536541168cf06f63793ce7bc4f6cf0d4a29992",
}
RECORDED_THRESHOLD = 0.9478174448013306
CLASS_TO_IDX = {"No_Fire": 0, "Fire": 1}
COUNTS = {"Training": {0: 14357, 1: 25018}, "Test": {0: 3480, 1: 5137}}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
HISTORICAL_REFERENCE = {
    "baseline": {"threshold": 0.5, "roc_auc": 0.8098301929432403, "tn": 663, "fp": 2817, "fn": 133, "tp": 5004},
    "validation_selected": {"threshold": RECORDED_THRESHOLD, "roc_auc": 0.8098301929432403, "tn": 2681, "fp": 799, "fn": 1576, "tp": 3561},
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def index_archive(path, archive, expected_counts):
    """Index image members without extraction; enforce supplied class counts."""
    rows, seen = [], set()
    with ZipFile(path) as handle:
        for entry in handle.infolist():
            member = PurePosixPath(entry.filename)
            if member.is_absolute() or ".." in member.parts or "\\" in entry.filename:
                raise ValueError(f"Unsafe archive member: {entry.filename}")
            if entry.is_dir():
                continue
            canonical = str(member)
            if canonical in seen:
                raise ValueError(f"Duplicate ZIP member: {canonical}")
            seen.add(canonical)
            if member.suffix.lower() not in IMAGE_EXT or "__MACOSX" in member.parts or member.name.startswith("._"):
                continue
            labels = {value for name, value in CLASS_TO_IDX.items()
                      if any(part.casefold() == name.casefold() for part in member.parts[:-1])}
            numbers = re.findall(r"\d+", member.stem)
            if len(labels) != 1 or not numbers:
                raise ValueError(f"Require one unambiguous class and numeric frame ID: {canonical}")
            label = labels.pop()
            rows.append({"sample_id": f"{archive}/{canonical}", "archive": archive,
                         "member": entry.filename, "label": label, "class_name": ["No_Fire", "Fire"][label],
                         "frame_id": int(numbers[-1]), "bytes": entry.file_size, "crc32": entry.CRC})
    frame = pd.DataFrame(rows)
    actual = frame["label"].value_counts().to_dict() if len(frame) else {}
    if actual != expected_counts:
        raise ValueError(f"{archive} class counts {actual}; expected {expected_counts}. Use the original full archive.")
    return frame


def make_manifest(training, test, val_ratio=0.20, frame_gap=100):
    """Preserve the source's class-specific numeric boundary and exclusion gap."""
    if not 0 < val_ratio < 1 or frame_gap < 0:
        raise ValueError("Require 0 < val_ratio < 1 and a nonnegative frame gap.")
    frame = pd.concat([training.copy(), test.copy()], ignore_index=True)
    if frame.empty or frame["sample_id"].duplicated().any():
        raise ValueError("Manifest must be nonempty with unique sample IDs.")
    if set(training["archive"]) != {"Training"} or set(test["archive"]) != {"Test"}:
        raise ValueError("Training and Test archive identities must remain separate.")
    if set(training["label"]) != {0, 1} or set(test["label"]) != {0, 1}:
        raise ValueError("Both partitions must contain binary labels 0 and 1.")
    frame["subset"] = np.where(frame["archive"].eq("Test"), "test", "gap")
    for label in (0, 1):
        group = frame.loc[frame["archive"].eq("Training") & frame["label"].eq(label)]
        group = group.sort_values(["frame_id", "member"], kind="stable")
        split_index = int(len(group) * (1 - val_ratio))
        if not 0 < split_index < len(group):
            raise ValueError(f"Too few development images for class {label}.")
        boundary = int(group.iloc[split_index]["frame_id"])
        train = group.index[group["frame_id"] < boundary - frame_gap]
        validation = group.index[group["frame_id"] >= boundary]
        if not len(train) or not len(validation):
            raise ValueError(f"Frame gap leaves an empty partition for class {label}.")
        frame.loc[train, "subset"] = "train"
        frame.loc[validation, "subset"] = "validation"
    return frame.sort_values(["archive", "label", "frame_id", "member"], kind="stable").reset_index(drop=True)


def _checked_scores(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.shape != labels.shape or not len(labels):
        raise ValueError("Labels and scores must be nonempty matching one-dimensional arrays.")
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("Require both binary labels No_Fire=0 and Fire=1.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Fire probabilities must be finite and within [0, 1].")
    return labels.astype(int), scores


def select_threshold(labels, scores, target_recall=0.99):
    """Fit on validation only: minimum FPR subject to recall >= target."""
    labels, scores = _checked_scores(labels, scores)
    if not 0 < target_recall <= 1:
        raise ValueError("Target recall must be in (0, 1].")
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    eligible = np.flatnonzero((tpr >= target_recall) & np.isfinite(thresholds))
    if not len(eligible):
        raise ValueError("No finite threshold reaches the requested recall.")
    return float(thresholds[eligible[np.argmin(fpr[eligible])]])


def binary_metrics(labels, scores, threshold):
    labels, scores = _checked_scores(labels, scores)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and within [0, 1].")
    predicted = scores >= threshold
    tp = int(((labels == 1) & predicted).sum())
    fp = int(((labels == 0) & predicted).sum())
    tn = int(((labels == 0) & ~predicted).sum())
    fn = int(((labels == 1) & ~predicted).sum())
    recall, specificity = tp / (tp + fn), tn / (tn + fp)
    return {"n": len(labels), "threshold": float(threshold), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": (tp + tn) / len(labels), "balanced_accuracy": (recall + specificity) / 2,
            "fire_precision": tp / max(tp + fp, 1), "fire_recall": recall, "specificity": specificity,
            "fire_f1": 2 * tp / max(2 * tp + fp + fn, 1), "roc_auc": float(roc_auc_score(labels, scores)),
            "average_precision": float(average_precision_score(labels, scores)),
            "predicted_fire_rate": float(predicted.mean()), "ties_at_threshold": int((scores == threshold).sum()),
            "ties_at_0_5": int((scores == 0.5).sum())}


class _ZipImages:
    """Map-style dataset with an independent read-only ZIP handle per worker."""
    def __init__(self, rows, archives, transform):
        self.rows = rows.to_dict("records")
        self.archives, self.transform, self.handles = archives, transform, {}

    def __len__(self):
        return len(self.rows)

    def __getstate__(self):
        return {**self.__dict__, "handles": {}}

    def __getitem__(self, index):
        row = self.rows[index]
        key = (os.getpid(), row["archive"])
        if key not in self.handles:
            self.handles[key] = ZipFile(self.archives[row["archive"]])
        with self.handles[key].open(row["member"]) as handle, Image.open(handle) as image:
            return self.transform(image.convert("RGB")), int(row["label"])

    def close(self):
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()


def _load_model(checkpoint, requested_device):
    try:
        import torch
        import torchvision
        from torchvision.models import resnet50
        from torchvision import transforms
    except (ImportError, RuntimeError) as error:
        raise RuntimeError("Evaluation requires compatible PyTorch and torchvision installations. "
                           "Archive/metric checks do not require them.") from error
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if requested_device not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps.")
    device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable.")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or saved.get("class_to_idx") != CLASS_TO_IDX:
        raise ValueError("Checkpoint must declare exactly No_Fire=0 and Fire=1.")
    if "model_state_dict" not in saved or not np.isfinite(float(saved.get("val_accuracy", float("nan")))):
        raise ValueError("Checkpoint must contain model_state_dict and finite val_accuracy.")
    model = resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.to(device).eval()
    transform = transforms.Compose([transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR, antialias=True), transforms.ToTensor(),
                                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    runtime = {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
               "device": str(device), "cuda_autocast": device.type == "cuda",
               "precision": "CUDA autocast float16; float32 softmax" if device.type == "cuda" else "float32"}
    return torch, model, saved, device, transform, runtime


def _predict(torch, model, device, transform, rows, archives, batch_size, num_workers):
    dataset = _ZipImages(rows, archives, transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                        num_workers=num_workers, pin_memory=device.type == "cuda")
    scores, labels = [], []
    try:
        with torch.inference_mode():
            for images, targets in loader:
                with torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext():
                    logits = model(images.to(device, non_blocking=True))
                scores.extend(torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist())
                labels.extend(targets.tolist())
    finally:
        dataset.close()
    np.testing.assert_array_equal(labels, rows["label"].to_numpy())
    return np.asarray(scores, dtype=float)


def _historical_comparison(test_metrics):
    comparisons = []
    for row in test_metrics:
        expected = HISTORICAL_REFERENCE[row["operating_point"]]
        for key in ("threshold", "tn", "fp", "fn", "tp", "roc_auc"):
            comparisons.append({"operating_point": row["operating_point"], "metric": key,
                                "reported": expected[key], "observed": row[key], "difference": row[key] - expected[key],
                                "note": "Exact recovered test_results.json reference; differences never trigger test tuning."})
    return pd.DataFrame(comparisons)


def evaluate(checkpoint, data_dir, output_root, *, expected_sha256=EXPECTED_CHECKPOINT_SHA256,
             device="auto", batch_size=64, num_workers=0) -> Path:
    """Reproduce a pinned checkpoint using its recorded validation-selected cutoff.

    A fresh validation cutoff is diagnostic only. Original archive hashes are
    mandatory; neither the recorded cutoff nor archive identities are refitted.
    """
    checkpoint, data_dir, output_root = Path(checkpoint).expanduser().resolve(), Path(data_dir).expanduser().resolve(), Path(output_root).expanduser().resolve()
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative.")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("expected_sha256 must be the explicit 64-character checkpoint digest.")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}. Supply the matching saved best_model.pt; this script never retrains.")
    checkpoint_hash = sha256_file(checkpoint)
    if checkpoint_hash != expected_sha256.lower():
        raise ValueError(f"Checkpoint SHA-256 mismatch: observed {checkpoint_hash}; expected {expected_sha256.lower()}. No inference performed.")
    archives = {name: data_dir / f"{name}.zip" for name in COUNTS}
    missing = [str(path) for path in archives.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing original dataset archives: " + ", ".join(missing))
    archive_hashes = {name: sha256_file(path) for name, path in archives.items()}
    for name, digest in archive_hashes.items():
        if digest != ARCHIVE_SHA256[name]:
            raise ValueError(f"{name} archive SHA-256 mismatch: observed {digest}; expected {ARCHIVE_SHA256[name]}. "
                             "Use the original archive from the recorded experiment. No inference performed.")
    indexed = {name: index_archive(path, name, COUNTS[name]) for name, path in archives.items()}
    manifest = make_manifest(indexed["Training"], indexed["Test"])
    if manifest["subset"].value_counts().to_dict() != {"train": 31299, "validation": 7876, "gap": 200, "test": 8617}:
        raise ValueError("The numeric-frame split differs from the checkpoint experiment; do not substitute a different split.")
    torch, model, saved, device_obj, transform, runtime = _load_model(checkpoint, device)
    validation = manifest.loc[manifest["subset"].eq("validation")].reset_index(drop=True)
    test = manifest.loc[manifest["subset"].eq("test")].sort_values(["label", "frame_id", "member"], kind="stable").reset_index(drop=True)
    validation_scores = _predict(torch, model, device_obj, transform, validation, archives, batch_size, num_workers)
    _checked_scores(validation["label"], validation_scores)
    verification_accuracy = float(((validation_scores > 0.5) == validation["label"].to_numpy()).mean())
    recorded_accuracy = float(saved["val_accuracy"])
    if abs(verification_accuracy - recorded_accuracy) > 0.001:
        raise ValueError(f"Validation accuracy mismatch: observed {verification_accuracy:.8f}, checkpoint {recorded_accuracy:.8f}. "
                         "Test inference stopped. Verify the original split, checkpoint and CUDA/precision environment.")
    diagnostic_threshold = select_threshold(validation["label"], validation_scores)
    selected_threshold = RECORDED_THRESHOLD
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime("resnet_eval_%Y%m%dT%H%M%SZ_"), dir=output_root))
    metadata = {"status": "validation_complete", "created_utc": datetime.now(timezone.utc).isoformat(),
                "checkpoint_path": str(checkpoint), "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": int(saved["epoch"]),
                "checkpoint_val_accuracy": recorded_accuracy, "validation_argmax_compatible_accuracy": verification_accuracy,
                "validation_accuracy_tolerance": 0.001, "class_to_idx": CLASS_TO_IDX,
                "archives": {name: {"path": str(path), "sha256": archive_hashes[name]} for name, path in archives.items()},
                "runtime": runtime, "batch_size": batch_size, "num_workers": num_workers,
                "preprocessing": {"rgb": True, "resize": [224, 224], "interpolation": "bilinear", "antialias": True,
                                  "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "augmentation": False},
                "split": {"rule": "class_specific_numeric_frame_boundary_v1", "validation_ratio": 0.2, "frame_gap": 100,
                          "counts": {k: int(v) for k, v in manifest["subset"].value_counts().items()}},
                "selected_threshold": selected_threshold, "threshold_selection_partition": "historical_validation",
                "threshold_origin": "Exact cutoff from recovered final test_results.json; fixed for historical reproduction.",
                "historical_protocol_created_utc": "2026-12-07T00:14:16.524217+00:00",
                "diagnostic_validation_threshold": diagnostic_threshold,
                "diagnostic_threshold_delta_from_recorded": diagnostic_threshold - selected_threshold,
                "diagnostic_threshold_used_for_test": False,
                "threshold_objective": "Historical minimum validation false-positive rate subject to fire recall >= 0.99.",
                "primary_operating_point": "baseline", "test_order": "label, numeric frame_id, member (matches original test_predictions.csv)",
                "decision_rule": "fire_score >= threshold", "checkpoint_verification_rule": "fire_score > 0.5 (argmax-compatible)",
                "validation_ties_at_0_5": int((validation_scores == 0.5).sum()), "test_used_for_selection": False}
    manifest.to_csv(output / "manifest.csv", index=False)
    metadata["manifest_sha256"] = sha256_file(output / "manifest.csv")
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    validation.assign(fire_score=validation_scores).to_csv(output / "validation_scores.csv", index=False)
    test_scores = _predict(torch, model, device_obj, transform, test, archives, batch_size, num_workers)
    results = []
    for partition, rows, scores in (("validation", validation, validation_scores), ("test", test, test_scores)):
        scored = rows.assign(fire_score=scores, predicted_baseline=(scores >= 0.5).astype(int),
                             predicted_selected=(scores >= selected_threshold).astype(int))
        scored.to_csv(output / f"{partition}_scores.csv", index=False)
        for operating_point, threshold in (("baseline", 0.5), ("validation_selected", selected_threshold)):
            row = {"partition": partition, "operating_point": operating_point, **binary_metrics(rows["label"], scores, threshold)}
            results.append(row)
            pd.DataFrame([[row["tn"], row["fp"]], [row["fn"], row["tp"]]],
                         index=["actual_No_Fire", "actual_Fire"], columns=["predicted_No_Fire", "predicted_Fire"]).to_csv(output / f"{partition}_{operating_point}_confusion.csv")
    pd.DataFrame(results).to_csv(output / "metrics.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    _historical_comparison([row for row in results if row["partition"] == "test"]).to_csv(output / "historical_comparison.csv", index=False)
    metadata["status"] = "complete"
    metadata["test_ties_at_0_5"] = int((test_scores == 0.5).sum())
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    lines = ["# ResNet-50 checkpoint evaluation", "", f"Checkpoint SHA-256: `{checkpoint_hash}`.", "",
             f"Historical validation-selected cutoff (full precision): `{selected_threshold!r}`. This recorded cutoff is fixed for reproduction.", "",
             f"Fresh validation cutoff: `{diagnostic_threshold!r}`. It is a diagnostic comparison and is not used for test predictions.", "",
             "| Partition | Operating point | N | Accuracy | Fire precision | Fire recall | Fire F1 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in results:
        lines.append(f"| {row['partition']} | {row['operating_point']} | {row['n']} | {row['accuracy']:.6f} | {row['fire_precision']:.6f} | {row['fire_recall']:.6f} | {row['fire_f1']:.6f} |")
    lines += ["", "Historical validation selected the checkpoint and cutoff; validation scores describe selection performance. Filename-based splits do not establish independent source videos.", "",
              "`historical_comparison.csv` compares this execution with the exact recovered test counts, ROC-AUC and cutoff. Differences are recorded, never tuned away. Precision/device differences can affect cutoff-adjacent scores.", "",
              "The original checkpoint is referenced by path and hash; it is not copied into this output. Share it separately with the required access permissions.", ""]
    (output / "results.md").write_text("\n".join(lines))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Matching saved best_model.pt")
    parser.add_argument("--data-dir", required=True, help="Directory containing Training.zip and Test.zip")
    parser.add_argument("--output-root", default="resnet_evaluation")
    parser.add_argument("--expected-sha256", default=EXPECTED_CHECKPOINT_SHA256)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    try:
        output = evaluate(args.checkpoint, args.data_dir, args.output_root, expected_sha256=args.expected_sha256,
                          device=args.device, batch_size=args.batch_size, num_workers=args.num_workers)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Evaluation stopped: {error}\n")
    print(f"Evaluation complete: {output}")


if __name__ == "__main__":
    main()
