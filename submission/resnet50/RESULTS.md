# Recovered historical ResNet-50 results

Source: `historical_results.json`, curated from the original results record; private asset paths are omitted. These are historical measurements, not a fresh execution. The original run was saved December 6, 2026 at 6:14 PM Central (December 7 UTC).

## Official test set — 8,617 images

| Operating point | Accuracy | Fire precision | Fire recall | Fire F1 | False positives | Missed fires |
|---|---:|---:|---:|---:|---:|---:|
| Default: 0.5 | 65.77% | 63.98% | 97.41% | 0.7723 | 2,817 | 133 |
| Historical validation cutoff: 0.9478174448013306 | 72.44% | 81.67% | 69.32% | 0.7499 | 799 | 1,576 |
| Always predict Fire | 59.61% | 59.61% | 100.00% | 0.7470 | 3,480 | 0 |

ResNet test ROC-AUC: **0.8098**; average precision: **0.8760**. These ranking metrics are unchanged by selecting a different classification cutoff.

The higher cutoff removes 2,018 false positives while adding 1,443 missed fires. It raises accuracy and precision while lowering recall and F1. Neither operating point dominates every metric. The higher cutoff was chosen to satisfy at least 99% recall on historical validation data; that target was not achieved on the official test set.

## Validation — 7,876 images

| Operating point | Accuracy | Fire precision | Fire recall | Fire F1 |
|---|---:|---:|---:|---:|
| default | 84.61% | 80.50% | 100.00% | 0.8920 |
| validation_selected | 91.47% | 88.83% | 99.02% | 0.9365 |

Validation was used for checkpoint and threshold selection. Its scores describe that selection set and should not replace the held-out test results.

## Verification scope

The original per-image CSVs were supplied after the initial document-viewer recovery. Recomputed validation/test metrics, including ROC-AUC and average precision, exactly match the recorded values, with zero metric difference. The saved validation probabilities reproduce the exact cutoff, and both saved test prediction columns match with zero mismatches. Confusion-count arithmetic was also checked for all five rows in `historical_metrics.csv`.

The supplied checkpoint hash matches the record, and the validation CSV's manifest fields and order match the original saved split manifest. These checks audit existing files and predictions; no new image inference was run, the historical checkpoint-to-score validation experiment was not repeated, and the original image archives were not rehashed here.

See `SOURCE_PROVENANCE.md` for original assets, immutable code references, and the distinction between historical model evidence and current software tests.
