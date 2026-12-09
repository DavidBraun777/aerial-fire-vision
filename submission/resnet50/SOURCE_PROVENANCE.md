# ResNet-50 source provenance

## Code sources

| Source | Immutable revision | Role |
|---|---|---|
| [Original ResNet notebook](https://github.com/DavidBraun777/aerial-fire-vision/blob/5a4f892b6e4d52efce72319f05885dcb0791411c/notebooks/ResNet.ipynb) | `5a4f892b6e4d52efce72319f05885dcb0791411c` | Training, preprocessing, validation split, checkpoint selection, and threshold analysis. |
| [Combined team notebook snapshot](https://github.com/DavidBraun777/aerial-fire-vision/tree/c7e006ed561aefbc12845bbd1c1b5dbb66b13c8f) | `c7e006ed561aefbc12845bbd1c1b5dbb66b13c8f` | Shared inventory and integrated ResNet implementation used to cross-check the contribution. |

The repository's [training notebook](../../notebooks/ResNet.ipynb) remains available. The new `resnet_handoff.py` and self-contained evaluation notebook package checkpoint evaluation without retraining. They are newly assembled code, not the original executed notebook or a claim of a fresh model run.

## Historical evaluation record

The original evaluation JSON was initially recovered as text from the contributor's private document viewer. The actual checkpoint, saved split manifest, and original results archive were supplied later and audited. The record describes an evaluation created at **2026-12-07T00:14:16.524217+00:00**, including training configuration, checkpoint identity, archive identities, validation-reproduction measurements, exact decision thresholds, and validation/test metrics.

[historical_results.json](historical_results.json) is a **curated public copy**, not a byte-for-byte copy of that private original. Personal paths and storage locations were removed, and a provenance note identifies the curation. Numerical results and asset hashes come from the recovered record. [historical_metrics.csv](historical_metrics.csv) and [RESULTS.md](RESULTS.md) are derived representations, not additional experiments.

| Required asset | SHA-256 recorded in the original evaluation |
|---|---|
| Selected checkpoint | `c579ce0706c04955f283a8acdec31ab9f05e9e09dd037813cdd0d3e4a606ee14` |
| Original Training.zip | `0846b62d86a3b071ebbf60190853790756c3e6ea2ce82565f727c82fdb046c59` |
| Original Test.zip | `5201a0c7a2f97d57b785df153f536541168cf06f63793ce7bc4f6cf0d4a29992` |

The historical cutoff is **0.9478174448013306**. The presentation's `0.947817` is rounded. The evaluator uses the exact historical value; a fresh validation-derived cutoff is reported only as a diagnostic.

## External evidence and verification boundary

Checkpoint weights, original dataset archives, saved sample manifest, per-image probability exports, and original slide assets remain separate from this public folder. David's private handoff identifies their locations and access arrangements. The source dataset is [FLAME on IEEE DataPort](https://doi.org/10.21227/qad6-r683).

The subsequently supplied checkpoint file matched its recorded SHA-256. Recomputing validation and test metrics from the original per-image CSVs reproduced all recorded values exactly, including ROC-AUC and average precision. The saved validation scores selected the exact historical cutoff, and the saved test prediction columns had no mismatches.

The validation CSV's 13 manifest columns and row order matched the validation rows in the original saved manifest. That manifest contains 39,175 training/validation rows; the 200 excluded boundary frames are absent. The test CSV orders records by class label, numeric frame number, then member path; the evaluator preserves this order.

These checks verify existing files and recorded predictions. No new image inference or retraining was performed, and the original image archives were not rehashed here. The evaluator requires matching checkpoint/archive hashes before a new inference run and exports its own manifest and metadata. [VERIFICATION.md](VERIFICATION.md) gives the completed verification scope.
