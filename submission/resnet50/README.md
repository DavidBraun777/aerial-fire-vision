# ResNet-50 final contribution — David Braun

**The Visionaries · SEIS 766 · Fall 2026**

This folder packages the supervised Fire/No_Fire classifier's code, historical results, and short user manual. The original evaluation record supplies the reported results; **no real model inference was performed while preparing this handoff**. A rerun is optional, and retraining is not required.

## What to read

| File | Purpose |
|---|---|
| [RESULTS.md](RESULTS.md) | Historical results and their interpretation. |
| [MODEL_CARD.md](MODEL_CARD.md) | Dataset schema, counts, model, training, and limitations. |
| [historical_results.json](historical_results.json) | Curated original evaluation record, with personal locations removed. |
| [historical_metrics.csv](historical_metrics.csv) | Metrics derived from that record. |
| [ResNet50_Final_Evaluation.ipynb](ResNet50_Final_Evaluation.ipynb) | Self-contained optional evaluation notebook. |
| [resnet_handoff.py](resnet_handoff.py) | Standalone evaluator; never trains. |
| [SOURCE_PROVENANCE.md](SOURCE_PROVENANCE.md) | Source snapshots, evidence lineage, and external assets. |
| [VERIFICATION.md](VERIFICATION.md) | Software checks performed and their limits. |

These files cover David's method, dataset documentation, results, code, and user instructions. The team still assembles its complete final submission, including the final slides and other contributors' materials.

## Inputs and environment

Provide the original `Training.zip`, `Test.zip`, and matching `best_model.pt` separately. Their expected SHA-256 identities are recorded in `historical_results.json` and enforced by the evaluator. David's private handoff identifies the existing asset locations. Large data, model weights, and personal file listings are not included here.

`DATA_DIR` must be the directory containing both original archives. Point to existing downloaded copies where available. Repacked archives will have different hashes. Classification images need their original `Fire` and `No_Fire` directories; segmentation masks are not used.

Install compatible dependencies from [requirements.txt](requirements.txt). The historical run used a Tesla T4, CUDA float16 autocast, and float32 softmax; exact versions are in the historical record. Other devices or package versions can cause numeric differences. Prefer local archives for inference to avoid slow remote file reads.

## Optional rerun

Open `ResNet50_Final_Evaluation.ipynb`, set its local project/data and checkpoint configuration, then run cells in order. Its file discovery must find unambiguous inputs. Google Colab users can mount their own storage and supply their own paths.

Alternatively, from this folder:

```bash
python -m pip install -r requirements.txt
python resnet_handoff.py \
  --checkpoint /path/to/best_model.pt \
  --data-dir /path/to/original_archives \
  --output-root /path/to/new_results
```

Run `python resnet_handoff.py --help` for device and batch options. Resolve hash or validation mismatches before continuing; do not bypass identity checks to force a comparison.

The evaluator restores the saved checkpoint, verifies validation behavior, and evaluates test images at **0.5** and the fixed historical cutoff **0.9478174448013306**. A newly selected validation cutoff is diagnostic only. Each execution creates a new output folder with metrics, scores, manifests, provenance, and `historical_comparison.csv`. Keep any discrepancies visible.

Original training code remains in [notebooks/ResNet.ipynb](../../notebooks/ResNet.ipynb), with an immutable source link in `SOURCE_PROVENANCE.md`. A new training run would be a separately identified experiment.
