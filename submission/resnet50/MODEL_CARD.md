# Model card — ResNet-50 Fire/No_Fire classification

**Contributor:** David Braun, The Visionaries. **Purpose:** supervised visible-fire classification of individual aerial RGB images. The model does not localize flames. Historical measurements below come from [historical_results.json](historical_results.json); their provenance is documented in [SOURCE_PROVENANCE.md](SOURCE_PROVENANCE.md).

## Data and schema

Inputs are the [FLAME dataset](https://doi.org/10.21227/qad6-r683) classification archives, `Training.zip` and `Test.zip`. One record is one image. Metadata identify its archive/member path, label (`No_Fire = 0`, `Fire = 1`), filename-derived frame number, and partition. Input is an RGB tensor of shape `3 × 224 × 224`; output is two logits, with the Fire score from softmax class 1. Masks are unused.

| Partition | No_Fire | Fire | Total |
|---|---:|---:|---:|
| Training used | 11,385 | 19,914 | 31,299 |
| Validation | 2,872 | 5,004 | 7,876 |
| Official test | 3,480 | 5,137 | 8,617 |

Training.zip contains 39,375 images. Within each class, frame numbers define an approximately 80/20 training/validation boundary. A 100-frame buffer per class excludes 200 images overall. This spacing does **not** establish independence by source video or flight.

## Architecture and training

Torchvision ResNet-50 uses ImageNet V2 pretrained weights and a replacement 2,048-to-2 linear head: **4,098 trainable parameters**. Backbone weights and BatchNorm statistics remain frozen. Images are converted to RGB and resized directly to 224-square without a crop. Training adds random horizontal flips. Normalization uses means `(0.485, 0.456, 0.406)` and standard deviations `(0.229, 0.224, 0.225)`.

Training uses cross-entropy, AdamW, learning rate 0.001, weight decay 0.01, batch size 64, seed 42, and five epochs. Best validation accuracy selects the checkpoint; the historical record identifies epoch 1. The original environment used a Tesla T4 with CUDA float16 autocast and float32 softmax.

## Historical test results

| Operating point | Accuracy | Fire precision | Fire recall | Fire F1 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| 0.5 | 65.77% | 63.98% | 97.41% | 0.7723 | 2,817 | 133 |
| Historical validation-selected cutoff, 0.9478174448013306 | 72.44% | 81.67% | 69.32% | 0.7499 | 799 | 1,576 |

Test ROC-AUC is **0.8098301929432403**, calculated from the historical probability scores rather than confusion counts. The higher cutoff reduces false alarms but sharply increases missed fires; it is not a universal improvement. Its 99% recall selection target applied to historical **validation** images, not the test set.

## Reproduction and limitations

The optional evaluator checks checkpoint/archive hashes and retains both historical cutoffs. New validation thresholds are diagnostic only. No real inference was performed for this handoff; synthetic software checks do not reproduce model results. Weights, raw archives, and original per-image scores are provided separately.

Frame correlation, scene differences, class proportions, and unverified source independence limit generalization. Comparisons with AE or CLIP must state each model's data and selection protocol. These results do not establish operational wildfire-detection reliability.
