# aerial-fire-vision — CLIP on the FLAME Dataset
 
**Author:** Sinchana Bettadapura
 
Can a vision-language model detect wildfire in drone images **with little or no labeled data**? This project tests **CLIP** (ViT-B/32, OpenAI weights) on the FLAME aerial wildfire dataset in two ways:
 
- **Zero-shot:** no labeled images and no training. Each image is compared with short sentences describing each class.
- **Few-shot:** CLIP stays frozen; a small logistic regression is trained on CLIP image features using only **k labeled images per class** (k = 1 to 100).
 
---
 
## Headline results
 
FLAME Test set: 8,617 images (5,137 Fire / 3,480 No_Fire, 59.6% Fire). Fire is the positive class; cut-off 0.5.
 
| Method | Labels used | Accuracy | F1 | AUC |
|---|---|---|---|---|
| Always predict Fire (baseline) | 0 | 0.596 | 0.747 | 0.500 |
| Zero-shot, best single prompt | 0 | 0.669 | 0.702 | 0.738 |
| **Zero-shot, prompt ensemble (4 + 4 sentences)** | **0** | **0.694** | **0.736** | 0.756 |
| Few-shot, k = 25 per class | 50 | 0.603 | 0.547 | 0.793 |
| Few-shot, k = 100 per class | 200 | 0.639 | 0.623 | 0.766 |
| Linear probe, full pool | 1,000 | 0.657 | 0.652 | **0.794** |
 
**Key findings**
 
- **Zero labels already work:** the prompt ensemble beats the always-Fire baseline clearly (accuracy 0.694 vs 0.596, AUC 0.756 vs 0.500).
- **Prompt wording matters:** describing the shared scene (snowy pine forest) in both sentences helps; mentioning smoke hurts (48.6% accuracy, below the baseline).
- **A few labels improve ranking, not accuracy:** 10–25 labels per class raise AUC above zero-shot (0.793 at k = 25), but accuracy stays lower, because the decision cut-off learned on the training drone does not fit the test drone (few-shot calls only 36% of test images Fire; the true rate is 60%).
- **Snow shortcut:** 83% of training No_Fire images are snow-free lake scenes, while every Fire and every test image is snowy. Trained on lake examples, the classifier calls 97% of test images Fire.
- **Threshold tuning on training-drone validation data did not help**, so results are reported at the 0.5 cut-off.
- **Main errors:** smoke plumes without visible flames (false alarms), Fire-labeled frames with no visible flames, and small fires at the frame edge (misses).
 
---
 
## Repository structure
 
```
aerial-fire-vision/
├── notebooks/
│   └── CLIP_FLAME_final.ipynb     ← main notebook (run this one)
├── data/                          ← FLAME images, unzipped (not in Git)
│   ├── Training/
│   │   ├── Fire/                  (25,018 .jpg)
│   │   └── No_Fire/               (14,357 .jpg)
│   └── Test/
│       ├── Fire/                  (5,137 .jpg)
│       └── No_Fire/               (3,480 .jpg)
├── FLAME_results/                 ← everything the notebook writes
│   ├── *.npy                      saved CLIP embeddings (reused on later runs)
│   ├── results_*.csv              result tables
│   └── *.png                      plots and confusion matrix
├── notes.md
└── README.md
```
 
---
 
## Setup
 
### 1. Get the data
 
Download the FLAME classification data (`Training.zip`, `Test.zip`) from IEEE DataPort:
https://ieee-dataport.org/open-access/flame-dataset-aerial-imagery-pile-burn-detection-using-drones-uavs
 
Unzip both into `data/` so the folders are exactly `data/Training/Fire`, `data/Training/No_Fire`, `data/Test/Fire` and `data/Test/No_Fire`. Some zips add an extra folder level; move the folders up if needed.
 
### 2. Install the libraries
 
```bash
pip install torch torchvision open_clip_torch scikit-learn pandas matplotlib tqdm pillow
```
 
### 3. Run the notebook
 
Open `notebooks/CLIP_FLAME_final.ipynb` and choose where it runs in the first code cell (**Settings**):
 
| `RUN_ON` | Images from | Results to |
|---|---|---|
| `'local'` | `data/` in this repo | `FLAME_results/` in this repo |
| `'colab'` | `Training.zip` and `Test.zip` in Google Drive (`Vision AI Project`) | `Vision AI Project/FLAME_results/` on Drive |
 
Then **Run All**.
 
- With a GPU, the first run takes about 10 minutes. On a CPU, computing the image embeddings takes roughly 15–30 minutes the first time.
- If the `.npy` files are already in `FLAME_results/`, they are loaded instead of recomputed, and a full run takes a couple of minutes.
- Results are reproducible: few-shot uses fixed random seeds (0–4) and a fixed pool of training images.
 
---
 
## What the notebook covers
 
| Part | Content |
|---|---|
| Settings | Where images are read from and where results are saved |
| 0 | Setup: test images and CLIP (`ViT-B-32-quickgelu`) |
| 1 | Image embeddings (512 numbers per image, saved once) |
| 2 | Zero-shot with five single prompt pairs |
| 2b | Zero-shot error analysis: confusion matrix and misclassified images |
| 3 | Zero-shot with prompt ensembling (4 + 4 sentences) |
| 4 | Few-shot: logistic regression on frozen CLIP features, k = 1–100 per class, snowy vs lake No_Fire |
| 5 | Plots, summary table, predicted-Fire rates |
| 6 | Threshold tuning on validation data |
| 7 | Conclusions |
| 8 | Precision, recall, specificity, F1, AUC and confusion counts for every experiment |
 
---
 
## Method details
 
- **Model:** CLIP ViT-B/32, OpenAI weights, loaded as `ViT-B-32-quickgelu` so the weights run with the activation they were trained with.
- **Zero-shot:** each image embedding is compared with the text embeddings of the class sentences (cosine similarity, scaled by 100, softmax over the two classes). In the ensemble, the 4 sentence embeddings of each class are normalized, averaged and normalized again.
- **Few-shot:** a pool of 500 training images per group (Fire, snowy No_Fire, lake No_Fire), spread evenly across the video frames, is embedded once. For each k, k examples per class are drawn from the pool (spread across frames), a logistic regression (C = 1.0) is trained, and all 8,617 test images are scored. Each k is repeated with 5 seeds.
- **Metrics:** accuracy, precision, recall, specificity, F1 (Fire = positive) and AUC, always compared with the always-Fire baseline.
 
**Ensemble sentences**
 
| No_Fire | Fire |
|---|---|
| an aerial drone photo of a snowy pine forest | an aerial drone photo of a snowy pine forest with small orange flames |
| a low-angle aerial view of pine trees and snow | a low-angle aerial view of pine trees and snow with a burning fire |
| a drone photo of snow, pine trees and patches of brown soil | a drone photo of snow and pine trees with a burning brush pile |
| an aerial photo of a snowy forest with unburned brush piles | an aerial photo of a snowy forest with bright orange fire |
 
---
 
## Limitations
 
- The best prompts were chosen after looking at test results, so the best zero-shot numbers are slightly optimistic.
- The prompts are written for FLAME's snowy forest; performance on other scenes is untested.
- Test images are video frames with many near-copies, so small differences between methods may not be significant.
- Some frames are ambiguous (smoke plumes labeled No_Fire, Fire frames with no visible flames); the official labels are used as given.
 
**Possible next steps:** scoring parts of each image (tiling) for small fires; a larger CLIP model (ViT-L/14); setting the cut-off with a few labeled test-drone images; choosing prompts on training images only.
 