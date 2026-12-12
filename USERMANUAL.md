# User Manual — CLIP on the FLAME Dataset
 
**Project:** aerial-fire-vision · **Author:** Sinchana Bettadapura · **Main notebook:** `notebooks/CLIP_FLAME_final.ipynb`
 
This manual explains how to set up, run, read and change the CLIP wildfire-detection notebook. For a short overview of the project and its results, see `README.md`.
 
**Contents**
 
1. [What you need](#1-what-you-need)
2. [One-time setup (local computer)](#2-one-time-setup-local-computer)
3. [Running in Google Colab](#3-running-in-google-colab)
4. [Running the notebook, step by step](#4-running-the-notebook-step-by-step)
5. [Output files](#5-output-files)
6. [How to change things](#6-how-to-change-things)
7. [Troubleshooting](#7-troubleshooting)
8. [FAQ](#8-faq)
 
---
 
## 1. What you need
 
| Item | Details |
|---|---|
| Python | 3.10 or newer |
| Editor | VS Code with the Python and Jupyter extensions, or Jupyter Lab, or Google Colab |
| Disk space | About 2 GB for the images and libraries |
| GPU | Optional. With a GPU the first run takes about 10 minutes; on a CPU, the first embedding step takes about 15–30 minutes |
| Data | FLAME `Training.zip` and `Test.zip` from IEEE DataPort: https://ieee-dataport.org/open-access/flame-dataset-aerial-imagery-pile-burn-detection-using-drones-uavs |
 
You do **not** need `Images.zip` or `Masks.zip`; they are for segmentation, which this notebook does not use.
 
---
 
## 2. One-time setup (local computer)
 
### 2.1 Folder layout
 
Put the project in this layout. Folder names must match exactly (capital letters included).
 
```
aerial-fire-vision/
├── notebooks/
│   └── CLIP_FLAME_final.ipynb
├── data/
│   ├── Training/
│   │   ├── Fire/          (25,018 .jpg)
│   │   └── No_Fire/       (14,357 .jpg)
│   └── Test/
│       ├── Fire/          (5,137 .jpg)
│       └── No_Fire/       (3,480 .jpg)
├── FLAME_results/         (created automatically if missing)
├── README.md
└── USER_MANUAL.md
```
 
### 2.2 Unzip the images
 
Unzip `Training.zip` and `Test.zip` into `data/`. Then check the folders: some unzip tools add an extra level (for example `data/Training/Training/Fire`). If so, move the inner folders up so the paths match the layout above.
 
### 2.3 Create a Python environment and install the libraries
 
From a terminal in the `aerial-fire-vision` folder:
 
```bash
python -m venv .venv
```
 
Activate it:
 
| System | Command |
|---|---|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (Command Prompt) | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |
 
Install the libraries:
 
```bash
pip install torch torchvision open_clip_torch scikit-learn pandas matplotlib tqdm pillow ipykernel
```
 
For an NVIDIA GPU, install the CUDA build of PyTorch instead, using the command from https://pytorch.org (choose your system and CUDA version), then install the other libraries.
 
### 2.4 Select the kernel in VS Code
 
1. Open `notebooks/CLIP_FLAME_final.ipynb`.
2. Click **Select Kernel** (top right) and choose the `.venv` environment.
 
### 2.5 Optional: reuse saved embeddings
 
If you have the `.npy` files from an earlier run (for example from the team's Drive folder `Vision AI Project/FLAME_results`), copy them into `FLAME_results/`. The notebook then skips the slow embedding step. They must come from the same model (`ViT-B-32-quickgelu`) and the same images.
 
### 2.6 Keep the images out of Git
 
Add these lines to `.gitignore`:
 
```
data/
*.zip
.venv/
```
 
---
 
## 3. Running in Google Colab
 
1. Put `Training.zip` and `Test.zip` in the Google Drive folder `MyDrive/Vision AI Project/`.
2. Upload the notebook to Colab (**File → Upload notebook**) and save a copy to Drive.
3. **Runtime → Change runtime type → T4 GPU.**
4. In the Settings cell, set `RUN_ON = 'colab'`.
5. **Runtime → Run all.** Allow Google Drive access when the pop-up appears.
 
Results are saved to `MyDrive/Vision AI Project/FLAME_results/`. Colab deletes its own files when the session ends, but Drive keeps the results and embeddings.
 
To use another Drive folder, change the `DRIVE = ...` line in the Settings cell.
 
---
 
## 4. Running the notebook, step by step
 
Run the cells from top to bottom, or use **Run All**. After any kernel restart, start again from the top: each part uses names defined in earlier parts.
 
### Settings cell
 
Set where the notebook runs:
 
```python
RUN_ON = 'local'   # or 'colab'
```
 
| `RUN_ON` | Images read from | Results saved to |
|---|---|---|
| `'local'` | `aerial-fire-vision/data/` | `aerial-fire-vision/FLAME_results/` |
| `'colab'` | `Training.zip`, `Test.zip` in Drive | `Vision AI Project/FLAME_results/` on Drive |
 
Local paths are worked out relative to the notebook (`../data`, `../FLAME_results`), so the notebook must stay inside `notebooks/`.
 
**Expected output:** the mode, the device (GPU name or "CPU"), the image folder and the results folder.
 
### What each part prints when it works
 
| Part | What it does | Expected output | Time |
|---|---|---|---|
| 0 | Lists the test images; loads CLIP | `Test Fire: 5,137   Test No_Fire: 3,480   Total: 8,617` and `CLIP loaded: ViT-B-32-quickgelu` | ~1 min (model download the first time, ~600 MB) |
| 1 | Turns each test image into 512 numbers | `test_emb shape: (8617, 512)` | GPU ~2 min, CPU ~10–20 min first time; seconds when saved |
| 2 | Zero-shot with 5 prompt pairs | Always-Fire baseline line, then a table of 5 pairs + baseline | Seconds |
| 2b | Confusion matrix and misclassified images | Counts of fires caught / missed / false alarms, a confusion matrix, 4 image grids | Seconds |
| 3 | Zero-shot with 4 + 4 sentences averaged | Table of pairs 1–4 + ensemble; `Carrying forward: ensemble (4 + 4 prompts)` | Seconds |
| 4 | Few-shot | `Training Fire: 25,018` and `Training No_Fire: 14,357 -> lake scenes: 11,847 \| snowy burn-site: 2,510`; three pools of 500; a summary table for k = 1–100; the linear probe line | Pools: GPU ~1 min, CPU ~5 min first time; seconds when saved |
| 5 | Plots and summary | A 3-panel plot (accuracy, F1, AUC vs k), a summary table, predicted-Fire rates | Seconds |
| 6 | Threshold tuning | A table of default vs tuned cut-offs; a diagnostic table | Seconds |
| 8 | All metrics, including precision and recall | One table with every experiment | Seconds |
 
### Reading the results
 
| Metric | Meaning | Always-Fire baseline |
|---|---|---|
| Accuracy | Share of test images labeled correctly | 0.596 |
| Precision | Of images called Fire, the share that really are Fire | 0.596 |
| Recall | Of real fires, the share that were caught | 1.000 |
| Specificity | Of real No_Fire images, the share correctly left alone | 0.000 |
| F1 | Balance of precision and recall (Fire = positive) | 0.747 |
| AUC | How well the fire probability separates the classes; 0.5 = random, 1 = perfect; does not depend on the cut-off | 0.500 |
 
Always compare with the always-Fire baseline. Because 59.6% of test images are Fire, a model that does nothing already scores F1 0.747, so F1 alone can make a weak model look good.
 
**Few-shot tables** show **mean** and **std** over 5 runs. Each run uses a different set of k example images; std shows how much the result depends on which images were picked.
 
---
 
## 5. Output files
 
All files go to `FLAME_results/`.
 
### Saved embeddings (reused on later runs)
 
| File | Contents | Created by |
|---|---|---|
| `test_emb_ViT-B-32-quickgelu.npy` | 8,617 × 512 test image embeddings | Part 1 |
| `train_pool_fire_ViT-B-32-quickgelu.npy` | 500 Fire training embeddings | Part 4 |
| `train_pool_nofire_snow_ViT-B-32-quickgelu.npy` | 500 snowy No_Fire training embeddings | Part 4 |
| `train_pool_nofire_lake_ViT-B-32-quickgelu.npy` | 500 lake No_Fire training embeddings | Part 4 |
 
If one of these files exists, the notebook **loads** it instead of recomputing. Delete a file only when you want it recomputed (see section 6).
 
### Result tables (rewritten on every run)
 
| File | Contents | Part |
|---|---|---|
| `results_zero_shot_single.csv` | 5 single prompt pairs + baseline | 2 |
| `zero_shot_flames_only_errors.csv` | Every misclassified test image for `flames_only`, with its fire probability | 2b |
| `results_zero_shot_ensemble.csv` | Pairs 1–4 + ensemble | 3 |
| `results_few_shot_raw.csv` | Every few-shot run (each k, seed and No_Fire type) | 4 |
| `results_few_shot_summary.csv` | Few-shot mean and std per k | 4 |
| `results_summary.csv` | One row per method | 5 |
| `results_threshold_tuning.csv` | Default vs tuned cut-offs | 6 |
| `results_all_metrics.csv` | Every experiment with precision, recall, specificity, F1, AUC and TP / FN / FP / TN | 8 |
| `results_few_shot_std.csv` | Spread over the 5 few-shot runs for every metric | 8 |
 
### Figures (rewritten on every run)
 
| File | Contents | Part |
|---|---|---|
| `clip_few_shot_curves.png` | Accuracy, F1 and AUC vs k, with zero-shot and baseline lines | 5 |
| `zero_shot_flames_only_confusion.png` | Confusion matrix for `flames_only` | 2b |
 
The four error-image grids in Part 2b are shown in the notebook but not saved as files.
 
**Reproducibility:** with the saved embeddings, every run gives the same numbers. Zero-shot has no randomness, and few-shot uses fixed seeds (0–4) and a fixed pool of images.
 
---
 
## 6. How to change things
 
| Change | Where | Delete saved files? |
|---|---|---|
| Edit or add zero-shot sentences | `PROMPT_PAIRS` (Part 2) or `NO_FIRE` / `FIRE` (Part 3) | No |
| Change which setup is carried forward | `BEST_ZS_NAME` (Part 3) | No |
| Change k values or number of runs | `K_VALUES` and `SEEDS` (Part 4) | No |
| Change the pool size | `POOL` (Part 4) | **Yes:** the three `train_pool_*.npy` files |
| Use another CLIP model | `MODEL_NAME` and `pretrained=` (Part 0) | No: file names include the model name, so new files are created |
| Use different images | `data/` folder | **Yes:** all four `.npy` files |
| Change the cut-off | `thr=0.5` in the `metrics` / `full_metrics` functions | No |
| Change logistic-regression strength | `C=1.0` in Parts 4, 6 and 8 | No |
 
### Example: adding a sentence to the ensemble
 
In Part 3, add one line to each list (keep the two lists the same length, since sentence *i* in `NO_FIRE` is paired with sentence *i* in `FIRE`):
 
```python
NO_FIRE = [
    ...,
    "a drone photo of a snowy forest with a thin layer of haze",
]
FIRE = [
    ...,
    "a drone photo of a snowy forest with a small burning fire",
]
```
 
Then run Part 3 and everything after it.
 
### Example: trying a larger CLIP model
 
In Part 0, change `MODEL_NAME`. To see which models and weights are available:
 
```python
import open_clip
open_clip.list_pretrained()
```
 
Use a model name and pretrained tag that appear together in that list. Larger models are slower to embed but may be more accurate.
 
---
 
## 7. Troubleshooting
 
| Problem | Cause | Fix |
|---|---|---|
| `AssertionError: Images not found in ...` | Local mode cannot find `data/Test/Fire` | Check the folder layout (section 2.1), check for an extra folder level after unzipping, and make sure the notebook is inside `notebooks/` |
| Test counts are not 5,137 / 3,480 | Wrong folder, extra nesting, or a partial unzip | Re-check `data/Test/Fire` and `data/Test/No_Fire` |
| `NameError: name 'model' (or 'pool_emb', 'SAVE_DIR', ...) is not defined` | The kernel restarted, or a cell ran before the cells above it | Run All, or run from the top |
| `ModuleNotFoundError: No module named 'open_clip'` | Libraries were installed in a different environment from the kernel | Select the `.venv` kernel, or run `%pip install open_clip_torch` in a cell |
| Warning: `QuickGELU mismatch` | Model loaded as plain `ViT-B-32` | Use `MODEL_NAME = 'ViT-B-32-quickgelu'` |
| Warning: `unauthenticated requests to the HF Hub` | Downloading CLIP weights without a Hugging Face token | Ignore; the download still works |
| The embedding step hangs or never starts (Windows / macOS) | Parallel data loading in Jupyter | Keep `NUM_WORKERS = 0` in local mode (the default) |
| Embedding is very slow | Running on a CPU | Expected the first time (15–30 min); copy saved `.npy` files into `FLAME_results/` to skip it |
| `CUDA out of memory` | GPU memory too small for batches of 256 | In `embed_images` (Part 1), change `batch_size=256` to `64` |
| Colab: `ValueError: Mountpoint must not already contain files` | Results were written before Drive was mounted | **Runtime → Disconnect and delete runtime**, then Run all from the top |
| Colab: `FileNotFoundError ... Test.zip` | The zips are not in the Drive folder set in `DRIVE` | Check the folder name, or change the `DRIVE = ...` line |
| VS Code underlines `google.colab` | That import only runs in Colab mode | Ignore |
| Numbers changed slightly after deleting the `.npy` files | GPU / CPU arithmetic differs in the last decimal places | Expected (around ±0.001); keep the `.npy` files to keep results identical |
 
---
 
## 8. FAQ
 
**Is CLIP trained in this notebook?**
No. CLIP is frozen throughout. Zero-shot trains nothing; few-shot trains only a small logistic regression on CLIP's image embeddings.
 
**What is k?**
The number of labeled training images per class given to the few-shot classifier. k = 10 means 10 Fire + 10 No_Fire images, 20 in total.
 
**What are "snowy" and "lake" No_Fire?**
Two kinds of No_Fire training images, told apart by file name: `lake_...` files are snow-free lake scenes (83%), the rest are snowy burn-site frames. They are not labels: all scoring is Fire vs No_Fire. The choice only decides which No_Fire examples the few-shot classifier learns from.
 
**Why are results reported at a 0.5 cut-off?**
A cut-off tuned on training-set validation data was tested (Part 6) and did not improve test accuracy, because the right cut-off differs between the training and test drones.
 
**Why does few-shot have higher AUC but lower accuracy than zero-shot?**
It ranks images well, but its 0.5 line was learned on the training drone and calls too few test images Fire (36% vs 60%). See Parts 5 and 6.
 
**Why only 500 training images per group?**
The training images are video frames with many near-copies, so 500 images spread across the video cover most of the variety. Results also level off: AUC 0.793 at 25 per class vs 0.794 at 500.
 
**Can I use the notebook on other fire images?**
The code works on any images in the same Fire / No_Fire folder layout, but the sentences are written for snowy forest scenes. For other scenes, rewrite the sentences in Parts 2 and 3, and delete the saved `.npy` files.
 