# Verification scope

**Assembly checks:** the original checkpoint, saved manifest, and result files were supplied and audited after the initial document-viewer recovery. Fourteen synthetic unit tests also passed, and every code cell in `ResNet50_Final_Evaluation.ipynb` compiled successfully. **No new image inference or retraining was performed, and the original FLAME image archives were not rehashed here.**

## Original asset checks

- The supplied checkpoint's SHA-256 matches the historical record.
- Recalculated validation/test metrics from the original per-image CSVs match all recorded values exactly, including ROC-AUC and average precision; the maximum metric difference is zero.
- Selecting the cutoff from the saved validation probabilities reproduces `0.9478174448013306` exactly. Recalculated test predictions match both saved prediction columns with zero mismatches.
- The validation CSV matches the saved validation manifest across all 13 manifest columns and row order. The complete saved manifest contains 39,175 training/validation rows and omits the 200 excluded boundary frames.
- Test records are ordered by class label, numeric frame number, then member path. The evaluator uses that observed order.

These checks confirm consistency of existing files and scores. They do not rerun the model on the images or repeat the historical checkpoint-to-score validation experiment.

## What the tests cover

- Metric calculations, inclusive decision-threshold ties, invalid inputs, and full-precision validation cutoff selection.
- Archive indexing, label/frame parsing, expected counts, duplicate/unsafe members, and grayscale-to-RGB conversion using synthetic files.
- Class-specific split boundaries, exclusion gaps, partition identities, and duplicate-record rejection using synthetic manifests.
- Checkpoint/archive hash mismatch gates before model loading.
- Validation mismatch stopping test inference.
- Mocked evaluation order, class/numeric-frame/member test ordering, fixed historical test cutoffs, diagnostic-only fresh cutoff selection, and exported record identity.

The evaluation tests replace real model loading and predictions with mocks. Their full-size synthetic sample counts do not represent decoded FLAME images or model predictions. Notebook compilation checks Python syntax without executing cells.

## Repeat the software checks

From the repository root:

```bash
cd submission/resnet50
python -m unittest discover -s tests -p 'test_resnet_handoff.py' -v
```

Compile notebook code cells without running them:

```bash
python - <<'PY'
import json
from pathlib import Path

path = Path('ResNet50_Final_Evaluation.ipynb')
notebook = json.loads(path.read_text())
checked = 0
for index, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code':
        compile(''.join(cell['source']), f'{path.name}:cell{index}', 'exec')
        checked += 1
print(f'Compiled {checked} code cells; none executed.')
PY
```

## What remains conditional

A real rerun needs the original checkpoint and both original archives, with the recorded hashes, plus a compatible inference environment. That execution must generate its own metrics, scores, manifest, metadata, and `historical_comparison.csv`. Historical results must remain identified as historical until such execution provides new evidence.

The original record contains checkpoint-to-score validation-reproduction checks from its own evaluation. The new asset audit verifies the saved files and their metrics; the synthetic tests check the evaluator's behavior. Neither constitutes new image inference. Differences arising in a fresh execution should be reported, not removed by changing the threshold or selecting a different checkpoint after inspecting test results.
