# Verification scope

**Assembly checks:** 14 synthetic unit tests passed, and every code cell in `ResNet50_Final_Evaluation.ipynb` compiled successfully. These are software checks. **No real model inference or retraining was performed; no original checkpoint was loaded and no original FLAME archive was hashed here.** Synthetic fixtures were read and hashed by the tests.

## What the tests cover

- Metric calculations, inclusive decision-threshold ties, invalid inputs, and full-precision validation cutoff selection.
- Archive indexing, label/frame parsing, expected counts, duplicate/unsafe members, and grayscale-to-RGB conversion using synthetic files.
- Class-specific split boundaries, exclusion gaps, partition identities, and duplicate-record rejection using synthetic manifests.
- Checkpoint/archive hash mismatch gates before model loading.
- Validation mismatch stopping test inference.
- Mocked evaluation order, lexicographic test ordering, fixed historical test cutoffs, diagnostic-only fresh cutoff selection, and exported record identity.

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

The recovered original record contains validation-reproduction checks from its own evaluation. This package preserves those historical measurements; the synthetic tests do not independently confirm them. Differences arising in a fresh execution should be reported, not removed by changing the threshold or selecting a different checkpoint after inspecting test results.
