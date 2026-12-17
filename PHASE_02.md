# Phase 2 — Baseline ML and Validation

Copy this incremental update into the existing Phase 1 repository.
It adds split and training modules, adds tests, and replaces src/eda.py to
avoid the Seaborn/Matplotlib deprecated boxplot parameter. Keep all other
existing files, the virtual environment, dataset and requirements.txt.

```powershell
python -m src.split
python -m src.train
python -m unittest discover -s tests -v
```

The split manifest binds the dataset bytes (SHA-256) to stratified
train/validation/test partitions (60/20/20). The test partition is reserved.
All classifiers fit preprocessing exclusively on training data; comparison
is on validation data at a fixed threshold of 0.5. Class weights mitigate
rare events. We rank the trainable classifiers by average precision, not
accuracy, and retain the dummy classifier for comparison. A candidate is
not automatically ready to deploy. Weighted probabilities can be poorly
calibrated; threshold selection, calibration and final held-out evaluation
come later. Do not use generated joblib files from untrusted sources.

This is a row-wise random benchmark on synthetic data, not a prospective
temporal forecast or proof of real-world performance. The initial EDA used
the complete dataset for descriptive QA; all further model selection must
use development data only. A row-order holdout sensitivity benchmark is
planned separately.

No new dependencies are needed beyond those installed in Phase 1.
Generated models, split manifests and reports are ignored by Git.
