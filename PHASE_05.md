# Phase 5 — DVC & portable serving bundle

Apply this update to the existing Phase 4 repository. It replaces the
data/.gitignore (DVC pointer files must not be ignored) and adds export code.
Do not regenerate the dataset/splits, redo model selection, or evaluate the
real holdout again.

Run from the repository root with the existing venv active:

```powershell
python -m pip install -r requirements-dvc.txt
python -m pip freeze > requirements.txt
dvc init
dvc add data/raw data/processed data/splits
dvc status
```

If DVC was initialized previously, omit dvc init.

Set up a local remote separate from the Git working directory:

```powershell
$remote = "$HOME\Documents\DVC-Storage\enterprise-mlops-platform"
New-Item -ItemType Directory -Force -Path $remote
dvc remote add --local -d localstore "$remote"
dvc push
dvc status -c
```

A local remote stores a second cache outside the repo; it is not a cloud
remote and may be on the same physical disk. The local path is not committed.
On other machines configure their own remote path or a shared remote before
pulling. Commit the DVC metadata, not raw data, cache or binary models.
Use git status and review .dvc pointer files in GitHub Desktop.

Export the exact evaluated and registered candidate:

```powershell
python -m src.export_bundle
python -m unittest discover -s tests -v
```

The bundle is written to artifacts/serving_bundle/ and contains pipeline.joblib,
manifest.json and requirements-serving.txt. It preserves the model version,
source artifact hash, dataset hash, frozen threshold, final evaluation,
dependency versions and new exported pipeline checksum. The exporter checks
registry lineage and verifies a round-trip on validation examples only.
No model retraining or real test evaluation occurs. Existing bundles are
verified instead of overwritten. The serving loader does not need MLflow.

Only load locally generated trusted joblib files. Checksums are local
integrity checks and do not prove authenticity. Generated bundles and DVC
cache are not committed to Git. The bundle is a demonstration candidate,
not an approved production model or a calibrated probability service.
