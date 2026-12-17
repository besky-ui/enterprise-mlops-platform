# Phase 1 — Data Ingestion and Initial EDA

Extract these files into the existing repository root.
Keep your existing README, requirements.txt, root .gitignore and virtual environment.

Run from the repository root with the existing Python 3.11 virtual environment active:

```powershell
python -m src.ingest
python -m src.eda
python -m unittest discover -s tests -v
```

- UCI AI4I 2020 dataset (ID 601): https://archive.ics.uci.edu/dataset/601/ai4i
- Raw snapshot: the feature and target tables returned by ucimlrepo, saved together.
- Modeling table: six allowlisted features and the single machine_failure label.
- The five secondary error labels are deliberately excluded as possible target leakage.
- The dataset is synthetic; this does not establish real-world predictive ability or a future failure forecast.
- EDA here is an initial data-quality and descriptive check. Before feature/model selection, we will reserve an untouched test set and use only development data.
- Raw and generated data/reports are ignored by Git pending explicit data versioning in a later phase.
- The first step needs Internet access; reporting and fixture-based tests run offline.
- The simple CSV snapshot overwrites prior snapshots when ingestion is rerun. Immutable versions and checksums will be added later.
