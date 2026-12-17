"""Summarize the validated AI4I modeling dataset."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Works on headless servers and CI runners.
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.ingest import FEATURES, MODEL_PATH, TARGET

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "eda"


def analyze(data: pd.DataFrame, output_dir: Path) -> dict:
    if list(data.columns) != FEATURES + [TARGET]:
        raise ValueError("Unexpected modeling dataset schema. Run ingestion again.")
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = data[TARGET].value_counts().reindex([0, 1], fill_value=0)
    failures = int(counts[1])
    total = len(data)
    report = {
        "rows": total,
        "features": len(FEATURES),
        "missing_values": int(data.isna().sum().sum()),
        "duplicate_rows": int(data.duplicated().sum()),
        "no_failure": int(counts[0]),
        "machine_failure": failures,
        "failure_rate_percent": round(100 * failures / total, 3),
        "majority_class_baseline_accuracy_percent": round(
            100 * counts.max() / total, 3
        ),
    }
    (output_dir / "data_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    data.describe(include="all").to_csv(output_dir / "descriptive_statistics.csv")

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(
        ["No failure", "Machine failure"],
        [counts[0], counts[1]],
        color=["#4878A8", "#DA6B4D"],
    )
    ax.bar_label(bars, padding=4, fmt="%d")
    ax.set_ylim(0, float(counts.max()) * 1.15)
    ax.set_ylabel("Number of samples")
    ax.set_title("AI4I target distribution")
    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    data_for_plot = data.copy()
    data_for_plot[TARGET] = data_for_plot[TARGET].map(
        {0: "No failure", 1: "Failure"}
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, feature in zip(axes.flat, FEATURES[1:]):
        groups = [
            data_for_plot.loc[data_for_plot[TARGET] == label, feature]
            for label in ["No failure", "Failure"]
        ]
        ax.boxplot(groups, patch_artist=True)
        ax.set_xticks([1, 2], ["No failure", "Failure"])
        ax.set_ylabel(feature)
    axes.flat[-1].set_visible(False)
    fig.suptitle("Numerical features grouped by failure status")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_distributions.png", dpi=150)
    plt.close(fig)
    return report


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Run python -m src.ingest first.")
    data = pd.read_csv(MODEL_PATH)
    report = analyze(data, REPORT_DIR)

    print("\nAI4I DATA QUALITY AND TARGET SUMMARY")
    for key, value in report.items():
        print(f"{key.replace('_', ' ').capitalize():42} {value}")
    print(f"\nSaved reports to: {REPORT_DIR}")


if __name__ == "__main__":
    main()
