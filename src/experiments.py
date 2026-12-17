"""Train, tune and track a five-model benchmark using local MLflow."""
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src.ingest import FEATURES, MODEL_PATH, TARGET
from src.split import SEED, SPLIT_DIR, load_or_create_split
from src.train import build_models, evaluate

ROOT = Path(__file__).resolve().parents[1]
TRACKING_DIR = ROOT / "tracking"
REPORT_DIR = ROOT / "reports" / "experiments"
MODEL_DIR = ROOT / "artifacts" / "experiments"
EXPERIMENT_NAME = "AI4I Machine Failure Classification"
PACKAGE_NAMES = (
    "mlflow", "scikit-learn", "xgboost", "numpy",
    "pandas", "scipy", "cloudpickle", "joblib",
)


def configure_tracking(tracking_dir: Path) -> str:
    """Use a local SQLite backend and a local filesystem artifact store."""
    tracking_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = tracking_dir / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(tracking_dir / 'mlflow.db').resolve().as_posix()}")
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = client.create_experiment(
            EXPERIMENT_NAME, artifact_location=artifact_dir.resolve().as_uri()
        )
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def make_xgboost(preprocessor):
    return Pipeline([
        ("preprocess", clone(preprocessor)),
        ("classifier", XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", device="cpu", n_jobs=2,
            random_state=SEED, verbosity=0,
        )),
    ])


def default_grid(y_train):
    # The training-set class ratio is a candidate hyperparameter.
    negatives = int((y_train == 0).sum())
    positives = int((y_train == 1).sum())
    if positives == 0:
        raise ValueError("Training requires positive samples.")
    return {
        "classifier__max_depth": [3, 5],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__scale_pos_weight": [1.0, negatives / positives],
    }


def tune_xgboost(model, X_train, y_train, param_grid=None):
    """Search on training folds only, then refit on all training rows."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        model, param_grid if param_grid is not None else default_grid(y_train),
        scoring="average_precision", cv=cv, refit=True, n_jobs=1,
        error_score="raise", return_train_score=False,
    )
    with threadpool_limits(limits=2):
        search.fit(X_train, y_train)
    return search


def run_benchmark(
    data, manifest, metadata: dict, tracking_dir: Path, model_dir: Path,
    report_dir: Path, param_grid=None,
):
    experiment_id = configure_tracking(tracking_dir)
    benchmark_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    models_path = model_dir / benchmark_id
    reports_path = report_dir / benchmark_id
    models_path.mkdir(parents=True)
    reports_path.mkdir(parents=True)
    train_ids = manifest.loc[manifest.split == "train", "row_id"].to_numpy()
    val_ids = manifest.loc[manifest.split == "validation", "row_id"].to_numpy()
    X_train = data.iloc[train_ids][FEATURES]
    y_train = data.iloc[train_ids][TARGET]
    X_val = data.iloc[val_ids][FEATURES]
    y_val = data.iloc[val_ids][TARGET]

    models = build_models()
    models["xgboost"] = make_xgboost(models["logistic_regression"].named_steps["preprocess"])
    fitted = {}
    records = []
    versions = {name: version(name) for name in PACKAGE_NAMES}
    predictions = pd.DataFrame({"row_id": val_ids, TARGET: y_val.to_numpy()})

    for name, model in models.items():
        print(f"Training {name}...", flush=True)
        with mlflow.start_run(run_name=f"{benchmark_id}-{name}") as run:
            started = time.perf_counter()
            cv_score = None
            search_params = {}
            if name == "xgboost":
                search = tune_xgboost(model, X_train, y_train, param_grid)
                model = search.best_estimator_
                cv_score = float(search.best_score_)
                search_params = search.best_params_
                cv_results = reports_path / "xgboost_cv_results.csv"
                pd.DataFrame(search.cv_results_).to_csv(cv_results, index=False)
                mlflow.log_artifact(str(cv_results), artifact_path="evaluation")
                mlflow.log_metric("cv_average_precision", cv_score)
            else:
                with threadpool_limits(limits=2):
                    model.fit(X_train, y_train)
            seconds = time.perf_counter() - started

            with threadpool_limits(limits=2):
                probability = model.predict_proba(X_val)[:, list(model.classes_).index(1)]
            metrics = evaluate(y_val, probability)
            predictions[name + "_probability"] = probability
            model_file = models_path / f"{name}.joblib"
            joblib.dump(model, model_file)

            mlflow.set_tags({
                "benchmark_id": benchmark_id,
                "model_name": name,
                "dataset_sha256": metadata["dataset_sha256"],
                "evaluation_partition": "validation",
                "test_evaluated": "false",
                "algorithm_tuned": str(name == "xgboost").lower(),
            })
            params = model.named_steps["classifier"].get_params(deep=False)
            mlflow.log_params({f"classifier.{key}": str(value) for key, value in params.items()})
            mlflow.log_params({
                "seed": SEED, "train_rows": len(X_train), "validation_rows": len(X_val),
                "threshold": 0.5, "cv_folds": 3 if name == "xgboost" else 0,
            })
            mlflow.log_metrics({"val_" + key: float(value) for key, value in metrics.items()})
            mlflow.log_metric("training_seconds_including_search", seconds)
            mlflow.log_dict(versions, "environment/package_versions.json")
            mlflow.log_dict(metadata, "data/split_metadata.json")
            mlflow.log_dict(search_params, "evaluation/best_parameters.json")
            mlflow.log_artifact(str(model_file), artifact_path="pipeline")
            fitted[name] = (model, run.info.run_id, model_file)
            records.append({
                "model": name, **metrics, "cv_average_precision": cv_score,
                "training_seconds_including_search": seconds, "run_id": run.info.run_id,
            })

    table = pd.DataFrame(records).sort_values(
        ["average_precision", "model"], ascending=[False, True]
    ).reset_index(drop=True)
    table.to_csv(reports_path / "validation_metrics.csv", index=False)
    predictions.to_csv(reports_path / "validation_predictions.csv", index=False)

    candidate = table.loc[table.model != "dummy"].iloc[0]
    candidate_name = str(candidate["model"])
    pipeline, run_id, model_file = fitted[candidate_name]

    # Publish the best validation candidate in MLflow's model format so the
    # next phase can register it, without promoting or serving it yet.
    example = X_train.iloc[:3].copy()
    signature = infer_signature(example, pipeline.predict(example))
    with mlflow.start_run(run_id=run_id):
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=signature,
            input_example=example,
            serialization_format="cloudpickle",
            pip_requirements=[f"{key}=={val}" for key, val in versions.items()],
        )
        mlflow.set_tag("benchmark_candidate", "true")

        selection = {
            "benchmark_id": benchmark_id,
            "experiment_id": experiment_id,
            "candidate": candidate_name,
            "candidate_run_id": run_id,
            "candidate_model_uri": model_info.model_uri,
            "candidate_pipeline_path": str(model_file.relative_to(model_dir)),
            "selection_metric": "average_precision",
            "validation_average_precision": float(candidate["average_precision"]),
            "evaluation_partition": "validation",
            "dataset_sha256": metadata["dataset_sha256"],
            "test_evaluated": False,
            "threshold": 0.5,
            "note": "Candidate only. No production approval, threshold tuning, calibration or test evaluation.",
        }
        (reports_path / "selection.json").write_text(
            json.dumps(selection, indent=2) + "\n", encoding="utf-8"
        )
        mlflow.log_artifact(str(reports_path / "validation_metrics.csv"), artifact_path="benchmark")
        mlflow.log_artifact(str(reports_path / "selection.json"), artifact_path="benchmark")

    # A unique directory preserves every historical benchmark. "latest" is
    # updated only after a successful complete run.
    (report_dir / "latest_selection.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )
    return table, selection


def main():
    data, manifest, metadata = load_or_create_split(MODEL_PATH, SPLIT_DIR)
    metrics, selection = run_benchmark(
        data, manifest, metadata, TRACKING_DIR, MODEL_DIR, REPORT_DIR
    )
    columns = [
        "model", "accuracy", "precision", "recall", "f1",
        "average_precision", "roc_auc", "fp", "fn",
    ]
    print("\nVALIDATION RESULTS (threshold = 0.5)")
    print(metrics[columns].to_string(index=False, float_format=lambda n: f"{n:.3f}"))
    print(f"\nBenchmark ID: {selection['benchmark_id']}")
    print(f"Candidate: {selection['candidate']}")
    print(f"Candidate average precision: {selection['validation_average_precision']:.4f}")
    print(f"MLflow model URI: {selection['candidate_model_uri']}")
    print("The test split has not been scored.")
    print(f"Reports: {REPORT_DIR / selection['benchmark_id']}")
    print(f"Tracking database: {TRACKING_DIR / 'mlflow.db'}")


if __name__ == "__main__":
    main()
