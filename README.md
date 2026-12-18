# Enterprise MLOps Platform

**An end-to-end machine learning engineering portfolio project for machine-failure classification.**

A reproducible, local-first pipeline that takes a synthetic industrial sensor dataset through
data validation, model development, experiment tracking, release management, authenticated
inference, containerization, workflow orchestration, CI and operational monitoring to
Terraform-managed Kubernetes deployment.

**Status:** local demonstration implemented and exercised through all 11 phases. The model is
a registered demonstration candidate, **not approved for production**. No paid cloud services,
real industrial data or public inference endpoint are required.

## Architecture

```mermaid
flowchart TD
    A["UCI AI4I dataset"] --> B["Ingestion and quality checks"]
    B --> C["Hashed stratified split / DVC"]
    C --> D["Train + validation: sklearn / XGBoost"]
    D --> E["MLflow experiments / validation selection"]
    E --> F["Frozen F2 threshold"]
    C --> G["Reserved test partition"]
    F --> H["One-time held-out evaluation"]
    G --> H
    H --> I["MLflow candidate registry"]
    I --> J["Verified portable serving bundle"]
    J --> K["Non-root FastAPI image"]
    K --> L["Docker Compose"]
    K --> M["kind Kubernetes Deployment + Service"]
    N["Terraform"] --> M
    O["Prefect batch inference"] --> L
    P["Prefect development training"] --> D
    L --> Q["Prometheus / Grafana"]
    C --> R["PSI feature-drift report"]
    R --> Q
    S["GitHub Actions: isolated synthetic fixture"] -.-> K
```

The two serving environments are separate local deployment targets for the same image.
Compose hosts the monitoring stack; Kubernetes exercises declarative serving, scaling
and recovery. CI builds a separate synthetic-only image using the serving contract,
not the registered candidate.

## Model development

The [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i)
contains 10,000 synthetic observations with six modeling features: product type,
air temperature, process temperature, rotational speed, torque and tool wear.
The binary target is machine failure. Secondary failure labels and IDs are excluded
from the model input to avoid leakage.

| Dataset check | Observed value |
| --- | ---: |
| Rows | 10,000 |
| Features | 6 |
| Missing values / duplicate rows | 0 / 0 |
| Failure labels | 339 (3.39%) |
| Train / validation / test rows | 6,000 / 2,000 / 2,000 |

The Phase 2 baseline benchmark illustrates why accuracy is misleading in an imbalanced
classification problem. All values below are **validation** metrics at threshold 0.5,
rounded as reported; these are not final held-out metrics.

| Baseline | Accuracy | Precision | Recall | F1 | Average precision | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy | 0.966 | 0.000 | 0.000 | 0.000 | 0.034 | 0.500 |
| Logistic regression | 0.826 | 0.142 | 0.824 | 0.243 | 0.368 | 0.879 |
| Random forest | 0.972 | 0.594 | 0.559 | 0.576 | 0.614 | 0.963 |
| HistGradientBoosting | 0.966 | 0.495 | 0.706 | 0.582 | 0.696 | 0.977 |

Later stages add XGBoost tuning with stratified cross-validation, MLflow experiment
logging, validation-based F2 threshold selection and a guarded held-out evaluation
before registration. The saved local release records contain the final evaluation.
They are not published as part of this source-only repository. The baseline results
above must not be confused with the registered model's final test performance.

## Demonstrated engineering outcomes

| Capability | Observed evidence |
| --- | --- |
| Deployment parity | Windows and Linux reference prediction agreed within tolerance: score ~0.000236805878, threshold ~0.149586632848 |
| Inference contract | All seven smoke checks passed under Docker and Kubernetes, including API-key rejection, metadata, input validation, single and batch prediction |
| Container hardening | Runtime identity UID/GID 10001, read-only root configuration, capabilities dropped |
| Workflow orchestration | Completed development-training run and completed batch-inference runs in Prefect |
| Continuous integration | Earlier Phase 9 GitHub Actions run passed; the workflow tests isolated fixtures rather than exposing the candidate model or training dataset |
| Operational monitoring | 30 batch requests, 180 demo sensor rows, 60 flagged predictions; Prometheus and Grafana dashboard |
| Data drift | Synthetic shift detected in all four deliberately shifted features; both unshifted features remained stable |
| Infrastructure as Code | Terraform applied one Deployment and one ClusterIP Service successfully |
| Manual horizontal scaling | Terraform changed one to two replicas; both became ready |
| Self-healing | After deliberately deleting a Pod, Kubernetes created a replacement and restored two ready replicas |

See [validation evidence and limitations](docs/VALIDATION.md) for the recorded observations
and their interpretation.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Data and ML | Python 3.11, pandas, NumPy, scikit-learn, XGBoost |
| Experiment and release management | MLflow, local SQLite tracking, fingerprinted serving bundle |
| Data versioning | DVC, local data remote |
| API and deployment | FastAPI, Pydantic, Uvicorn, Docker, Docker Compose |
| Orchestration | Prefect |
| Verification and delivery | Python unittest, GitHub Actions, optional synthetic-fixture GHCR publish |
| Observability | Prometheus, Grafana, Population Stability Index (PSI) |
| Infrastructure | Kubernetes (kind), kubectl, Terraform |

## Reproduce the workflow

The reference environment uses Windows PowerShell, Python 3.11 and Docker Desktop
Linux containers. Keep Prefect in its separate virtual environment. Follow the phases
in order when creating a **fresh** demonstration workspace; do not re-run model
selection or scoring of the real reserved holdout when operating an existing release.

| Phase | Guide |
| --- | --- |
| 1 | [Ingestion and EDA](PHASE_01.md) |
| 2 | [Stratified split and baseline training](PHASE_02.md) |
| 3 | [XGBoost and MLflow experiments](PHASE_03.md) |
| 4 | [Decision threshold, held-out evaluation and model registry](PHASE_04.md) |
| 5 | [DVC and portable serving bundle](PHASE_05.md) |
| 6 | [Authenticated FastAPI model serving](PHASE_06.md) |
| 7 | [Docker serving and parity tests](PHASE_07.md) |
| 8 | [Prefect development / batch flows](PHASE_08.md) |
| 9 | [GitHub Actions CI and fixture delivery](PHASE_09.md) |
| 10 | [Prometheus, Grafana and drift monitoring](PHASE_10.md) |
| 11 | [Local Kubernetes and Terraform](PHASE_11.md) |

### Run the API after a local candidate bundle exists

From the repository root, use the previously exported and verified candidate bundle
under `artifacts/serving_bundle/` (not supplied in Git):

```powershell
$env:MLOPS_API_KEY = py -3.11 -c "import secrets; print(secrets.token_hex(32))"
docker compose up --build -d --wait
py -3.11 -m src.docker_smoke
```

Open [Swagger UI](http://127.0.0.1:8000/docs). Protected routes use an
`X-API-Key` header. Do not paste the credential into an issue, chat or commit.

| Method | Route | Purpose |
| --- | --- | --- |
| GET | /health | Model readiness |
| GET | /metrics | Aggregate local operational metrics |
| GET | /v1/model | Release metadata |
| POST | /v1/predict | Single sensor-row inference |
| POST | /v1/predict/batch | Batch inference |

Example request body for the single prediction route:

```json
{
  "type": "M",
  "air_temperature_k": 298.1,
  "process_temperature_k": 308.6,
  "rotational_speed_rpm": 1551,
  "torque_nm": 42.8,
  "tool_wear_min": 0
}
```

Scores are **uncalibrated**. The frozen validation-derived threshold determines the
binary decision; a score is not an established probability of future failure.

For monitoring use the Compose overlay in Phase 10. For Kubernetes stop the
Compose stack to free port 8000 and follow Phase 11. The bootstrap loads the
verified local image into kind. Terraform manages the API Deployment and Service;
the local bootstrap manages the namespace and runtime Secret separately.

### Review and verification without the candidate model

The GitHub Actions workflow runs fixture-based tests on a clean Linux runner
and tests the real serving interface with an isolated synthetic model.
The optional manual container publishing workflow delivers only that synthetic
fixture, never the actual candidate. See [the CI definition](.github/workflows/ci.yml)
and [Phase 9](PHASE_09.md). A fresh full end-to-end candidate run requires the
dataset and locally generated artifacts; cloning this repo is intentionally not
equivalent to obtaining a trained model.

## Repository layout

```text
src/                  Ingestion, training, experiments, release, serving, flows
tests/                Unit and fixture-based integration tests
examples/             Synthetic inference input
scripts/              CI fixture container verification
monitoring/           Prometheus, Grafana provisioning and drift exporter
infra/local-k8s/       Terraform configuration for kind Kubernetes
.github/workflows/     CI and optional fixture delivery
docs/                 Evidence and limitations
PHASE_*.md             Step-by-step implementation guides
```

Generated datasets, model files, tracking DBs, reports, credentials, Terraform
state and local kubeconfigs are intentionally kept out of the repository.
Dependency lock files and reviewed DVC pointers can be tracked where available.

## Scope and limitations

- Synthetic, randomly partitioned data; no claim of prospective failure forecasting
  or real-world predictive maintenance effectiveness.
- Uncalibrated scores; the registry entry explicitly remains a candidate.
- PSI monitors input distributions, not the model's actual predictive performance.
  Drift thresholds are educational heuristics, not a validated alarm policy.
- Kubernetes uses a single local node, manual replica scaling and loopback
  port-forwarding. This is not a high-availability cluster or an autoscaling/load
  benchmark. The monitoring stack remains in Compose.
- No production identity provider, TLS, remote state backend, managed secrets,
  public registry for the candidate, or cloud deployment is included.
- Local checksums verify integrity, not provenance. Only load project-generated
  trusted serialized models. Treat secrets, kubeconfigs and Terraform state as
  private even though the API Secret is not managed in Terraform.
