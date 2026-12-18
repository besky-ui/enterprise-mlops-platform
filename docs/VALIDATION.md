# Demonstration validation record

This record summarizes the developer's reported local runs and the earlier
GitHub Actions result. It is observational evidence, not an independent audit
or a performance guarantee. Dates and results refer to the December 2026
portfolio exercise. Raw logs, generated model artifacts and secrets remain local.

## Baseline data and training

- 10,000 observations; 339 positive and 9,661 negative labels.
- Stratified train/validation/test: 6,000/2,000/2,000 rows and 203/68/68 positives.
- Dataset snapshot checked with SHA-256. Seed: 42.
- Dummy validation AP: 0.034; initial HistGradientBoosting validation AP: 0.696.
- Baseline model selection was validation-only; the test partition was reserved.

Refer to the local release workflow records for the later registered candidate's
actual held-out metrics. No final test metrics are inferred from the baseline.

## Deployment smoke test

The reference sample produced:

| Field | Observed value |
| --- | --- |
| Model | ai4i-machine-failure-classifier |
| Version | 1 |
| Failure score | 0.000236805877648 |
| Threshold | 0.149586632848 |
| Predicted failure | False |
| Production approved | False |

All seven checks passed under Docker Compose and the later Kubernetes deployment:

1. Health and model readiness.
2. Missing and invalid credentials rejected.
3. Deployed release metadata matches local manifest.
4. Windows/Linux reference prediction agrees within tolerance.
5. Single prediction and threshold.
6. Batch prediction agrees with single prediction.
7. Invalid payloads rejected.

Both runtime identity checks reported UID/GID 10001 (mlops). The observed
reference score is only one sample, not a measure of model quality.

## Orchestration and integration

Prefect UI showed two completed batch-related flow runs and eight completed tasks.
The development-training flow completed verification of the training/validation
partitions, four baseline fits and a development quality gate. It reported
validation AP 0.6963 versus dummy AP 0.0340; it did not export test rows,
alter the model registry or approve deployment.

The earlier Phase 9 GitHub Actions run was green at commit fb502f6. Its fixture
build uses synthetic inputs and an unregistered model. That result does not
certify later commits; rerun CI after adding Phases 10, 11 and final documentation.

## Monitoring and data drift

The Compose demo generated 30 batch requests with 180 sensor rows and 60 flagged
predictions. The Grafana dashboard displayed 183 scored rows, including smoke-test
traffic. The flagged count is a decision-rule output, not confirmed failures.

The shifted drift window used 6,000 training reference rows and 500 synthetic
monitoring rows. The reported PSI values were:

| Feature | PSI | Reported status |
| --- | ---: | --- |
| type | 1.1530 | high |
| air_temperature_k | 5.5824 | high |
| process_temperature_k | 0.0292 | stable |
| rotational_speed_rpm | 2.3138 | high |
| torque_nm | 1.3048 | high |
| tool_wear_min | 0.0131 | stable |

Four deliberately shifted features were identified; the other two remained stable.
These results demonstrate the detector on simulated shifts only. They do not
establish model degradation, real industrial drift or a rate of false alarms.

## Kubernetes and Terraform

- The dedicated kind control-plane reported Ready.
- All five local helper and Git-safety tests passed.
- Terraform initial plan: two additions; apply completed, including the API
  Deployment creation in seven seconds. Rollout reported successful.
- Deployment smoke test passed and the API process reported non-root UID 10001.
- Terraform scale plan: one in-place change from one to two replicas, no resource
  additions or destructions. Change completed in seven seconds.
- Both replica Pods became 1/1 Ready and Running with zero restarts.
- A deliberate deletion of one Pod was followed by a newly named replacement.
  The surviving Pod and replacement both reported 1/1 Running, zero restarts.

This confirms controller-driven recovery of the desired pod count on a single
local node. It does not prove uninterrupted traffic during the deletion
or availability across node failures. The earlier smoke test occurred before
the deliberate deletion; rerun it after restoring the port-forward if desired.
The final verification also checks Terraform for a no-change plan with
`replicas=2`.

## Portfolio interpretation

The project demonstrates the practical integration of ML lifecycle stages and
serving infrastructure in a controlled local environment. Claims about real-world
model quality, SLOs, security certification, cloud operations, automated autoscaling
and production readiness are outside the observed record.
