# Phase 10 — Operational monitoring and feature drift

The trained/registered AI4I candidate, decision threshold, serving bundle and
reserved holdout are unchanged. This update replaces src/api.py with the same
API contract plus bounded, thread-safe Prometheus metric exposition. No new
Python dependency and no new model artifact is needed by the real API or CI.
The separate monitoring Compose file extends (does not replace) phase 07.

## Start (PowerShell, repo root, Docker Desktop running)

Before starting the monitoring stack, create its first drift report using the
existing immutable training snapshot and split. No data is re-downloaded,
no model is retrained, and the only output is aggregate feature statistics.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_monitoring.py -v
.\.venv\Scripts\python.exe -m src.drift baseline
```

Set separate strong runtime credentials. Keep the Grafana credential privately
in your password manager, as Grafana persists the initial administrator
password in a named volume. Setting a new environment value alone does not
change an existing administrator account.

```powershell
$env:MLOPS_API_KEY = py -3.11 -c "import secrets; print(secrets.token_hex(32))"
$env:GRAFANA_ADMIN_PASSWORD = py -3.11 -c "import secrets; print(secrets.token_hex(24))"
docker compose -f compose.yaml -f compose.monitoring.yaml up --build -d --wait
docker compose -f compose.yaml -f compose.monitoring.yaml ps
```

Services are exposed only on your host's loopback interface:

- API metrics: http://127.0.0.1:8000/metrics (aggregate data, no auth)
- Prometheus scrape targets: http://127.0.0.1:9090/targets
- Grafana UI: http://127.0.0.1:3000
- Dashboard: http://127.0.0.1:3000/d/enterprise-mlops-monitoring

Log into Grafana as admin. To use the initial password without printing it:
`Set-Clipboard -Value $env:GRAFANA_ADMIN_PASSWORD`. Store it privately.
Do not share the password, API key or docker compose config/inspect outputs.
The drift exporter is accessible only inside the Compose network.

The first image pulls may take a few minutes. If the browser is not ready
immediately, allow Grafana and Prometheus to initialize and check logs.
Prometheus targets should both show UP. Grafana provisions a Prometheus
data source and a read-only dashboard automatically.

## Smoke test and metrics

```powershell
py -3.11 -m src.docker_smoke --expected-score 0.00023680587764829397
py -3.11 -m src.monitoring_demo --requests 30
```

The smoke test deliberately includes 401 and 422 responses. The traffic
generator scores 30 requests of 6 synthetic rows each, with a short delay.
Wait at least 10 seconds for Prometheus scrapes, then inspect Grafana.

API metrics track only known v1 route templates, HTTP status, cumulative
latency histogram, process-local successful sensor-row prediction counts
and model-loaded status. Scoring a batch of 6 rows counts as one request and
six sensor rows. No payloads, API keys, request IDs, user identifiers or
individual scores enter Prometheus. Metrics and health probes are not
counted as v1 traffic; counters reset when the API process restarts.

## Data drift

The baseline window is a deterministic sample of the existing TRAIN data,
not an independent performance test. The shifted window is a synthetic
stress test based on the same sample (higher air temperature and torque,
lower rotational speed, changed product mix), without simulated outcomes.

```powershell
Start-Sleep -Seconds 10
.\.venv\Scripts\python.exe -m src.drift shifted
```

Wait for a scrape and compare the current dashboard against its history.
A separate feature-only CSV can be monitored locally:

```powershell
.\.venv\Scripts\python.exe -m src.drift external --csv "path-to-your-sensor-window.csv"
```

The report uses PSI (Population Stability Index) over training-reference
quantile bins for numeric features, L/M/H for the categorical feature, and
0.5 pseudocount smoothing. Extreme values fall into outer bins. At least 100
rows are required. The 0.10/0.25 moderate/high thresholds are educational
heuristics, not calibrated statistical alarm rules. Drift does not establish
model degradation or causal effects. Labels are necessary for actual model
performance monitoring. No model promotion, retraining or test rescoring
is triggered. A report timestamp and scenario identify the latest window;
the exporter exposes readiness=0 if no valid report is found.

Reports under reports/monitoring contain aggregate counts, not raw training
observations. The directory is mounted read-only into the exporter.
Prometheus retains local time series for seven days or its 256 MB retention
target (whichever limit is reached); Grafana and Prometheus state use named
volumes. This is a localhost-only portfolio setup, not a production service.
Metrics are accessible locally without API authentication; a production
deployment should restrict access, use TLS, secret storage and monitored
alert rules. There is no automatic alert notification or continuous collection
of real-world data in this phase. Image tags are versioned but not digest
pinned. Prefect is not required to run these services.

## Stop

```powershell
docker compose -f compose.yaml -f compose.monitoring.yaml down
Remove-Item Env:MLOPS_API_KEY -ErrorAction SilentlyContinue
Remove-Item Env:GRAFANA_ADMIN_PASSWORD -ErrorAction SilentlyContinue
```

Do not add -v if you want to preserve the dashboards' local state and metrics.
Use the same session for Compose commands; interpolation requires both runtime
environment variables. If credentials were lost, generate temporary values
for shutdown only. For restart, generate a new API key but use the stored
Grafana administrator password. Do not commit credential values, reports or
local model artifacts. The existing GitHub workflow discovers the new tests
when source, monitoring configuration and tests are committed.
