# Phase 09 — CI and optional fixture delivery

The automatic workflow runs on pushes and pull requests (also manually).
It installs Python 3.11 and the selected CI dependency versions, checks
the repository index for known unwanted paths, compiles source, runs the
full unittest suite, builds the existing Dockerfile with a synthetic XGBoost
fixture, waits for health, checks non-root operation and tests the HTTP API.
An ephemeral random API key is masked in logs and passed at runtime.
Small test evidence is retained as a GitHub Actions artifact for seven days.

The runner does NOT download UCI, pull DVC data, use the real serving bundle,
or read the local MLflow tracking database. Integration tests involving
training, holdout evaluation, registration and export use synthetic data and
temporary isolated directories. The CI build context is outside the checkout,
and the fixture is explicitly marked unregistered and not production approved.

## Local preflight (PowerShell)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_ci_fixture.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_git_safety.py -v
git status --short
```

Do not install requirements-ci.txt into the original environment: it is intended
for a clean hosted runner. Stage the source, tests, documentation, workflow,
Docker config and requirements (including any earlier uncommitted phase files).
The example CSV is synthetic input and must be tracked. Never stage all files
blindly. Review staged names and content, then run the path preflight.

```powershell
git add -- .github src tests scripts Dockerfile .dockerignore compose.yaml PHASE_*.md requirements*.txt
git add -f -- examples/sensor_batch.csv
git diff --cached --name-only
py -3.11 -m src.git_safety
```

The preflight is a path allow/deny heuristic, not a secret or history scanner.
If it fails, do not push; inspect the listed paths. Review prior commits and
staged content (git diff --cached) for secrets before publishing, especially if
the repository is public. Keep API keys, raw data, .venv, tracking files, model
artifacts and reports local. DVC pointers may be committed separately after
checking configuration and local paths.

When satisfied, commit and push to the desired branch:

```powershell
git commit -m "Add fixture-based MLOps CI and gated container delivery"
git push -u origin HEAD
```

On GitHub open repository > Actions > MLOps CI and Fixture Delivery.
A successful automatic run shows green **Unit tests and Linux container
smoke test**. The optional delivery job is skipped; that is expected.
Download the ci-evidence artifact if you want the test log, smoke result
and synthetic manifest. Consider enabling required status checks for main
after the first successful run; this ZIP does not change repository settings.

## Optional manual delivery (not automatic production deployment)

Only if you want a package in GHCR and your account/repo/package permissions
allow it: on the Actions page select Run workflow, main branch, enable
publish_fixture. The verify job must pass first; the delivery runner then
builds and tests its own image before pushing that exact image using its
short-lived GITHUB_TOKEN. Image name:
`ghcr.io/<owner>/<repository>-ci-fixture:sha-<commit-sha>`
(in lowercase for the owner/repository). This publishes only generated
fixture weights, never the actual release. GitHub package access and
visibility depend on account settings; inspect the resulting package.
No separate personal access token is required for a permitted repo-linked
package. Package storage and workflow minutes may count toward account
limits. The default is not to publish. The workflow does not run on a
production server and never promotes a candidate.

## Scope and reproducibility

The primary ML dependencies and MLflow match the validated local stack.
Additional dependencies, action major tags, runner image and the Docker base
tag are not fully locked by digest; a future change may affect resolution.
CI runs on a hosted Linux runner; Windows developer tests remain separate.
Prefect flow execution was validated in Phase 08 on Windows, and the CI suite
covers the local orchestration core, not a live Prefect server.
Actual GitHub Actions / Docker execution is to be validated on GitHub.
