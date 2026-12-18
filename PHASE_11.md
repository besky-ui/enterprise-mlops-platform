# Phase 11 – Local Kubernetes and Terraform

## Goal

Deploy the exact locally tested Phase 10 serving image to a dedicated
single-node kind cluster. Terraform owns only the API Deployment and
ClusterIP Service. The cluster, namespace and API Secret are prepared
separately. This avoids provisioning cloud resources or uploading the
real model. Compose remains the working monitoring environment; this
phase does not migrate Prometheus, Grafana, Prefect or MLflow to Kubernetes.

## Windows / PowerShell quick start

Start Docker Desktop (Linux containers). First stop the Phase 10
Compose stack using the same shell variables; without -v, named
volumes remain. If the original variables are absent, use temporary
values solely for the shutdown command:

```powershell
cd "$HOME\Documents\GitHub\enterprise-mlops-platform"
if (-not $env:MLOPS_API_KEY) { $env:MLOPS_API_KEY = 'temporary-stop-only-value' }
if (-not $env:GRAFANA_ADMIN_PASSWORD) { $env:GRAFANA_ADMIN_PASSWORD = 'temporary-stop-only-value' }
docker compose -f compose.yaml -f compose.monitoring.yaml down
docker image inspect enterprise-mlops-platform:phase10 --format '{{.Id}}'
```

If the inspected image is missing, rebuild it with the existing Compose
configuration before bootstrapping (the exported model bundle must exist).
Do not prune images or delete volumes.

Install any missing CLIs, then open a fresh PowerShell:

```powershell
winget install -e --id Kubernetes.kind
winget install -e --id Kubernetes.kubectl
winget install -e --id Hashicorp.Terraform
kind version
kubectl version --client
terraform version
```

Use Terraform >=1.8 and <2.0. The Kubernetes provider is constrained
to the 3.5 patch series; commit the generated dependency lock file,
not the downloaded provider or state. kind downloads its default
node image. Network access to package registries and the kind image
registry may be needed. This is a local demo, not a pinned node-image
supply-chain deployment.

Extract this ZIP into the root of the existing repository, replacing the
two Git safety files. Run the tests:

```powershell
cd "$HOME\Documents\GitHub\enterprise-mlops-platform"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_k8s_local.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_git_safety.py -v
$env:MLOPS_API_KEY = py -3.11 -c "import secrets; print(secrets.token_hex(32))"
py -3.11 -m src.k8s_local bootstrap
```

The bootstrap refuses nonlocal Docker sockets and verifies the dedicated
loopback Kubernetes endpoint. It loads a tag derived from the image ID
into kind, creates the namespace and submits the Secret via standard input.
Do not show or copy the actual key to chat. Kubernetes Secret base64 data is
not encryption; the cluster administrators can read it. The local kubeconfig
is outside the repository. Never upload it. A fresh bootstrap will refuse to
change the key if the API Deployment is already present; reuse the same
shell/key or tear down the Terraform resources before bootstrapping again.

Copy the two TF_VAR lines that bootstrap prints into the same terminal.
Then execute:

```powershell
terraform -chdir=infra/local-k8s init
terraform -chdir=infra/local-k8s fmt
terraform -chdir=infra/local-k8s validate
terraform -chdir=infra/local-k8s plan -out=tfplan
```

Check that the plan has precisely two additions (the Deployment and
ClusterIP Service) on the initial run. Apply the saved plan:

```powershell
terraform -chdir=infra/local-k8s apply tfplan
kubectl --kubeconfig "$env:TF_VAR_kubeconfig_path" --context kind-mlops-local -n enterprise-mlops get pods,svc
kubectl --kubeconfig "$env:TF_VAR_kubeconfig_path" --context kind-mlops-local -n enterprise-mlops rollout status deployment/ai4i-api --timeout=180s
kubectl --kubeconfig "$env:TF_VAR_kubeconfig_path" --context kind-mlops-local -n enterprise-mlops exec deployment/ai4i-api -- id
```

Open a second PowerShell for local access to the internal Service:
```powershell
kubectl --kubeconfig (Join-Path $env:LOCALAPPDATA "enterprise-mlops-platform\kind-kubeconfig.yaml") --context kind-mlops-local -n enterprise-mlops port-forward --address 127.0.0.1 service/ai4i-api 8000:8000
```

Leave it running. In the original PowerShell (with the fresh key):
```powershell
py -3.11 -m src.docker_smoke --expected-score 0.00023680587764829397
```

The reused smoke test checks the same HTTP interface, not Docker itself.
The score, threshold and non-approved portfolio release metadata must
agree. The test can be rerun after replacing the forwarded Pod. For
Swagger UI open http://127.0.0.1:8000/docs.

## Optional scaling, recovery and Terraform drift

```powershell
terraform -chdir=infra/local-k8s apply -var="replicas=2"
kubectl --kubeconfig "$env:TF_VAR_kubeconfig_path" --context kind-mlops-local -n enterprise-mlops get pods
```

Confirm two ready pods. Delete one of those pods by its exact name to see
the Deployment controller recreate it (do not delete the namespace or
Deployment). If the port-forward exits, restart it in the second terminal.
A Service is a stable cluster endpoint, but port-forward chooses a pod;
this exercise is not a load-balancing benchmark. Both pods share one
physical Docker Desktop host, so they do not demonstrate multi-node HA.
Plain 'terraform plan' defaults back to one replica, so pass the same
replicas variable when you want to retain two.

## Stop safely

Stop the port-forward with Ctrl+C. In the original terminal:
```powershell
terraform -chdir=infra/local-k8s destroy
kind delete cluster --name mlops-local
Remove-Item Env:MLOPS_API_KEY -ErrorAction SilentlyContinue
Remove-Item Env:TF_VAR_image -ErrorAction SilentlyContinue
Remove-Item Env:TF_VAR_kubeconfig_path -ErrorAction SilentlyContinue
```
Review the destroy plan; expect only the two managed resources.
Deleting the explicitly named kind cluster removes its Kubernetes
resources including the Secret. It does not remove Compose's named volumes
or the Phase 10 Docker image. Keep Docker Desktop running until teardown
finishes. The dedicated kubeconfig may remain outside the repo after the
cluster is gone; treat it as private or remove that specific file when done.

## Limitations and evidence

The Python helper and Git path checks have unit tests. Terraform validation
and a live kind rollout are to be run on the Windows laptop. No paid
cloud, public endpoint, remote image registry, GPU, retraining, test-set
rescoring, or automated approval is involved. Kubernetes health probes
use the app's /health route; API startup must finish loading the model
before the server accepts requests. The root filesystem is read-only except
for a memory-backed /tmp. A fixed 1 GiB container limit and 2 CPU limit
are initial demo values, not measured capacity targets. TLS, production
identity, network policies, central secret management, multi-node HA and
remote state are outside this local phase. Do not place keys in Terraform
variables or state; commit only reviewed configuration, lock file and tests.
