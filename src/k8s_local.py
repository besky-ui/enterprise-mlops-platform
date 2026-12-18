"""Prepare an isolated, local kind cluster for a Terraform-managed API."""
import argparse
import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path

CLUSTER = "mlops-local"
CONTEXT = "kind-" + CLUSTER
NAMESPACE = "enterprise-mlops"
SOURCE_IMAGE = "enterprise-mlops-platform:phase10"
TARGET_PREFIX = "enterprise-mlops-platform:k8s-"


def child_env():
    return {k: v for k, v in os.environ.items() if k.upper() not in {"MLOPS_API_KEY", "GRAFANA_ADMIN_PASSWORD"}}


def run(args, *, capture=False, stdin=None):
    return subprocess.run(args, check=True, env=child_env(), text=True, input=stdin,
                          stdout=subprocess.PIPE if capture else None,
                          encoding="utf-8").stdout


def get_kubeconfig():
    # Kubeconfig holds private cluster credentials: keep it OUTSIDE Git.
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share"))
    return base / "enterprise-mlops-platform" / "kind-kubeconfig.yaml"


def image_tag(image_id):
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
        raise ValueError("Invalid Docker image SHA-256.")
    return TARGET_PREFIX + image_id[7:19]


def secret_manifest(key):
    if len(key) < 16:
        raise ValueError("Generate MLOPS_API_KEY in the same PowerShell session.")
    return {
        "apiVersion": "v1", "kind": "Secret",
        "metadata": {"name": "mlops-api-key", "namespace": NAMESPACE},
        "type": "Opaque",
        "data": {"MLOPS_API_KEY": base64.b64encode(key.encode("utf-8")).decode("ascii")},
    }


def kubectl(kubeconfig, *args, capture=False, stdin=None):
    return run(["kubectl", "--kubeconfig", str(kubeconfig), "--context", CONTEXT, *args],
               capture=capture, stdin=stdin)


def namespace_manifest():
    return {"apiVersion": "v1", "kind": "Namespace",
            "metadata": {"name": NAMESPACE, "labels": {"app.kubernetes.io/part-of": "enterprise-mlops"}}}


def bootstrap():
    key = os.environ.get("MLOPS_API_KEY", "")
    secret = secret_manifest(key)
    # Explicit Docker context checks prevent loading into a nonlocal engine.
    if os.environ.get("DOCKER_HOST"):
        raise RuntimeError("Unset DOCKER_HOST before using this local-only bootstrap.")
    docker_context = run(["docker", "context", "show"], capture=True).strip()
    if docker_context not in {"desktop-linux", "default"}:
        raise RuntimeError("Select your local Docker Desktop Linux engine before continuing.")
    endpoint = run(["docker", "context", "inspect", docker_context, "--format", "{{.Endpoints.docker.Host}}"], capture=True).strip().lower()
    if not (endpoint.startswith("npipe:////./pipe/") or endpoint.startswith("unix:///")):
        raise RuntimeError("Refusing a Docker endpoint that is not a local socket.")
    os_type = run(["docker", "info", "--format", "{{.OSType}}"], capture=True).strip()
    if os_type != "linux":
        raise RuntimeError("Docker Linux containers are required.")
    image_id = run(["docker", "image", "inspect", SOURCE_IMAGE, "--format", "{{.Id}}"], capture=True).strip()
    image = image_tag(image_id)
    config = get_kubeconfig()
    config.parent.mkdir(parents=True, exist_ok=True)
    clusters = run(["kind", "get", "clusters"], capture=True).splitlines()
    if CLUSTER in clusters:
        print("Existing local kind cluster found; exporting its dedicated kubeconfig.")
        run(["kind", "export", "kubeconfig", "--name", CLUSTER, "--kubeconfig", str(config)])
    else:
        run(["kind", "create", "cluster", "--name", CLUSTER, "--kubeconfig", str(config), "--wait", "180s"])
    # Verify the explicit context and that its API endpoint is loopback.
    raw = kubectl(config, "config", "view", "--minify", "-o", "json", capture=True)
    selected = json.loads(raw)
    context = selected.get("current-context")
    server = selected["clusters"][0]["cluster"]["server"]
    if context != CONTEXT or not re.fullmatch(r"https://(?:127\.0\.0\.1|localhost|\[::1\]):[0-9]+", server):
        raise RuntimeError("Refusing to use anything other than the dedicated loopback kind cluster.")
    run(["docker", "tag", SOURCE_IMAGE, image])
    run(["kind", "load", "docker-image", image, "--name", CLUSTER])
    kubectl(config, "apply", "--server-side", "-f", "-", stdin=json.dumps(namespace_manifest()))
    # Pipe the secret to kubectl; no literal key in command arguments or disk.
    # Server-side apply avoids a second last-applied annotation containing the key.
    deployment = kubectl(config, "-n", NAMESPACE, "get", "deployment", "ai4i-api",
                         "--ignore-not-found", "-o", "name", capture=True)
    if deployment.strip():
        raise RuntimeError("API already deployed. Reuse the existing shell/key or destroy Terraform resources before re-bootstrap.")
    result = subprocess.run(
        ["kubectl", "--kubeconfig", str(config), "--context", CONTEXT, "apply",
         "--server-side", "--field-manager=mlops-local-bootstrap", "-f", "-"],
        env=child_env(), input=json.dumps(secret), text=True, encoding="utf-8",
        capture_output=True, check=False,
    )
    if result.returncode:
        raise RuntimeError("Could not apply the local Kubernetes Secret. Check the cluster and permissions.")
    print("Local API Secret applied (value not logged).")
    kubectl(config, "get", "nodes")
    print("\nBOOTSTRAP COMPLETE")
    print(f"Dedicated kubeconfig: {config}")
    print(f"Verified image tag: {image}")
    print("Run these two commands in PowerShell before Terraform:")
    # PowerShell single-quoted strings safely handle Windows backslashes and spaces.
    print("$env:TF_VAR_kubeconfig_path = '" + str(config).replace("'", "''") + "'")
    print("$env:TF_VAR_image = '" + image + "'")
    print("Keep the same MLOPS_API_KEY in this shell. No key was printed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["bootstrap"])
    parser.parse_args()
    try:
        bootstrap()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, KeyError) as exc:
        print(f"Local Kubernetes bootstrap failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
