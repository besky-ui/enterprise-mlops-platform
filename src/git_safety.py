"""Check Git index paths before pushing. This is not a secret-content scanner."""
import subprocess
import sys
from pathlib import PurePosixPath


def blocked_path(path):
    p = PurePosixPath(path.lower())
    parts = p.parts
    if not parts:
        return False
    if any(x in {".venv", ".venv-prefect", "__pycache__", ".prefect"} for x in parts):
        return True
    if any(x.startswith(".env") and x != ".env.example" for x in parts):
        return True
    if ".terraform" in parts:
        return True
    if (".tfstate" in p.name or p.name == "tfplan" or
            p.name.endswith((".tfplan", ".tfvars", ".tfvars.json", ".kubeconfig")) or
            p.name.startswith(("kubeconfig", "kind-kubeconfig", "crash."))):
        return True
    if path.lower() == ".dvc/config.local":
        return True
    if parts[0] in {"artifacts", "reports", "tracking"} and p.name != ".gitignore":
        return True
    if parts[0] == "data" and p.name != ".gitignore" and p.suffix != ".dvc":
        return True
    if p.suffix in {".joblib", ".pkl", ".pickle", ".sqlite", ".db", ".zip", ".pyc", ".pem", ".key"}:
        return True
    return False


def main():
    result = subprocess.run(["git", "ls-files", "--cached", "-z"], check=True, capture_output=True)
    paths = result.stdout.decode("utf-8", errors="replace").split("\0")
    blocked = sorted(set(p for p in paths if p and blocked_path(p)))
    if blocked:
        print("Blocked tracked/staged paths. Inspect before pushing:", file=sys.stderr)
        for path in blocked:
            print(path, file=sys.stderr)
        return 1
    print("PASS: Git index excludes common generated-data, environment, model and Terraform sensitive paths.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
