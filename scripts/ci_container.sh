#!/usr/bin/env bash
# Run on an ephemeral Linux GitHub-hosted runner. No actual release data.
set -euo pipefail
evidence="${1:?Please supply a directory for CI evidence}"
mkdir -p "$evidence"
scratch="$(mktemp -d)"
context="$scratch/context"
container="mlops-ci-fixture-$RANDOM-$$"
cleanup() {
    outcome=$?
    if docker inspect "$container" >/dev/null 2>&1; then
        if [[ "$outcome" != "0" ]]; then
            docker logs --tail 80 "$container" || true
        fi
        docker rm -f "$container" >/dev/null || true
    fi
    rm -rf "$scratch"
}
trap cleanup EXIT
python -m src.ci_fixture --context "$context"
docker build \
  --label io.mlops.fixture=true \
  --label "org.opencontainers.image.source=https://github.com/${GITHUB_REPOSITORY:-local/fixture}" \
  --label "org.opencontainers.image.revision=${GITHUB_SHA:-local}" \
  --tag mlops-ci-fixture:ci "$context"

export MLOPS_API_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
if [[ "${GITHUB_ACTIONS:-}" == true ]]; then
    printf '::add-mask::%s\n' "$MLOPS_API_KEY"
fi
docker run -d --name "$container" --init --read-only \
  --tmpfs /tmp:size=128m,mode=1777 --cap-drop ALL \
  --security-opt no-new-privileges:true \
  --publish 127.0.0.1:8000:8000 --env MLOPS_API_KEY mlops-ci-fixture:ci
for attempt in $(seq 1 60); do
    state="$(docker inspect --format '{{.State.Status}}' "$container")"
    health="$(docker inspect --format '{{.State.Health.Status}}' "$container")"
    if [[ "$state" == exited || "$health" == unhealthy ]]; then
        echo "Fixture container failed to start." >&2
        exit 1
    fi
    if [[ "$health" == healthy ]]; then break; fi
    sleep 3
done
test "$(docker inspect -f '{{.State.Health.Status}}' "$container")" = healthy
test "$(docker exec "$container" id -u)" = 10001
(
    cd "$context"
    python -m src.docker_smoke --expected-score "$(cat expected-score.txt)"
) | tee "$evidence/container-smoke.txt"
cp "$context/artifacts/serving_bundle/manifest.json" "$evidence/fixture-manifest.json"
docker image inspect mlops-ci-fixture:ci --format '{{.Id}}' > "$evidence/image-id.txt"
unset MLOPS_API_KEY
echo "Fixture container smoke test succeeded."
