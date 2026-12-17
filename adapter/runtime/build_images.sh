#!/usr/bin/env bash
# Builds the two Docker images used by CRM-Agent-Bench Harbor tasks from the
# current repository and writes their references to ../images.lock.json:
#
#   crm-agent-bench-base   runtime sidecar and verifier (current repo code,
#                          locked dependencies from uv.lock, crm_runtime)
#   crm-agent-bench-agent  the agent's container (the `crm` client + tmux only)
#
# Local build (default):
#   ./runtime/build_images.sh
#
# Build and push to a container registry (pins images by digest):
#   ./runtime/build_images.sh --registry ghcr.io/your-org --tag r1 --push
#
# Override the container CLI with CONTAINER_TOOL=podman if needed.
set -euo pipefail

TOOL="${CONTAINER_TOOL:-docker}"
REGISTRY=""
TAG="local"
PUSH=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --registry)
      REGISTRY="${2:?--registry requires a value}"
      shift 2
      ;;
    --tag)
      TAG="${2:?--tag requires a value}"
      shift 2
      ;;
    --push)
      PUSH=true
      shift
      ;;
    -h|--help)
      sed -n '2,17p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "${PUSH}" == "true" && -z "${REGISTRY}" ]]; then
  echo "Error: --push requires --registry <repo-prefix>" >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd -P)"
readonly HERE REPO_ROOT

prefix=""
if [[ -n "${REGISTRY}" ]]; then
  prefix="${REGISTRY%/}/"
fi

declare -A refs
for name in base agent; do
  image="${prefix}crm-agent-bench-${name}:${TAG}"
  if [[ "${name}" == "base" ]]; then
    context="${REPO_ROOT}"
  else
    context="${HERE}"
  fi
  "${TOOL}" build --platform linux/amd64 \
    -f "${HERE}/Dockerfile.${name}" -t "${image}" "${context}"

  if [[ "${PUSH}" == "true" ]]; then
    "${TOOL}" push "${image}"
    digest="$("${TOOL}" inspect --format='{{index .RepoDigests 0}}' "${image}")"
    refs["${name}"]="${digest}"
  else
    refs["${name}"]="${image}"
  fi
done

cat > "${HERE}/../images.lock.json" <<EOF
{
  "base": "${refs[base]}",
  "agent": "${refs[agent]}"
}
EOF

echo "Wrote ${HERE}/../images.lock.json:"
cat "${HERE}/../images.lock.json"
