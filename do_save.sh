#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
DOCKER_IMAGE_TAG="${DOCKER_IMAGE_TAG:-owl_composition}"
export DOCKER_QUIET_BUILD=1
source "${SCRIPT_DIR}/do_build.sh"
out="${SCRIPT_DIR}/${DOCKER_IMAGE_TAG}.tar.gz"
docker save "$DOCKER_IMAGE_TAG" | gzip -c > "$out"
echo "Saved $out (upload to a PRIVATE GC algorithm; model weights go in model.tar.gz)"
