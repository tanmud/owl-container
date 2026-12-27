#!/usr/bin/env bash
# Run on a machine WITH docker.
set -e
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
DOCKER_IMAGE_TAG="${DOCKER_IMAGE_TAG:-owl_composition}"
docker build --platform=linux/amd64 --tag "$DOCKER_IMAGE_TAG" ${DOCKER_QUIET_BUILD:+--quiet} "$SCRIPT_DIR" 2>&1
