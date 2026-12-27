#!/usr/bin/env bash
# Usage: WEIGHTS_DIR=<weights_composition dir> ./do_test_run.sh <wsi.tif> <tissue_mask.tif>   (GPU: drop --gpus all to test on CPU)
set -euo pipefail
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
TAG="${DOCKER_IMAGE_TAG:-owl_composition}"; WSI="$1"; MASK="$2"; WEIGHTS_DIR="${WEIGHTS_DIR:?set WEIGHTS_DIR}"
IN="$SCRIPT_DIR/test/input/interf0"; OUT="$SCRIPT_DIR/test/output/interf0"
rm -rf "$IN/images" "$OUT"; mkdir -p "$IN/images/prostatectomy-wsi" "$IN/images/prostatectomy-tissue-mask" "$OUT"; chmod -R o+rwX "$OUT"
cp "$WSI" "$IN/images/prostatectomy-wsi/"; cp "$MASK" "$IN/images/prostatectomy-tissue-mask/"
source "$SCRIPT_DIR/do_build.sh"
docker volume create owl_tmp >/dev/null
docker run --rm --gpus all --network none --platform=linux/amd64 --shm-size=8g \
  -v "$IN":/input:ro -v "$OUT":/output -v "$WEIGHTS_DIR":/opt/ml/model:ro -v owl_tmp:/tmp --entrypoint python "$TAG" -c "import inference as i; raise SystemExit(i.run(i.init_model()))"
ls -R "$OUT"
