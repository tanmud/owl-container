# OWL R3 "CONCH composition" container: build and upload (run on a machine WITH docker; keep everything PRIVATE)

Weights are NOT in the image. Copy these two things to the docker machine:
1. this directory (`owl/submission_composition/`)
2. `/scratch/gautschi/tmudali/owl/submission_build_composition/model.tar.gz` (1.1 GB; CONCH v1.5 vision tower + model.npz + calibration.json + manifest.json; extracted by GC to /opt/ml/model)

```
cd submission_composition
# optional local test (GPU box): extract the tarball and run one case
mkdir -p /tmp/owl_w && tar -xzf model.tar.gz -C /tmp/owl_w
WEIGHTS_DIR=/tmp/owl_w ./do_test_run.sh <case.tif> <case_tissue.tif>
./do_save.sh            # -> owl_composition.tar.gz (the container image)
```
Upload (by you, in the GC web UI; the algorithm MUST be private, CONCH v1.5 is CC-BY-NC-ND 4.0):
algorithm -> Containers -> upload `owl_composition.tar.gz`; algorithm -> Models -> upload `model.tar.gz`; set the interface to the OWL one
(inputs: prostatectomy-tissue-whole-slide-image, prostatectomy-tissue-mask; outputs: overall-survival-years, prostate-cancer-risk-classification,
pathology-report, prostatectomy-overall-survival-attribution-heatmap).
Env knobs (optional): OWL_MAX_TILES (default 24000 encoded tiles), OWL_ENCODE_BUDGET_S (default 1680 s encode budget).
