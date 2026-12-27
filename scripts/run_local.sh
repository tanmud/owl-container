#!/bin/bash
# local CPU/GPU run of the container code on one slide, GC-like layout. usage: run_local.sh <case> <run_dir>  (env OWL_MAX_TILES, OWL_ENCODE_BUDGET_S)
set -u; case=$1; RUN=$2; D=/scratch/gautschi/tmudali/owl/data; B=/scratch/gautschi/tmudali/owl/submission_build_composition
SUB=/home/tmudali/working/beginOWL/owl/submission_composition
mkdir -p $RUN/in/images/prostatectomy-wsi $RUN/in/images/prostatectomy-tissue-mask $RUN/out $RUN/tmp $RUN/dbg
ln -sf $D/wsis/$case.tif $RUN/in/images/prostatectomy-wsi/$case.tif; ln -sf $D/tissue/${case}_tissue.tif $RUN/in/images/prostatectomy-tissue-mask/${case}_tissue.tif
cp $SUB/test/input/interf0/inputs.json $RUN/in/inputs.json
cd $SUB
OWL_INPUT=$RUN/in OWL_OUTPUT=$RUN/out OWL_DEBUG_DIR=$RUN/dbg OWL_WEIGHTS_DIR=$B/weights_composition HF_HOME=$RUN/tmp MPLCONFIGDIR=$RUN/tmp \
 /usr/bin/time -v -o $RUN/time.txt /depot/aarc/data/owl/env/owl/bin/python -c "import inference as i; raise SystemExit(i.run(i.init_model()))"
