"""Grand Challenge 'invoke' entrypoint (template: KhrystynaFaryna/owl-challenge example-algorithm-submission).
init_model() loads everything once; run(model) handles one case: /input -> /output. Fully offline."""
import os
# must be set before torch/transformers import; /tmp is the only writable place on GC
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/tmp/hf_home")
os.environ.setdefault("HF_MODULES_CACHE", "/tmp/hf_modules")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from owlsub import pipeline  # noqa: E402

INPUT_PATH, OUTPUT_PATH = Path(os.environ.get("OWL_INPUT", "/input")), Path(os.environ.get("OWL_OUTPUT", "/output"))
EXPECTED = ("prostatectomy-tissue-mask", "prostatectomy-tissue-whole-slide-image")


def init_model():
    return pipeline.Bundle()


def run(model):
    keys = ()
    try:
        inputs = json.load(open(INPUT_PATH / "inputs.json"))
        keys = tuple(sorted(sv["socket"]["slug"] for sv in inputs))
    except FileNotFoundError:
        pass
    if keys and not set(EXPECTED) <= set(keys):   # extra sockets are fine; files are located by folder (find_inputs)
        print(f"WARNING: interface {keys} differs from expected {EXPECTED}; continuing", flush=True)
    wsi, mask = pipeline.find_inputs(str(INPUT_PATH))
    if wsi is None:
        raise FileNotFoundError(f"no WSI under {INPUT_PATH}/images/prostatectomy-wsi")
    dbg = os.environ.get("OWL_DEBUG_DIR")  # smoke tests only: dump features + stats here (never set on GC)
    case = os.path.splitext(os.path.basename(wsi))[0]
    stats = pipeline.predict(model, wsi, mask, str(OUTPUT_PATH), keep_features=(f"{dbg}/{case}_feats.npz" if dbg else None))
    print("STATS " + json.dumps(stats), flush=True)
    if dbg:
        json.dump(stats, open(f"{dbg}/{case}_stats.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(run(model=init_model()))
