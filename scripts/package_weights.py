"""Assemble the weights dir (baked into the image, or tar it as GC 'Model' -> /opt/ml/model):
  <out>/conch/{conch_v1_5.py,conch_v1_5_pytorch_model.bin,config.json}   CONCH v1.5 VISION tower only (from the gated MahmoodLab/TITAN snapshot; CC-BY-NC-ND 4.0)
  <out>/model.npz  <out>/calibration.json  <out>/manifest.json
usage: package_weights.py --titan_src <dir> --model_dir <fit_final out dir> --out <dir>"""
import argparse, hashlib, json, os, shutil
ap = argparse.ArgumentParser(); ap.add_argument("--titan_src", required=True); ap.add_argument("--model_dir", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
os.makedirs(f"{a.out}/conch", exist_ok=True)
for f in ("conch_v1_5.py", "conch_v1_5_pytorch_model.bin", "config.json"):
    shutil.copy(f"{a.titan_src}/{f}", f"{a.out}/conch/{f}")
for f in ("model.npz", "calibration.json"):
    shutil.copy(f"{a.model_dir}/{f}", f"{a.out}/{f}")
man = dict(model="R3 CONCH composition (C=32, CLR(pi)+PCA16(mu), ridge-Cox) fit on all 508 cases", fit_info=json.load(open(f"{a.model_dir}/fit_info.json")),
           sha256={f: sha(f"{a.out}/{f}") for f in ("conch/conch_v1_5_pytorch_model.bin", "model.npz", "calibration.json")},
           licence="CONCH v1.5 weights: CC-BY-NC-ND 4.0 (gated). Keep image/algorithm PRIVATE.")
json.dump(man, open(f"{a.out}/manifest.json", "w"), indent=1); print("packaged", a.out)
