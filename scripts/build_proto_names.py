"""Offline: static tissue-type name table for the 32 prototypes. Members = tiles of all 508 training slides whose EM responsibility is
largest for the prototype (CONCH v1.5 features, final model.npz). Their CONCH v1 512-d features (same coords, features_conch1) get adapted text
scores over the 12 tissue classes (adapter_chosen.pt); table = mean score per prototype. Usage: build_proto_names.py <model.npz> <out.json> [tiles_per_slide]"""
import sys, os, json, glob
import numpy as np, torch, h5py
sys.path.insert(0, "/home/tmudali/working/beginOWL/owl/scripts"); sys.path.insert(0, "/home/tmudali/working/beginOWL/owl/submission_composition/src")
import text_tuned_lib as T
from owlsub.composition import Composition
import pickle
D = "/scratch/gautschi/tmudali/owl/data"; npz, out = sys.argv[1], sys.argv[2]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 300
M = Composition(npz)
A = T.Adapter(rank=32); A.load_state_dict(torch.load(f"{T.SC}/adapter_chosen.pt", weights_only=True)); A.eval()
ZS = pickle.load(open(f"{T.SC}/tiles.pkl", "rb"))["ZS"]
rng = np.random.default_rng(0); S, P = [], []
files = sorted(glob.glob(f"{D}/features_conch15/*.h5"))
for i, f in enumerate(files):
    sid = os.path.basename(f)
    with h5py.File(f) as h: n = h["features"].shape[0]; idx = np.sort(rng.choice(n, min(K, n), replace=False)); x15 = h["features"][idx]; c15 = h["coords"][idx]
    with h5py.File(f"{D}/features_conch1/{sid}") as h: x1 = h["features"][idx]; c1 = h["coords"][idx]
    assert np.array_equal(c15, c1)
    P.append(M.responsibilities(x15.astype(np.float32)).argmax(1)); S.append(T.scores(A, x1.astype(np.float32), ZS))
    if i % 100 == 0: print(i, flush=True)
S = np.concatenate(S); P = np.concatenate(P)
DISP = {"stroma": "stroma", "glands": "glands", "lumen_secretions": "gland lumen / secretions", "smooth_muscle": "smooth muscle", "glass": "glass (no tissue)",
        "pen_ink": "pen ink", "tear": "tissue tear", "blur": "out of focus", "blood": "blood", "vessel": "vessel", "debris": "debris", "lymphocytes": "lymphocytes"}
names = [DISP[c] for c in T.CLASSES]; gm = S.mean(0); rows = []
for c in range(M.C):
    m = P == c; s = S[m].mean(0); frac = np.bincount(S[m].argmax(1), minlength=12) / m.sum()
    rel = s - gm; o = np.argsort(-s)
    rows.append(dict(proto=c, n_tiles=int(m.sum()), mean_scores={n: float(v) for n, v in zip(names, s)}, argmax_frac={n: float(v) for n, v in zip(names, frac)},
                     top=[names[j] for j in o[:2]], top_scores=[float(s[j]) for j in o[:2]]))
json.dump(dict(classes=names, global_mean=gm.tolist(), n_total=int(len(P)), prototypes=rows,
               note="mean adapted CONCH-v1 text-image cosine over training member tiles; tissue-type names only"), open(out, "w"), indent=1)
for r in rows: print(r["proto"], r["n_tiles"], r["top"], [round(x, 3) for x in r["top_scores"]], {k: round(v, 2) for k, v in sorted(r["argmax_frac"].items(), key=lambda kv: -kv[1])[:3]})
