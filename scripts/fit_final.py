"""Fit the final R3 model on ALL 508 cases with the repeated-CV harness code (scripts/night_repcv_build.py / night_repcv_heads.py) and write
model.npz + calibration.json + train_risks.csv + (harness reference) ref_features.npz. CPU only, resumable-ish (~minutes)."""
import os, sys, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
OWL = "/home/tmudali/working/beginOWL/owl"
sys.path.insert(0, f"{OWL}/scripts")
import night_repcv_build as B
import night_repcv_heads as H
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--ppp", type=int, default=12500); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
C = 32
lab = B.labels(); ids = list(lab.slide_id); t = lab.follow_up_years.values.astype(float); e = lab.event.values.astype(int)
mm, offs, Ns, idx_of = B.load_cache("conch")
print("kmeans", flush=True); protos = B.fit_protos(mm, offs, idx_of, ids, C, a.ppp, seed=a.seed)
print("embed", flush=True); E = B.embed_all(mm, offs, Ns, {C: protos}, ids, idx_of)[C]
pi = E["pi"]; mu16 = E["mu"]                                  # mu float16 as in the harness npz
Xpi = H.clr(pi); Xmu = mu16.astype(np.float32).reshape(len(ids), -1)
A, A2 = H.build([Xpi, Xmu], [Xpi, Xmu], [0, 16])               # harness feature builder (train == eval here)
# explicit affine form of the same transform (what the container applies)
m0, s0 = Xpi.mean(0), Xpi.std(0) + 1e-6
mum, sdm = Xmu.mean(0), Xmu.std(0) + 1e-6
Z = (Xmu - mum) / sdm
U, S, Vt = np.linalg.svd(Z, full_matrices=False); V = Vt[:16].T
pc = Z @ V; spc = pc.std(0) + 1e-9; w = np.sqrt(C / 16)
proj = (V / sdm[:, None]) / spc[None] * w                      # (C*D,16): feat = (x - mum) @ proj
Amine = np.hstack([(Xpi - m0) / s0, (Xmu - mum) @ proj])
print("max |A_harness - A_mine|", float(np.abs(A - Amine).max()), flush=True)
assert np.abs(A - Amine).max() < 1e-3
_, alpha = H.fit_pred(A, A, t, e, seed=7)
beta = H.cox_fit(A, t, e, alpha)
risk = A @ beta
risk_h, _ = H.fit_pred(A, A, t, e, seed=7)                     # harness fit_pred output for the same slides (train == eval)
print("alpha", alpha, "max|harness risk - A@beta|", float(np.abs(risk_h - risk).max()), flush=True)
cidx = H.cindex(t, e, risk); print("in-sample C", cidx)
np.savez(f"{a.out}/model.npz", protos=protos.astype(np.float32), pi_mean=m0, pi_sd=s0, mu_mean=mum.astype(np.float32),
         mu_proj=proj.astype(np.float32), beta=beta, tau=1.0, alpha=alpha)
np.savez(f"{a.out}/ref_features.npz", ids=np.array(ids), pi=pi, A=A, risk_harness=risk_h)
pd.DataFrame({"patient_id": ids, "risk": risk}).to_csv(f"{a.out}/train_risks.csv", index=False)
json.dump(dict(alpha=float(alpha), in_sample_C=float(cidx), n=len(ids), seed=a.seed, kmeans_ppp=a.ppp), open(f"{a.out}/fit_info.json", "w"))
print("done")
