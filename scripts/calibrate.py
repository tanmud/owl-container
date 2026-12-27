"""Write calibration.json: training-set risk tertile thresholds (low/medium/high), sorted training risks (risk->years map), follow-up quantiles,
discrete-time bin edges. Inputs: risks of the FINAL model(s) on the training slides.
  --risks_csv  CSV with columns patient_id,risk (e.g. a CV val_risk.csv concatenation, or final-model risks on all training slides)
  --placeholder  synthetic risks from the random placeholder model (marks status=PLACEHOLDER)
Labels: MambaMIL/dataset_csv/full508_processed.csv (survival_months column holds YEARS; censorship 1 = censored)."""
import argparse, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--risks_csv"); ap.add_argument("--placeholder", action="store_true")
ap.add_argument("--labels", default=os.path.join(HERE, "..", "..", "MambaMIL", "dataset_csv", "full508_processed.csv"))
ap.add_argument("--note", default="")
a = ap.parse_args()
lab = pd.read_csv(a.labels).drop_duplicates("case_id")
if a.placeholder:
    import torch
    sys.path.insert(0, os.path.join(HERE, "..", "src"))
    from owlsub.risk_model import build
    cfg = json.load(open(os.path.join(HERE, "..", "config", "config.json")))["model"]
    torch.manual_seed(0); m = build(cfg).eval(); g = torch.Generator().manual_seed(1); r = []
    for i in range(60):
        n = int(torch.randint(500, 3000, (1,), generator=g))
        x = torch.randn(1, n, 768, generator=g); c = (torch.randint(0, 120, (n, 2), generator=g) * 1024).float()
        with torch.no_grad(): r.append(float(-m(x, c)[1].sum()))
    risks, status = np.array(r), "PLACEHOLDER (synthetic risks of the random placeholder model)"
else:
    d = pd.read_csv(a.risks_csv); risks, status = d["risk"].values.astype(float), "calibrated"
t1, t2 = np.quantile(risks, [1 / 3, 2 / 3])
T = lab["survival_months"].values.astype(float); ev = lab[lab["censorship"] < 1]["survival_months"]
eps = 1e-6
_, edges = pd.qcut(ev, q=4, retbins=True, labels=False); edges[-1] = T.max() + eps; edges[0] = T.min() - eps
cal = dict(status=status, note=a.note, n_train_risks=int(len(risks)), tertile_thresholds=[float(t1), float(t2)],
           train_risk_sorted=[float(x) for x in np.sort(risks)], followup_quantiles=[float(x) for x in np.quantile(T, np.linspace(0, 1, 101))],
           bin_edges=[float(x) for x in edges], years_semantics="time",
           category_rule="low: risk < t1; medium: t1 <= risk < t2; high: risk >= t2 (t1,t2 = 33.3/66.7th percentile of training-set risk)")
json.dump(cal, open(a.out, "w"), indent=1); print("wrote", a.out, status, cal["tertile_thresholds"], cal["bin_edges"])
